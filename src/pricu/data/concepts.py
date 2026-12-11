"""Concept loading: from imported Parquet tables to typed tables.

For each item of a concept, the loader scans the item's table, selects its rows
(``sel_itm``: ``sub_var`` in ``ids``; ``rgx_itm``: ``sub_var`` matches a regex;
``col_itm``: all rows), converts times with the source's adapter and bins them
to the interval. Corresponds to R's ``load_concepts()`` → ``do_itm_load()`` →
``load_difftime()``.

Internally (items, callbacks, sub-concepts, the per-call memo) tables keep the
source's time column names; :func:`~pricu.core.tables.standardize_time_names`
renames them only at the return of the public loaders.
"""

from __future__ import annotations

import inspect
import logging
import re as _re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal, overload

import polars as pl

from pricu._threads import KeyedLocks, resolve_n_workers
from pricu.config.loader import load_concept_cfg
from pricu.config.models import (
    ConceptClass,
    ConceptConfig,
    IdLevelConfig,
    ItemClass,
    ItemConfig,
    SourceConfig,
    TableConfig,
)
from pricu.core.merge import PatientIds, _merge_patid, _merge_tables, _rebuild
from pricu.core.tables import (
    _UNSET,
    BinMode,
    IdTable,
    TsTable,
    WinTable,
    _snap_duration_expr,
    _Unset,
    standardize_time_names,
    wrap_callback_result,
)
from pricu.core.ts_utils import _temporary_column_names
from pricu.data._parallel import prefetch_concepts
from pricu.data.adapters import SourceAdapter, get_adapter
from pricu.data.env import (
    CacheToken,
    SourceEnv,
    cache_get,
    cache_put,
    cache_token,
    register_env_cache,
)
from pricu.data.units import UnitTerm, align_units, parse_unit_mapping

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-call sub-concept memoization
# ---------------------------------------------------------------------------
# Recursive concepts (rec_cncpt) compose sub-concepts, and distinct top-level
# concepts often share components — e.g. ``sep3`` loads ``sofa`` and its six
# components, and ``sofa``/``qsofa``/``sep3`` all touch ``gcs``.
# Without memoization a single ``load_concepts(["sofa","sep3",...])`` call
# would recompute those shared sub-concepts several times. This memo dedupes
# within ONE ``load_concepts`` call.
#
# The cache lives only for the duration of one ``load_concepts`` call (it is
# created at the top of ``load_concepts`` and discarded on return), so there is
# no cross-call memory growth and no staleness concern: every value that can
# change a concept's result is part of the key.


def _patid_token(patient_ids: PatientIds | None) -> Any:
    """A hashable, value-stable token identifying a cohort for the memo key.

    The cohort (``patient_ids``) restricts every sub-concept identically within
    one ``load_concepts`` call, so it must be part of the key. We hash the
    *unique id values* so two equivalent cohorts (e.g. the same windows IdTable
    passed twice) share a cache entry, while different cohorts do not collide.
    """
    if patient_ids is None:
        return None
    if isinstance(patient_ids, IdTable):
        df = patient_ids.df
        col = patient_ids.id_vars[0]
        vals = df[col] if col in df.columns else df[df.columns[0]]
    elif isinstance(patient_ids, pl.DataFrame):
        vals = patient_ids[patient_ids.columns[0]]
    elif isinstance(patient_ids, pl.Series):
        vals = patient_ids
    elif isinstance(patient_ids, (list, tuple)):
        vals = pl.Series(list(patient_ids))
    else:
        # Unknown cohort type: disable memoization for safety (unique token).
        return object()
    try:
        return ("patid", vals.n_unique(), int(vals.drop_nulls().hash().sum()))
    except (pl.exceptions.PolarsError, TypeError, ValueError):
        return object()


class _ConceptMemo:
    """A per-``load_concepts``-call cache of computed concept tables.

    Keyed on everything that changes a concept's result: name, interval,
    bin_mode, id_type, the *resolved* aggregate, the cohort, and max_grid_span.
    Returns a defensive shallow copy on hit so a caller that mutates table
    metadata (e.g. ``table.units``) or rebuilds the frame cannot corrupt the
    shared cached entry.

    Thread-safe: the parallel loader (``pricu.data._parallel``) fills it from
    several threads, and records a failed concept with :meth:`put_error` so a
    later lookup re-raises the same error instead of recomputing it.
    """

    __slots__ = ("_errors", "_lock", "_store", "hits", "misses")

    def __init__(self) -> None:
        self._store: dict[tuple, IdTable | TsTable] = {}
        self._errors: dict[tuple, Exception] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(
        concept_name: str,
        *,
        interval: timedelta,
        bin_mode: BinMode,
        aggregate: bool | str | None,
        id_type: str | None,
        patid_token: Any,
        max_grid_span: timedelta | None | _Unset,
    ) -> tuple:
        span = "__unset__" if isinstance(max_grid_span, _Unset) else max_grid_span
        return (
            concept_name,
            interval,
            bin_mode,
            id_type,
            aggregate,
            patid_token,
            span,
        )

    def get(self, key: tuple) -> IdTable | TsTable | None:
        with self._lock:
            hit = self._store.get(key)
            err = self._errors.get(key) if hit is None else None
            if hit is None and err is None:
                self.misses += 1
                return None
            self.hits += 1
        if err is not None:
            raise err
        assert hit is not None
        # Defensive shallow copy: new wrapper + COW-cloned frame so callers
        # cannot mutate the cached entry (Polars clone is O(1) copy-on-write).
        # _finalize=False keeps the cached row order/identity intact (the entry
        # is already a finalized _load_concept result, with source names).
        df = hit.df.clone()
        if isinstance(hit, WinTable):
            return WinTable(
                df,
                id_vars=hit.id_vars,
                index_var=hit.index_var,
                interval=hit.interval,
                dur_var=hit.dur_var,
                bin_mode=hit.bin_mode,
                units=hit.units,
                validate=False,
                _finalize=False,
            )
        if isinstance(hit, TsTable):
            return TsTable(
                df,
                id_vars=hit.id_vars,
                index_var=hit.index_var,
                interval=hit.interval,
                bin_mode=hit.bin_mode,
                units=hit.units,
                validate=False,
                _finalize=False,
            )
        return IdTable(df, id_vars=hit.id_vars, units=hit.units, validate=False, _finalize=False)

    def put(self, key: tuple, value: IdTable | TsTable) -> None:
        with self._lock:
            self._store[key] = value

    def put_error(self, key: tuple, error: Exception) -> None:
        """Record that computing *key* raised *error* (re-raised by :meth:`get`)."""
        with self._lock:
            if key not in self._store:
                self._errors[key] = error

    def __contains__(self, key: tuple) -> bool:
        with self._lock:
            return key in self._store or key in self._errors

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


# ---------------------------------------------------------------------------
# Column resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedColumns:
    """Column names resolved from table defaults + item-level overrides."""

    id_var: str
    index_var: str | None
    time_vars: list[str]
    val_var: str | None
    unit_var: str | None
    sub_var: str | None
    dur_var: str | None


def resolve_columns(
    item: ItemConfig,
    table_cfg: TableConfig,
    id_var: str,
) -> ResolvedColumns:
    """Merge item-level overrides with table defaults to get concrete column names.

    Args:
        item: The item configuration.
        table_cfg: The table configuration (provides defaults).
        id_var: The ID column name to use.

    Returns:
        Fully resolved column names.
    """
    defaults = table_cfg.defaults

    # index_var: item override > table default
    index_var = item.index_var or defaults.index_var

    # time_vars: item override > table default > [] (R returns NULL when unset)
    if item.time_vars is not None:
        time_vars = item.time_vars
    elif item.time_var is not None:
        time_vars = item.time_var if isinstance(item.time_var, list) else [item.time_var]
    elif defaults.time_vars:
        time_vars = defaults.time_vars
    else:
        time_vars = []

    # val_var: item override > table default
    val_var = item.val_var or defaults.val_var

    # unit_var: item override > table default
    unit_var = item.unit_var or defaults.unit_var

    # sub_var: only from item (sel_itm filtering)
    sub_var = item.sub_var

    # dur_var: only from item (win_tbl items)
    dur_var = item.dur_var

    return ResolvedColumns(
        id_var=id_var,
        index_var=index_var,
        time_vars=time_vars,
        val_var=val_var,
        unit_var=unit_var,
        sub_var=sub_var,
        dur_var=dur_var,
    )


# ---------------------------------------------------------------------------
# ID hierarchy helpers
# ---------------------------------------------------------------------------


def resolve_id_var(src_cfg: SourceConfig, id_type: str | None = None) -> str:
    """Resolve the ID column name for a given id_type.

    If *id_type* is ``None``, uses the deepest (finest-grained) ID level
    (highest ``position`` number).

    Args:
        src_cfg: Source configuration.
        id_type: ID level name (e.g., ``"icustay"``, ``"hadm"``).

    Returns:
        Column name for the ID variable (e.g., ``"icustay_id"``).

    Raises:
        ValueError: If *id_type* is not found in the source's ``id_cfg``.
    """
    if id_type is None:
        deepest = max(src_cfg.id_cfg.values(), key=lambda x: x.position)
        return deepest.id

    if id_type in src_cfg.id_cfg:
        return src_cfg.id_cfg[id_type].id

    raise ValueError(
        f"Unknown id_type '{id_type}' for source '{src_cfg.name}'. "
        f"Available: {list(src_cfg.id_cfg.keys())}"
    )


def _resolve_table_id_var(
    src_cfg: SourceConfig,
    table_columns: list[str],
    preferred_id_var: str,
) -> str:
    """Find the best ID variable that exists in the table's columns.

    Tries *preferred_id_var* first; if not present, falls back to the
    deepest ID variable that IS in the table (matching R's
    ``resolve_id_hint``).
    """
    if preferred_id_var in table_columns:
        return preferred_id_var

    # Fallback: deepest ID var present in the table
    sorted_levels = sorted(src_cfg.id_cfg.values(), key=lambda x: x.position, reverse=True)
    for level in sorted_levels:
        if level.id in table_columns:
            return level.id

    raise ValueError(
        f"No configured ID variable found in table columns. "
        f"Columns: {table_columns}, "
        f"ID vars: {[lev.id for lev in sorted_levels]}"
    )


# ---------------------------------------------------------------------------
# ID upgrade (change_id)
# ---------------------------------------------------------------------------


def _id_level_for_var(src_cfg: SourceConfig, id_var: str) -> IdLevelConfig | None:
    """Find the IdLevelConfig whose ``.id`` matches *id_var*."""
    for level in src_cfg.id_cfg.values():
        if level.id == id_var:
            return level
    return None


_id_map_cache: dict[tuple[str, str, str], tuple[CacheToken, pl.DataFrame]] = {}
"""Module-level cache for id_map results keyed on (source_name, source_id, target_id)."""
register_env_cache(_id_map_cache)
_id_map_locks = KeyedLocks()


def _build_id_map(
    env: SourceEnv,
    adapter: SourceAdapter,
    src_cfg: SourceConfig,
    source_id_var: str,
    target_id_var: str,
) -> pl.DataFrame:
    """Cached :func:`_compute_id_map`, computed once per key even under concurrency."""
    cache_key = (env.config.name, source_id_var, target_id_var)
    hit = cache_get(_id_map_cache, cache_key, env)
    if hit is not None:
        return hit
    with _id_map_locks(cache_key):
        # The only caller of _compute_id_map, so its fills are serialised.
        return _compute_id_map(env, adapter, src_cfg, source_id_var, target_id_var)


def _compute_id_map(
    env: SourceEnv,
    adapter: SourceAdapter,
    src_cfg: SourceConfig,
    source_id_var: str,
    target_id_var: str,
) -> pl.DataFrame:
    """Build mapping ``[source_id, target_id, __shift__, __end__]`` for ID upgrade.

    Matches R's ``id_map()`` (data-utils.R) which joins the target-level
    table (e.g. icustays) with the source-level origin (e.g. admittime)
    and computes the time shift and end time between them.

    ``__shift__`` is the start of the target window relative to the source
    origin (e.g. intime − admittime).  ``__end__`` is the end of the target
    window (e.g. outtime − admittime), used for rolling-join assignment.

    R computes these via a two-step process to preserve floor-rounding
    consistency: first all times are floored relative to the target level's
    start (``intime``), then the floored source origin offset is subtracted.
    This means ``shift = 0 - floor((origin − start) / min)`` rather than
    ``floor((start − origin) / min)`` — the two differ by 1 minute whenever
    the raw difference has a sub-minute remainder, because
    ``floor(−x) ≠ −floor(x)`` for non-integers.
    """
    # Check module-level cache
    cache_key = (env.config.name, source_id_var, target_id_var)
    hit = cache_get(_id_map_cache, cache_key, env)
    if hit is not None:
        return hit
    token = cache_token(env)

    target_level = _id_level_for_var(src_cfg, target_id_var)
    if target_level is None or target_level.table is None:
        raise ValueError(f"No id_cfg entry with table for id='{target_id_var}'")

    # For sources whose id_win_helper adjusts window boundaries (e.g. clamping
    # a stay to the surrounding operations), R routes id_map() through
    # id_map_helper.src_env which
    # *always* uses id_windows().  pricu mirrors that here by short-circuiting
    # to ``_id_map_helper``: the canonical (anchor-rebased) ``<target>_start``
    # / ``<target>_end`` columns are already in ``source_id`` 's reference
    # frame, so ``__shift__ = <target>_start`` and ``__end__ = <target>_end``
    # by construction.  This avoids re-doing the raw-time arithmetic below,
    # which would (a) ignore the per-op pmax/pmin adjustments and (b)
    # mismatch dtypes between Duration-typed id_windows columns and the
    # i64-minute ``__origin__`` returned by RelativeTimeMixin adapters.
    if adapter.uses_id_windows_for_id_map:
        from pricu.data.id_windows import _id_map_helper

        mapped = _id_map_helper(env, source_id_var, target_id_var)
        start_col = f"{target_id_var}_start"
        end_col = f"{target_id_var}_end"
        cols_present = mapped.columns
        out = mapped.rename(
            {
                **({start_col: "__shift__"} if start_col in cols_present else {}),
                **({end_col: "__end__"} if end_col in cols_present else {}),
            }
        )
        if "__shift__" not in out.columns:
            out = out.with_columns(pl.duration(microseconds=0).alias("__shift__"))
        if "__end__" not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Duration("us")).alias("__end__"))
        result = (
            out.select([source_id_var, target_id_var, "__shift__", "__end__"])
            .drop_nulls(subset=[source_id_var, target_id_var, "__shift__"])
            .sort([source_id_var, target_id_var], maintain_order=True)
        )
        cache_put(_id_map_cache, cache_key, token, result)
        return result

    # Load target level's table lazily — only read needed columns from Parquet
    all_cols = set(env[target_level.table].columns)
    select_cols = [
        c
        for c in [target_id_var, source_id_var, target_level.start, target_level.end]
        if c is not None and c in all_cols
    ]
    target_df = (
        env[target_level.table].lazy().select(select_cols).unique(maintain_order=True).collect()
    )

    # Get origin for the source ID level (e.g. admittime for hadm_id)
    source_origin = adapter.compute_origin(env, source_id_var)

    id_map_df = target_df.join(source_origin, on=source_id_var, how="left")

    # R-compatible two-step computation (data-utils.R:865-877):
    # 1. Floor all times relative to target_level.start (e.g. intime)
    # 2. Subtract origin offset to get times relative to source origin
    #
    # This avoids floor(a-b) ≠ floor(a) - floor(b) rounding inconsistencies
    # that arise when computing floor((intime - admittime)/min) directly.

    # For relative-time sources (e.g. eICU) the operations/id
    # table stores times as integer minutes, not Duration.  Normalise them to
    # Duration("us") so the arithmetic below works uniformly.
    int_cols = [
        c
        for c in (target_level.start, target_level.end)
        if c is not None and c in id_map_df.columns and id_map_df[c].dtype.is_integer()
    ]
    if int_cols:
        id_map_df = id_map_df.with_columns(
            [(pl.col(c).cast(pl.Int64) * 60_000_000).cast(pl.Duration("us")) for c in int_cols]
        )

    if target_level.start is not None and target_level.start in id_map_df.columns:
        # origin_offset = floor((origin - target_start) / minute)  [negative when origin < start]
        origin_offset_us = (
            pl.col("__origin__") - pl.col(target_level.start)
        ).dt.total_microseconds()
        origin_offset = (origin_offset_us / 60_000_000).floor().cast(pl.Int64)

        # shift = 0 - origin_offset  (target_start is time-zero, so its floor is 0)
        shift_us = (-origin_offset * 60_000_000).cast(pl.Duration("us"))
        id_map_df = id_map_df.with_columns(shift_us.alias("__shift__"))
    else:
        id_map_df = id_map_df.with_columns(pl.duration(microseconds=0).alias("__shift__"))

    tgt_end = target_level.end
    tgt_start = target_level.start
    if tgt_end is not None and tgt_start is not None and tgt_end in id_map_df.columns:
        # end_rel = floor((end - target_start) / minute) - origin_offset
        end_rel_us = (pl.col(tgt_end) - pl.col(tgt_start)).dt.total_microseconds()
        end_rel = (end_rel_us / 60_000_000).floor().cast(pl.Int64)

        # Re-derive origin_offset for the expression (same as above)
        origin_offset_us_expr = (pl.col("__origin__") - pl.col(tgt_start)).dt.total_microseconds()
        origin_offset_expr = (origin_offset_us_expr / 60_000_000).floor().cast(pl.Int64)

        end_val = ((end_rel - origin_offset_expr) * 60_000_000).cast(pl.Duration("us"))
        id_map_df = id_map_df.with_columns(end_val.alias("__end__"))
    else:
        id_map_df = id_map_df.with_columns(pl.lit(None, dtype=pl.Duration("us")).alias("__end__"))

    result = (
        id_map_df.select([source_id_var, target_id_var, "__shift__", "__end__"])
        .drop_nulls(subset=[source_id_var, target_id_var, "__shift__"])
        .sort([source_id_var, target_id_var], maintain_order=True)
    )
    cache_put(_id_map_cache, cache_key, token, result)
    return result


def _change_id(
    df: pl.DataFrame,
    source_id_var: str,
    target_id_var: str,
    time_vars: list[str],
    env: SourceEnv,
    adapter: SourceAdapter,
    src_cfg: SourceConfig,
    index_var: str | None = None,
) -> pl.DataFrame:
    """Move data to another ID level: upgrade (finer) or downgrade (coarser).

    A downgrade (e.g. ICU stay to patient) follows R's ``change_id_helper``
    with ``dir = "down"``: each row keeps its stay, the stay's window start
    on the coarser level's timeline (from :func:`~pricu.data.id_windows.id_map`)
    is added to the time columns, and the result is ordered by the old id,
    as ``merge(x, map, by = idx)`` does. Rows of stays that the map lacks
    are dropped.

    For an upgrade:

    Matches R's ``upgrade_id.ts_tbl()`` (data-utils.R): uses a rolling
    (asof) join to assign each measurement to the target-level window
    (e.g. ICU stay) whose end time is the first one >= the measurement
    time, then adjusts time columns by the shift between origins.

    Falls back to a plain inner join when no *index_var* is available or
    when the target ID level has no ``end`` column configured.

    Ties follow ``map[x, on = .(id, index), roll = -Inf, rollends = TRUE]``
    with ``id_map()`` keyed by the source id and then the target id, so the
    result does not depend on row order, thread count or run:

    - several windows of one source id with the *same* end (e.g. several
      operations sharing an ICU stay): a measurement rolled forward onto
      that end goes to the first of them (smallest target id); one *exactly
      at* that end is a ``mult = "all"`` match and goes to every one of
      them (one row per window, in target-id order);
    - after the last end (``rollends``): the last window in key order;
    - output rows keep the input row order (``x`` order in data.table);
      the plain-join fallback is ordered by the source id, then input row
      order, then target id (``merge()``'s keyed result).
    """
    source_level = _id_level_for_var(src_cfg, source_id_var)
    target_level = _id_level_for_var(src_cfg, target_id_var)
    if source_level is None or target_level is None:
        return df
    if source_level.position == target_level.position:
        return df
    if source_level.position > target_level.position:
        return _downgrade_id(df, source_id_var, target_id_var, time_vars, env)

    id_map = _build_id_map(env, adapter, src_cfg, source_id_var, target_id_var)

    # Use rolling join when index_var is available and __end__ has values
    use_rolling = (
        index_var is not None
        and index_var in df.columns
        and id_map["__end__"].null_count() < len(id_map)
    )

    if use_rolling:
        assert index_var is not None  # narrowed by use_rolling
        (row,) = _temporary_column_names(df.columns, "__change_id_row__")
        # Drop rows with null __end__ for the rolling join.  Equal ends of one
        # source id are ordered by target id: the forward roll takes the
        # first of them, as data.table does in id_map()'s key order.
        map_for_join = id_map.drop_nulls(subset=["__end__"]).sort(
            ["__end__", source_id_var, target_id_var], maintain_order=True
        )
        df_sorted = df.with_row_index(row).sort([index_var, row])

        # Forward rolling join: find ICU stay whose end >= measurement time
        # Matches R's data.table roll = -Inf
        result = df_sorted.join_asof(
            map_for_join,
            left_on=index_var,
            right_on="__end__",
            by=source_id_var,
            strategy="forward",
            check_sortedness=False,  # both sides sorted by the asof key above
        )

        # An exact hit on an end shared by several windows matches all of
        # them in data.table (mult = "all"), so the row is repeated per window.
        tied_ends = (
            map_for_join.group_by([source_id_var, "__end__"])
            .len()
            .filter(pl.col("len") > 1)
            .drop("len")
        )
        if tied_ends.height:
            exact = result.filter(pl.col(index_var) == pl.col("__end__")).join(
                tied_ends, on=[source_id_var, "__end__"], how="semi"
            )
            if exact.height:
                expanded = (
                    exact.drop([target_id_var, "__shift__"])
                    .join(
                        map_for_join.select([source_id_var, "__end__", target_id_var, "__shift__"]),
                        on=[source_id_var, "__end__"],
                        how="inner",
                        maintain_order="left_right",
                    )
                    .select(result.columns)
                )
                result = pl.concat([result.join(exact.select(row), on=row, how="anti"), expanded])

        # Handle rollends (R's rollends = TRUE): measurements after all
        # end times → assign to the last ICU stay per source_id.
        #
        # "Last" follows data.table's key order, in which a missing end
        # (e.g. MIMIC-III icustays with null ``outtime``) sorts *first*:
        # such a window never captures a measurement by the forward roll,
        # but when every window of a source_id has a missing end, rollends
        # still assigns all of that source_id's rows to the last of them
        # (ties in id order).  Taking ``last`` over the non-null map only
        # would silently drop those rows.
        if result[target_id_var].null_count() > 0:
            last_stay = (
                id_map.sort([source_id_var, "__end__", target_id_var], nulls_last=False)
                .group_by(source_id_var, maintain_order=True)
                .last()
                .select(
                    [
                        source_id_var,
                        pl.col(target_id_var).alias("__last_target__"),
                        pl.col("__shift__").alias("__last_shift__"),
                    ]
                )
            )
            result = result.join(last_stay, on=source_id_var, how="left")
            result = result.with_columns(
                pl.coalesce(pl.col(target_id_var), pl.col("__last_target__")).alias(target_id_var),
                pl.coalesce(pl.col("__shift__"), pl.col("__last_shift__")).alias("__shift__"),
            ).drop(["__last_target__", "__last_shift__"])

        # Drop rows where target is still null (source_id not in id_map) and
        # restore the input row order (stable: tied windows stay in id order).
        result = result.drop_nulls(subset=[target_id_var]).sort(row, maintain_order=True).drop(row)
    else:
        # R's data.table::merge sorts the result by the `by` key.  Sort
        # by source_id_var after the join so that row ordering within
        # each target-ID group matches R, which matters for ``first``
        # aggregation on id_tbl concepts like ``adm``.
        result = df.join(
            id_map.select([source_id_var, target_id_var, "__shift__"]).sort(
                [source_id_var, target_id_var], maintain_order=True
            ),
            on=source_id_var,
            how="inner",
            maintain_order="left_right",
        ).sort(source_id_var, maintain_order=True)

    # Adjust time: new_time = old_time - shift
    for tv in time_vars:
        if tv in result.columns:
            result = result.with_columns((pl.col(tv) - pl.col("__shift__")).alias(tv))

    drop_cols = [c for c in [source_id_var, "__shift__", "__end__"] if c in result.columns]
    return result.drop(drop_cols)


def _downgrade_id(
    df: pl.DataFrame,
    source_id_var: str,
    target_id_var: str,
    time_vars: list[str],
    env: SourceEnv,
) -> pl.DataFrame:
    """Move data from a finer ID level to a coarser one (see :func:`_change_id`)."""
    from pricu.data.id_windows import id_map

    (shift,) = _temporary_column_names(df.columns, "__downgrade_shift__")
    mapping = id_map(env, target_id_var, source_id_var, in_time=shift)
    mapping = mapping.select(source_id_var, target_id_var, shift).unique(
        subset=[source_id_var], keep="first", maintain_order=True
    )
    if mapping.schema[source_id_var] != df.schema[source_id_var]:
        mapping = mapping.with_columns(pl.col(source_id_var).cast(df.schema[source_id_var]))
    result = df.join(mapping, on=source_id_var, how="inner", maintain_order="left").sort(
        source_id_var, maintain_order=True
    )
    result = result.with_columns(
        (pl.col(tv) + pl.col(shift)).alias(tv) for tv in time_vars if tv in result.columns
    )
    return result.drop(source_id_var, shift)


# ---------------------------------------------------------------------------
# Concept-level processing helpers
# ---------------------------------------------------------------------------


def _concept_class_target_dtype(concept_class: ConceptClass) -> pl.DataType | None:
    """Map a concept class to the target Polars dtype for ``force_type``.

    Returns ``None`` for classes where no type coercion is needed (FCT, REC).
    """
    mapping: dict[ConceptClass, pl.DataType | None] = {
        ConceptClass.NUM: pl.Float64(),
        ConceptClass.UNT: pl.Float64(),
        ConceptClass.INT: pl.Int64(),
        ConceptClass.INTEGER: pl.Int64(),
        ConceptClass.CHR: pl.String(),
        ConceptClass.LGL: pl.Boolean(),
        ConceptClass.FCT: None,
        ConceptClass.REC: None,
    }
    return mapping.get(concept_class)


def _force_type(df: pl.DataFrame, col: str, target_dtype: pl.DataType) -> pl.DataFrame:
    """Cast *col* to *target_dtype* with ``strict=False``.

    Invalid values become null.  Logs the count of newly introduced nulls.
    No-op if the column already has the target dtype or is absent.

    Matches R's ``force_type()`` (``callback-itm.R``).
    """
    if col not in df.columns:
        return df
    if df.schema[col] == target_dtype:
        return df

    current = df.schema[col]

    # List columns (e.g. from list_split callback): skip cast, cannot coerce
    # List(String) to String.  The list structure is the intended output.
    if isinstance(current, pl.List):
        return df

    # Temporal → Int64: R's storage.mode(POSIXct) <- "integer" preserves the
    # datetime class.  Match that by skipping the cast.  (Affects _admityear,
    # the only int_cncpt with a Datetime val_var.)
    if isinstance(current, (pl.Datetime, pl.Duration)) and target_dtype == pl.Int64():
        return df

    # Duration → Float64: convert to minutes (matches R's as.double on difftime)
    if isinstance(current, pl.Duration) and target_dtype == pl.Float64():
        before_null = df[col].null_count()
        df = df.with_columns((pl.col(col).dt.total_microseconds() / 60_000_000).alias(col))
        after_null = df[col].null_count()
        new_null = after_null - before_null
        if new_null > 0:
            n = len(df)
            pct = 100.0 * new_null / n if n > 0 else 0.0
            logger.info(
                "lost %d (%.1f%%) entries due to coercion of '%s' to %s",
                new_null,
                pct,
                col,
                target_dtype,
            )
        return df

    before_null = df[col].null_count()
    df = df.with_columns(pl.col(col).cast(target_dtype, strict=False))
    after_null = df[col].null_count()
    new_null = after_null - before_null

    if new_null > 0:
        n = len(df)
        pct = 100.0 * new_null / n if n > 0 else 0.0
        logger.info(
            "lost %d (%.1f%%) entries due to coercion of '%s' to %s",
            new_null,
            pct,
            col,
            target_dtype,
        )

    return df


def _filter_bounds(
    df: pl.DataFrame,
    col: str,
    min_val: float | int | None,
    max_val: float | int | None,
) -> pl.DataFrame:
    """Remove rows where *col* is outside ``[min_val, max_val]``.

    Null rows are preserved (dropped later by the existing ``drop_nulls``
    step).  Logs the count and percentage of removed rows.

    Matches R's ``filter_bounds()`` (``concept-load.R``).
    """
    if col not in df.columns:
        return df
    if min_val is None and max_val is None:
        return df

    n_total = len(df)

    # Keep: null values OR within bounds
    is_null = pl.col(col).is_null()
    in_range = pl.lit(True)
    if min_val is not None:
        in_range = in_range & (pl.col(col) >= min_val)
    if max_val is not None:
        in_range = in_range & (pl.col(col) <= max_val)

    result = df.filter(is_null | in_range)
    n_removed = n_total - len(result)

    if n_removed > 0:
        pct = 100.0 * n_removed / n_total if n_total > 0 else 0.0
        logger.info(
            "removed %d (%.1f%%) rows due to out-of-range entries in '%s'",
            n_removed,
            pct,
            col,
        )

    return result


def _normalize_expected_units(
    expected_unit: str | list[str] | list[list[str]] | None,
) -> list[str] | None:
    """Flatten a concept's ``unit`` field (str / list / list[list]) to a flat list.

    Returns ``None`` when no expected unit is configured.  Mirrors how R treats
    ``x[["unit"]]`` (a possibly-nested character vector) in ``report_set_unit``.
    """
    if isinstance(expected_unit, str):
        return [expected_unit]
    if isinstance(expected_unit, list) and expected_unit:
        if isinstance(expected_unit[0], list):
            return [str(u) for sub in expected_unit for u in sub]
        return [str(u) for u in expected_unit]
    return None


@dataclass(frozen=True)
class UnitReport:
    """Outcome of analysing the observed-unit distribution against expectations.

    Produced by :func:`_analyze_unit_distribution` and consumed by
    :func:`_report_set_unit`.  Kept as a standalone value so the checking logic
    is unit-testable without going through the full concept-load pipeline.
    """

    observed: list[tuple[str | None, int, float]]  # (unit, count, pct) desc by count
    expected: list[str] | None
    unexpected: list[str]  # observed non-null units absent from ``expected``
    needs_conversion: bool  # expected is set and at least one unit is unexpected
    multiple: bool  # more than one distinct observed unit

    def distribution_str(self, keep: set[str] | None = None) -> str:
        """Render ``unit (pct%)`` pairs; optionally restricted to unit names in *keep*."""
        return ", ".join(
            f"{unit if unit is not None else 'NA'} ({pct:.1f}%)"
            for unit, _, pct in self.observed
            if keep is None or (unit is not None and str(unit) in keep)
        )


def _analyze_unit_distribution(
    df: pl.DataFrame,
    unit_var: str,
    expected_unit: str | list[str] | list[list[str]] | None,
) -> UnitReport:
    """Tabulate the units present in *unit_var* and compare with *expected_unit*.

    Pure function (no logging, no mutation) so the unit-checking policy can be
    asserted directly in tests.  Comparison is case-insensitive, matching R's
    ``tolower(nm) %in% tolower(unit)``.
    """
    expected_list = _normalize_expected_units(expected_unit)

    counts = df.group_by(unit_var).len()
    total = len(df)
    observed: list[tuple[str | None, int, float]] = []
    for unit_name, count in counts.sort("len", descending=True).iter_rows():
        pct = 100.0 * count / total if total else 0.0
        observed.append((unit_name, count, pct))

    unexpected: list[str] = []
    if expected_list:
        expected_lower = {u.lower() for u in expected_list}
        unexpected = [
            str(u) for u, _, _ in observed if u is not None and str(u).lower() not in expected_lower
        ]

    return UnitReport(
        observed=observed,
        expected=expected_list,
        unexpected=unexpected,
        needs_conversion=bool(expected_list) and bool(unexpected),
        multiple=len(observed) > 1,
    )


def _report_set_unit(
    df: pl.DataFrame,
    unit_var: str | None,
    val_var: str,
    expected_unit: str | list[str] | list[list[str]] | None,
) -> pl.DataFrame:
    """Check the observed units against the concept's expected ``unit``, then
    drop the *unit_var* column.

    Emits a user-facing :func:`logging.warning` when the observed units don't
    match what the concept declares (``needs_conversion``) or when no expectation
    is configured but the data mixes several units.  Does NOT convert units —
    the warning flags that a conversion is required so it can be resolved at the
    configuration level (e.g. fix the ``unit`` field or add a ``convert_unit``
    item callback).

    Matches R's ``report_set_unit()`` (``concept-load.R``), which reports via
    ``msg_progress``.
    """
    if unit_var is None or unit_var not in df.columns:
        return df

    if not df.is_empty():
        report = _analyze_unit_distribution(df, unit_var, expected_unit)

        if report.needs_conversion:
            logger.warning(
                "concept '%s': not all units are in %s — unexpected: %s; "
                "a unit conversion may be required (resolve at the config level "
                "via the concept 'unit' field or a convert_unit callback). "
                "Full distribution: %s",
                val_var,
                report.expected,
                report.distribution_str(set(report.unexpected)),
                report.distribution_str(),
            )
        elif report.expected is None and report.multiple:
            logger.warning(
                "concept '%s': multiple units detected and no expected unit is configured: %s",
                val_var,
                report.distribution_str(),
            )

    return df.drop(unit_var)


def _unit_concept_target(concept_cfg: ConceptConfig) -> str | None:
    """The unit an ``unt_cncpt`` converts its values to, else ``None``.

    R dispatches ``load_concepts()`` on the first class, so ``unt_cncpt``
    applies when it comes first (``dex``: ``c("unt_cncpt", "num_cncpt")``).
    ``init_cncpt.unt_cncpt`` requires a single ``unit`` string.
    """
    if concept_cfg.primary_class != ConceptClass.UNT:
        return None
    units = _normalize_expected_units(concept_cfg.unit)
    if not units:
        logger.warning(
            "concept '%s' is a unt_cncpt without a unit; values are not converted",
            concept_cfg.name,
        )
        return None
    return units[0]


def _align_item_units(
    result: IdTable | TsTable,
    val_var: str,
    unit_var: str | None,
    target_unit: str,
    unit_terms: Mapping[str, UnitTerm],
) -> IdTable | TsTable:
    """Convert one item's values to the ``unt_cncpt`` unit (R's ``align_units``).

    R's ``load_concepts.unt_cncpt()`` (``concept-load.R``) runs
    ``align_units(res, units(x))`` on the rows of all items, then
    ``filter_bounds()``, which removes the values that could not be converted.
    The conversion is row-wise (grouped by unit), so it is done per item here,
    before the items' differently named unit columns are concatenated.

    The unit column is the item's ``unit_var``, or a column a callback created
    under R's role name ``unit_var`` (``eicu_dex_med``, ``eicu_dex_inf``).
    Rate callbacks give the rate per unit of the item's time step
    (``grp_mount_to_rate``: ``ml/min`` at a 1-minute item interval; AUMC
    ``aumc_rate``: ``ml/uur`` or ``ml/min``), so this step is what puts
    ``dex`` in ``ml/hr``.
    """
    if unit_var is None or unit_var not in result.columns:
        unit_var = "unit_var" if "unit_var" in result.columns else None
    aligned = align_units(result.df, val_var, unit_var, target_unit, unit_terms)
    rebuilt = _rebuild_table(result, aligned)
    rebuilt.units = {**(rebuilt.units or {}), val_var: target_unit}
    return rebuilt


def _attach_observed_unit(
    result: IdTable | TsTable,
    val_var: str | None,
    unit_var: str | None,
) -> IdTable | TsTable:
    """Record the observed unit of *val_var* on the table's ``units`` metadata.

    Mirrors how meta-variables survive item loading: when the loaded data carries
    a single, unambiguous unit (a lone distinct non-null value in *unit_var*),
    attach it so the unit is known at the concept-loading level — even before the
    unit_var column is consumed and dropped by :func:`_report_set_unit`.  Mixed
    units are deliberately left unattached; they are flagged at concept load.
    """
    if (
        val_var is None
        or unit_var is None
        or val_var not in result.columns
        or unit_var not in result.columns
    ):
        return result
    distinct = result.df.get_column(unit_var).drop_nulls().unique().to_list()
    if len(distinct) != 1:
        return result
    unit = distinct[0]
    if unit is None or str(unit) == "":
        return result
    result.units = {**(result.units or {}), val_var: str(unit)}
    return result


def _rename_value_column(
    result: IdTable | TsTable,
    src_col: str,
    dst_col: str,
) -> IdTable | TsTable:
    """Rename a value column, carrying its observed-unit metadata across.

    :func:`_rebuild_table` drops any ``units`` entry whose column is absent, so a
    plain rename would lose the item's observed unit (keyed under the physical
    ``src_col``).  Re-key it to ``dst_col`` so the unit reaches the
    concept-loading level.
    """
    observed_unit = (result.units or {}).get(src_col)
    renamed = _rebuild_table(result, result.df.rename({src_col: dst_col}))
    if observed_unit is not None:
        renamed.units = {**(renamed.units or {}), dst_col: observed_unit}
    return renamed


def _change_index_interval(tbl: TsTable, interval: timedelta) -> TsTable:
    """Snap *tbl*'s index to *interval* (``TsTable.change_interval``), keeping a ``WinTable``.

    ``TsTable.change_interval`` returns a plain ``TsTable``; R's
    ``change_interval`` keeps a ``win_tbl`` a ``win_tbl`` (with ``dur_var``
    untouched), so rebuild one here.
    """
    rebinned = tbl.change_interval(interval)
    if isinstance(tbl, WinTable):
        rebinned = WinTable(
            rebinned.df,
            id_vars=rebinned.id_vars,
            index_var=rebinned.index_var,
            interval=rebinned.interval,
            dur_var=tbl.dur_var,
            bin_mode=rebinned.bin_mode,
            units=rebinned.units,
            validate=False,
        )
    return rebinned


# ---------------------------------------------------------------------------
# Item loading
# ---------------------------------------------------------------------------

# Registry mapping item classes to their loader functions.
# New item types are supported by adding an entry here.
_ITEM_LOADERS: dict[ItemClass, Callable[..., IdTable | TsTable]] = {}


def load_item(
    item: ItemConfig,
    env: SourceEnv,
    adapter: SourceAdapter,
    id_var: str,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    target: str = "ts_tbl",
) -> IdTable | TsTable:
    """Load data for a single item configuration.

    Dispatches to the appropriate loader function based on the item's class.

    Args:
        item: Item config from the concept dictionary.
        env: Attached source environment with imported data.
        adapter: Dataset-specific time normalization adapter.
        id_var: Preferred ID column name.
        interval: Temporal binning interval.
        bin_mode: Temporal binning strategy.
        target: Target table type (``"ts_tbl"``, ``"id_tbl"``, ``"win_tbl"``).

    Returns:
        ``TsTable`` for time series data, ``IdTable`` for static data.

    Raises:
        ValueError: If the item's class has no registered loader.
    """
    loader = _ITEM_LOADERS.get(item.class_)
    if loader is None:
        raise ValueError(
            f"Unsupported item class: '{item.class_.value}'. "
            f"Registered: {[c.value for c in _ITEM_LOADERS]}"
        )
    return loader(item, env, adapter, id_var, interval, bin_mode, target)


def _load_standard_item(
    item: ItemConfig,
    env: SourceEnv,
    adapter: SourceAdapter,
    id_var: str,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    target: str = "ts_tbl",
    pre_callback_hook: (
        Callable[
            [pl.DataFrame, ResolvedColumns, ItemConfig, SourceEnv],
            tuple[pl.DataFrame, ResolvedColumns],
        ]
        | None
    ) = None,
) -> IdTable | TsTable:
    """Load a ``sel_itm`` or ``col_itm`` item (:attr:`ItemClass.SEL`, :attr:`ItemClass.COL`)."""
    if item.table is None:
        raise ValueError("Item has no table specified")

    table_cfg = env.config.tables[item.table]
    # ID columns the source derives at load time count as table columns, so
    # the "deepest available id" resolution below can choose them.
    derived_ids = [
        c for c in adapter.derived_id_vars(item.table) if c not in table_cfg.ricu_col_names
    ]
    table_columns = table_cfg.ricu_col_names + derived_ids

    # Resolve actual ID var for this table (may differ from preferred)
    actual_id_var = adapter.load_id_var(table_columns) or _resolve_table_id_var(
        env.config, table_columns, id_var
    )

    cols = resolve_columns(item, table_cfg, actual_id_var)

    # Build list of columns to select (include extra cols needed by callbacks)
    select_cols = _build_select_list(cols, table_columns, item)

    # 1. Start lazy scan
    lf = env[item.table].lazy()

    # 2. Filter rows (sel_itm: exact match; rgx_itm: regex match)
    if item.class_ in (ItemClass.SEL, ItemClass.SIC, ItemClass.HRD) and item.ids and cols.sub_var:
        ids = item.ids
        # Cast IDs to match the column dtype (e.g. a config with string
        # IDs like "1006" for chartevents.itemid which is Int64).
        col_dtype = lf.collect_schema()[cols.sub_var]
        if col_dtype.is_integer() and any(isinstance(v, str) for v in ids):
            ids = [int(v) if isinstance(v, str) else v for v in ids]
        elif col_dtype == pl.Utf8 and any(isinstance(v, (int, float)) for v in ids):
            ids = [str(v) if isinstance(v, (int, float)) else v for v in ids]
        lf = lf.filter(pl.col(cols.sub_var).is_in(ids))
    elif item.class_ in (ItemClass.RGX,) and item.regex and cols.sub_var:
        # R uses grepl(regex, x, ignore.case=TRUE, perl=TRUE)
        pattern = f"(?i){item.regex}"
        # Polars (regex crate) doesn't support lookaheads like (?!...).
        # Detect them and split into a positive match + exclusion filter.
        lookahead_match = _re.search(r"\(\?!([^)]+)\)", pattern)
        if lookahead_match:
            exclude_pat = lookahead_match.group(1)
            clean_pattern = _re.sub(r"\(\?![^)]+\)\*?", "", pattern)
            lf = lf.filter(
                pl.col(cols.sub_var).str.contains(clean_pattern, literal=False)
                & ~pl.col(cols.sub_var).str.contains(f"(?i){exclude_pat}", literal=False)
            )
        else:
            lf = lf.filter(pl.col(cols.sub_var).str.contains(pattern, literal=False))

    # 2b. Derive load-time id columns (after filtering: only matching rows)
    if any(c in select_cols for c in derived_ids):
        lf = adapter.add_derived_ids(lf, item.table, env)

    # 3. Select columns
    lf = lf.select(select_cols)

    # 4. Collect
    df = lf.collect()

    # Intersect time_vars with actually selected columns
    effective_time_vars = [tv for tv in cols.time_vars if tv in df.columns]

    # 5. Normalize time (skip for RAW mode)
    if bin_mode != BinMode.RAW and effective_time_vars:
        df = adapter.normalize_time(df, effective_time_vars, cols.id_var, env)

    # 5a. dur_is_end conversion for win_tbl items (R's load_win lines 640-641)
    # dur_var is an end-time column that was normalized as a time offset.
    # Convert to pure duration: dur_var = dur_var - index_var.
    # After this, dur_var is a relative duration and must NOT be snapped
    # to the target interval grid or adjusted by change_id.
    win_dur_var = cols.dur_var
    if win_dur_var and win_dur_var in df.columns and cols.index_var in df.columns:
        df = df.with_columns((pl.col(win_dur_var) - pl.col(cols.index_var)).alias(win_dur_var))
        # R's as_win_tbl(interval=mins(1L)) snaps dur_var to 1-minute grid
        # via change_interval → floor_difftime. This ensures dur_var is at
        # least 1 minute (or 0 for sub-minute durations floored to 0).
        one_min_us = 60_000_000
        if isinstance(df.schema[win_dur_var], pl.Duration):
            df = df.with_columns(_snap_duration_expr(win_dur_var, one_min_us, BinMode.LEFT))

    # Exclude dur_var from time operations (R's load_win line 647:
    # setdiff(time_vars, dur_var))
    non_dur_time_vars = (
        [tv for tv in cols.time_vars if tv != win_dur_var] if win_dur_var else cols.time_vars
    )

    # 5b. Change ID if table's native ID differs from preferred
    # (e.g., labevents has hadm_id but not stay_id in MIIV)
    actual_id = cols.id_var
    if actual_id != id_var and bin_mode != BinMode.RAW:
        time_cols = [tv for tv in non_dur_time_vars if tv in df.columns]
        # R's upgrade_id.id_tbl uses a plain merge (not rolling join).
        # Only pass index_var for ts_tbl/win_tbl targets so _change_id
        # uses the rolling join path; id_tbl gets the plain inner join.
        change_id_index = cols.index_var if target != "id_tbl" else None
        df = _change_id(
            df,
            actual_id,
            id_var,
            time_cols,
            env,
            adapter,
            env.config,
            index_var=change_id_index,
        )
        # Update cols to use the new id_var
        cols = ResolvedColumns(
            id_var=id_var,
            index_var=cols.index_var,
            time_vars=cols.time_vars,
            val_var=cols.val_var,
            unit_var=cols.unit_var,
            sub_var=cols.sub_var,
            dur_var=cols.dur_var,
        )

    # Apply item-level interval override (e.g. dex CV item uses 1-min bins).
    # R's do_itm_load.itm loads at coalesce(interval(x), interval); the
    # caller's interval is restored after the callback (step 10).
    caller_interval = interval
    if item.interval is not None:
        try:
            h, m, s = (int(x) for x in item.interval.split(":"))
            interval = timedelta(hours=h, minutes=m, seconds=s)
        except (ValueError, AttributeError):
            pass  # keep concept-level interval on parse failure

    # 6. Bin to interval (only for LEFT/RIGHT modes with time vars)
    # This matches R's load_ts which calls change_interval(res, interval, time_vars)
    # and snaps ALL time columns to the interval grid, not just index_var.
    if bin_mode in (BinMode.LEFT, BinMode.RIGHT):
        interval_us = int(interval.total_seconds() * 1_000_000)
        time_cols_to_snap = [
            tv
            for tv in non_dur_time_vars
            if tv in df.columns and isinstance(df.schema[tv], pl.Duration)
        ]
        if time_cols_to_snap:
            # Sort before snapping so that rows within the same bin end up
            # in ascending-original-offset order (stable sort).  R's
            # change_interval preserves this ordering and callbacks like
            # create_intervals depend on the last duplicate row being the
            # one with the largest original offset.
            #
            # For id_tbl targets, R only sorts by id_var (via set_id_vars
            # in change_id_helper).  Including index_var would change the
            # intra-group order and cause ``first`` aggregation to pick a
            # different row than R (e.g. for the ``adm`` concept).
            if target == "id_tbl":
                sort_keys = [cols.id_var] if cols.id_var in df.columns else []
            else:
                sort_keys = [c for c in [cols.id_var, cols.index_var] if c in df.columns]
            if sort_keys:
                df = df.sort(sort_keys, maintain_order=True)
            df = df.with_columns(
                [_snap_duration_expr(tv, interval_us, bin_mode) for tv in time_cols_to_snap]
            )

    # Use item-level target override if present
    effective_target = item.target or target

    # 6b. Pre-callback hook (lets an item loader prepare the data, e.g. join a
    #     reference table and set unit_var, before the callback runs).
    if pre_callback_hook is not None and df is not None:
        df, cols = pre_callback_hook(df, cols, item, env)

    # 7. Item-level callbacks (R's do_callback.itm, callback-itm.R)
    # NOTE: sub_var is dropped AFTER the callback so callbacks like
    # eicu_rate_kg() can access it to extract unit information.
    if item.callback is not None:
        from pricu.data.callbacks import parse_callback

        cb_fn = parse_callback(item.callback)
        if cb_fn is not None:
            # Build a typed table so the callback receives metadata
            # (index_var, interval, id_vars) intrinsically — matching R
            # where callbacks receive a ts_tbl and call index_var(x) etc.
            pre_cb_table = _make_table(df, cols, effective_target, interval, bin_mode=bin_mode)
            item_vars = _item_var_kwargs(item)
            cb_result = cb_fn(
                pre_cb_table,
                **item_vars,
                val_var=cols.val_var,
                unit_var=cols.unit_var,
                sub_var=cols.sub_var,
                index_var=cols.index_var,
                id_var=cols.id_var,
                env=env,
                interval=interval,
                bin_mode=bin_mode,
            )
            if cb_result is not None:
                df = wrap_callback_result(cb_result, pre_cb_table)  # type: ignore[assignment]

    # 7b. Drop sub_var now that the callback has run
    if (
        df is not None
        and cols.sub_var
        and cols.sub_var in df.columns
        and cols.sub_var != cols.val_var
    ):
        df = df.drop(cols.sub_var)

    # 7c. Drop extra callback-input columns that shouldn't appear in output
    # (stop_var, end_var, grp_var, weight_var, etc. that were needed by the
    # callback but are not semantic output columns).
    if df is not None:
        # Columns that are legitimately part of the output
        output_cols = {cols.id_var, cols.index_var, cols.val_var, cols.unit_var, cols.dur_var}
        output_cols.discard(None)
        # Extra columns selected for the callback (may or may not be in df now)
        extra_selected = set(_item_var_kwargs(item).values())
        # Columns created by the callback (not in original select_cols)
        original_cols = set(select_cols)
        new_from_callback = {c for c in df.columns if c not in original_cols}
        # Final set to keep: output_cols + new_from_callback
        # (time_vars are kept only if they're in output_cols — extra time
        # columns like storetime are dropped alongside callback-input cols)
        keep = output_cols | new_from_callback
        drop_cols = [
            c for c in df.columns if c not in keep and (c in extra_selected or c in cols.time_vars)
        ]
        if drop_cols:
            df = df.drop(drop_cols)

    # 8. Construct typed table
    result = _make_table(df, cols, effective_target, interval, bin_mode=bin_mode)

    # 9. Rename item-level field overrides to role names (R's do_callback.itm).
    # R calls rename_cols(res, names(var), unlst(var)) after the callback,
    # renaming columns from their physical names to their field names.
    # This affects:
    #   - explicit index_var overrides → renamed to "index_var"
    #   - aux_time fields → renamed to "aux_time"
    # Table-inherited columns (like hr's "observationoffset") are NOT renamed.
    if item.index_var is not None and isinstance(result, TsTable):
        actual_index = result.index_var
        if actual_index != "index_var" and actual_index in result.columns:
            new_df = result.df.rename({actual_index: "index_var"})
            result = TsTable(
                new_df,
                id_vars=result.id_vars,
                index_var="index_var",
                interval=result.interval,
                bin_mode=result.bin_mode,
                validate=False,
            )

    # 9a. Rename aux_time → "aux_time" when it overwrites the index column.
    # When item.aux_time references the same physical column as the table's
    # index_var, R renames that column from its physical name to "aux_time",
    # which then becomes the new index_var of the output table.
    if (
        item.aux_time is not None
        and isinstance(result, TsTable)
        and item.aux_time == cols.index_var
        and result.index_var == cols.index_var
        and result.index_var != "aux_time"
        and result.index_var in result.columns
    ):
        new_df = result.df.rename({result.index_var: "aux_time"})
        result = TsTable(
            new_df,
            id_vars=result.id_vars,
            index_var="aux_time",
            interval=result.interval,
            bin_mode=result.bin_mode,
            validate=False,
        )

    # 9b. Rename dur_var to "dur_var" (R's do_callback.itm do_rename).
    # R renames dur_var from its actual name (e.g., "drugstopoffset",
    # "endtime") to the role name "dur_var" in the output.
    if isinstance(result, WinTable) and result.dur_var != "dur_var":
        actual_dur = result.dur_var
        if actual_dur in result.columns:
            new_df = result.df.rename({actual_dur: "dur_var"})
            result = WinTable(
                new_df,
                id_vars=result.id_vars,
                index_var=result.index_var,
                interval=result.interval,
                dur_var="dur_var",
                bin_mode=result.bin_mode,
                validate=False,
            )

    # 10. Back to the caller's interval (R's load_concepts.itm:
    # ``if (is_ts_tbl(res)) change_interval(res, interval, index_var(res))``).
    # An item with its own interval was binned and passed through its callback
    # at that interval; only the index is snapped back, so dur_var and other
    # time columns keep the item's resolution, as in R. Rows that now share a
    # bin are left to the concept-level aggregation, as in R. Without an
    # item-level interval this is a no-op (R's change_interval returns early
    # when the intervals are equal); id_tbl results are left alone.
    if isinstance(result, TsTable) and result.interval != caller_interval:
        result = _change_index_interval(result, caller_interval)

    # Preserve the observed unit on the item table so it is known at the
    # concept-loading level. val_var here is the physical value
    # column; _load_concept remaps the metadata key to the concept name.
    result = _attach_observed_unit(result, cols.val_var, cols.unit_var)

    return result


_ITEM_LOADERS[ItemClass.SEL] = _load_standard_item
_ITEM_LOADERS[ItemClass.COL] = _load_standard_item
_ITEM_LOADERS[ItemClass.RGX] = _load_standard_item


def _sic_pre_callback(
    df: pl.DataFrame,
    cols: ResolvedColumns,
    item: ItemConfig,
    env: SourceEnv,
) -> tuple[pl.DataFrame, ResolvedColumns]:
    """Pre-callback hook for SIC items: merge d_references and set unit_var.

    Matches R's ``do_itm_load.sic_itm`` (merge units) +
    ``do_callback.sic_itm`` (set unit_var = "referenceunit") ordering,
    so that callbacks like ``convert_unit`` and ``sic_rate_kg`` see the
    correct unit column.
    """
    sub_var = item.sub_var
    if (
        "d_references" in env.config.tables
        and sub_var is not None
        and sub_var in df.columns
        and item.ids
    ):
        d_ref = env["d_references"].df
        unit_info = (
            d_ref.filter(pl.col("referenceglobalid").is_in(item.ids))
            .select(pl.col("referenceglobalid"), pl.col("referenceunit"))
            .unique()
        )
        df = df.join(
            unit_info,
            left_on=sub_var,
            right_on="referenceglobalid",
            how="left",
        )
    # R's do_callback.sic_itm: set unit_var = "referenceunit" if not set
    if cols.unit_var is None:
        cols = ResolvedColumns(
            id_var=cols.id_var,
            index_var=cols.index_var,
            time_vars=cols.time_vars,
            val_var=cols.val_var,
            unit_var="referenceunit",
            sub_var=cols.sub_var,
            dur_var=cols.dur_var,
        )
    return df, cols


def _load_sic_item(
    item: ItemConfig,
    env: SourceEnv,
    adapter: SourceAdapter,
    id_var: str,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    target: str = "ts_tbl",
) -> IdTable | TsTable:
    """Load a ``sic_itm`` item: standard sel_itm loading + d_references unit merge.

    SIC items behave like ``sel_itm`` (filter by sub_var IN ids) but additionally
    join the ``d_references`` table to obtain ``referenceunit`` as the unit column.
    The merge happens BEFORE the callback via a pre_callback_hook, matching R's
    execution order in ``do_itm_load.sic_itm`` + ``do_callback.sic_itm``.
    """
    return _load_standard_item(
        item,
        env,
        adapter,
        id_var,
        interval,
        bin_mode,
        target,
        pre_callback_hook=_sic_pre_callback,
    )


_ITEM_LOADERS[ItemClass.SIC] = _load_sic_item


# ---------------------------------------------------------------------------
# HRD (HiRID) item loader
# ---------------------------------------------------------------------------


def _hrd_pre_callback(
    df: pl.DataFrame,
    cols: ResolvedColumns,
    item: ItemConfig,
    env: SourceEnv,
) -> tuple[pl.DataFrame, ResolvedColumns]:
    """Pre-callback hook for HiRID items: merge ``variables`` table for units.

    Mirrors R's ``init_itm.hrd_itm`` (concept-utils.R:181) which calls
    ``get_hirid_ids()`` to load unit info from the ``variables`` table,
    so that callbacks like ``convert_unit`` see the correct ``unit`` column.
    """
    sub_var = item.sub_var
    if (
        "variables" in env.config.tables
        and sub_var is not None
        and sub_var in df.columns
        and item.ids
    ):
        var_df = env["variables"].df
        unit_info = (
            var_df.filter(pl.col("id").is_in(item.ids))
            .select(pl.col("id"), pl.col("unit"))
            .drop_nulls()  # R's rm_na(units) — remove rows with null unit
            .unique()
        )
        df = df.join(
            unit_info,
            left_on=sub_var,
            right_on="id",
            how="left",
        )
    # R's init_itm.hrd_itm stores units alongside ids; set unit_var if absent
    if cols.unit_var is None:
        cols = ResolvedColumns(
            id_var=cols.id_var,
            index_var=cols.index_var,
            time_vars=cols.time_vars,
            val_var=cols.val_var,
            unit_var="unit",
            sub_var=cols.sub_var,
            dur_var=cols.dur_var,
        )
    return df, cols


def _load_hrd_item(
    item: ItemConfig,
    env: SourceEnv,
    adapter: SourceAdapter,
    id_var: str,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    target: str = "ts_tbl",
) -> IdTable | TsTable:
    """Load an ``hrd_itm`` item: standard sel_itm loading + variables unit merge.

    HiRID items behave like ``sel_itm`` (filter by sub_var IN ids) but
    additionally join the ``variables`` table to obtain ``unit`` as the
    unit column.  The merge happens BEFORE the callback via a
    pre_callback_hook, matching R's execution order.
    """
    return _load_standard_item(
        item,
        env,
        adapter,
        id_var,
        interval,
        bin_mode,
        target,
        pre_callback_hook=_hrd_pre_callback,
    )


_ITEM_LOADERS[ItemClass.HRD] = _load_hrd_item


def _load_fun_item(
    item: ItemConfig,
    env: SourceEnv,
    adapter: SourceAdapter,
    id_var: str,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    target: str = "ts_tbl",
) -> IdTable | TsTable | None:
    """Load a ``fun_itm`` item: the callback IS the data loader.

    For ``fun_itm`` items there is no table to query — the callback
    generates data (typically by forwarding to another concept via
    ``fwd_concept()``).  The callback receives ``df=None`` along with
    the usual keyword arguments (including the caller's id variable, interval
    and bin mode) and must return a DataFrame.

    A callback raising :class:`ConceptUnavailableError` (e.g. a forwarded
    concept the source does not provide) makes the item unavailable
    (``None``); every other error propagates. An item without a callback, or
    a callback that returns anything but a table, is a configuration error
    and raises.

    Corresponds to R's ``load_ts.fun_itm`` / ``do_callback.fun_itm``.
    """
    where = f"source {env.config.name!r}"
    if item.callback is None:
        raise ValueError(f"fun_itm item of {where} has no callback")

    from pricu.data.callbacks import parse_callback

    # A callback string that does not parse is a configuration error and
    # raises; only an unavailable concept makes the item itself unavailable.
    cb_fn = parse_callback(item.callback)
    assert cb_fn is not None  # parse_callback only returns None for a None string

    item_vars = _item_var_kwargs(item)
    try:
        result = cb_fn(
            None,  # df = None for fun_itm
            **item_vars,
            val_var=item.val_var or "val_var",
            unit_var=item.unit_var,
            index_var=item.index_var,
            env=env,
            interval=interval,
            id_var=id_var,
            bin_mode=bin_mode,
            win_type=item.win_type,
        )
    except ConceptUnavailableError as exc:
        logger.info("fun_itm callback %s: concept unavailable: %s", item.callback, exc)
        return None

    # If the callback returned a typed table, return it directly
    if isinstance(result, (TsTable, IdTable, WinTable)):
        return result

    if not isinstance(result, pl.DataFrame):
        raise TypeError(
            f"fun_itm callback {item.callback!r} of {where} returned "
            f"{type(result).__name__}; expected a table"
        )

    # Build a typed table from the returned DataFrame
    # Detect the index_var as the first Duration column not equal to id_var
    index_var: str | None = None
    for col in result.columns:
        if isinstance(result.schema[col], pl.Duration) and col != id_var:
            index_var = col
            break

    if index_var is not None:
        return TsTable(
            result,
            id_vars=[id_var],
            index_var=index_var,
            interval=interval,
            bin_mode=bin_mode,
            validate=False,
        )
    return IdTable(result, id_vars=[id_var], validate=False)


_ITEM_LOADERS[ItemClass.FUN] = _load_fun_item  # type: ignore[assignment]


_ITEM_NON_VAR_FIELDS = frozenset(
    {
        "class_",
        "table",
        "callback",
        "ids",
        "regex",
        "unit_val",
        "target",
        "interval",
        "win_type",
        "time_var",
        "time_vars",
        # Resolved separately via ResolvedColumns
        "val_var",
        "unit_var",
        "sub_var",
        "index_var",
    }
)


def _item_var_kwargs(item: ItemConfig) -> dict[str, str]:
    """Extract column-reference variable fields from an item config.

    Returns ``{field_name: column_name}`` for non-None string fields that
    represent column references.  Mirrors R's
    ``c(get_itm_var(x, "meta_vars"), get_itm_var(x, "data_vars"))``.
    """
    return {
        k: v
        for k, v in item.model_dump(exclude_none=True).items()
        if k not in _ITEM_NON_VAR_FIELDS and isinstance(v, str)
    }


class ConceptUnavailableError(ValueError):
    """A concept has no (loadable) items for the attached source."""


class MissingColumnError(ValueError):
    """An item references a column that its table config does not declare."""


def _check_item_columns(
    cols: ResolvedColumns,
    table_columns: list[str],
    item: ItemConfig | None,
    synthesized: frozenset[str],
) -> None:
    """Raise if any column the item references is not declared for its table.

    Silently dropping such a column from the selection would let e.g. a
    ``col_itm`` with a missing ``val_var`` return every row of the table as
    the concept, without a value column.
    """
    refs: dict[str, str] = {
        role: name
        for role, name in (
            ("index_var", cols.index_var),
            ("val_var", cols.val_var),
            ("unit_var", cols.unit_var),
            ("sub_var", cols.sub_var),
            ("dur_var", cols.dur_var),
        )
        if name is not None
    }
    refs |= {f"time_vars[{i}]": tv for i, tv in enumerate(cols.time_vars)}
    if item is not None:
        refs |= _item_var_kwargs(item)
    available = set(table_columns)
    missing = {
        role: name
        for role, name in refs.items()
        if name not in available and name not in synthesized
    }
    if missing:
        table = item.table if item is not None else "?"
        raise MissingColumnError(
            f"Item on table '{table}' references column(s) not declared in the "
            f"table config: {missing}"
        )


def _build_select_list(
    cols: ResolvedColumns,
    table_columns: list[str],
    item: ItemConfig | None = None,
    synthesized: frozenset[str] = frozenset(),
) -> list[str]:
    """Build the list of columns to select from the table.

    Every referenced column must be declared in *table_columns*, except
    those in *synthesized* (created by the loader itself, e.g. the triage
    time column); otherwise :class:`MissingColumnError` is raised.
    Extra item fields (stop_var, end_var, grp_var, …) are included so
    that item callbacks have access to them.
    """
    _check_item_columns(cols, table_columns, item, synthesized)

    needed: set[str] = {cols.id_var}
    needed.update(c for c in cols.time_vars if c not in synthesized)

    for c in (cols.val_var, cols.unit_var, cols.sub_var):
        if c and c not in synthesized:
            needed.add(c)

    # Extra columns needed by callbacks
    if item is not None:
        needed.update(c for c in _item_var_kwargs(item).values() if c not in synthesized)

    # Preserve a stable order: id first, then time, then data
    ordered: list[str] = []
    for c in table_columns:
        if c in needed:
            ordered.append(c)

    return ordered


def _make_table(
    df: pl.DataFrame | IdTable | TsTable | WinTable,
    cols: ResolvedColumns,
    target: str,
    interval: timedelta,
    bin_mode: BinMode = BinMode.LEFT,
) -> IdTable | TsTable | WinTable:
    """Construct the appropriately-typed table from a DataFrame or typed table."""
    # Unwrap typed tables — we rebuild with the correct metadata below.
    if isinstance(df, IdTable):
        df = df.df

    if target == "id_tbl":
        return IdTable(df, id_vars=[cols.id_var], validate=False)

    if target == "ts_tbl":
        if cols.index_var is None or cols.index_var not in df.columns:
            # No time column → fall back to IdTable
            return IdTable(df, id_vars=[cols.id_var], validate=False)
        return TsTable(
            df,
            id_vars=[cols.id_var],
            index_var=cols.index_var,
            interval=interval,
            bin_mode=bin_mode,
            validate=False,
        )

    if target == "win_tbl":
        if cols.index_var is None or cols.index_var not in df.columns:
            return IdTable(df, id_vars=[cols.id_var], validate=False)
        # Determine dur_var column name
        dv = cols.dur_var if (cols.dur_var and cols.dur_var in df.columns) else None
        if dv is None and "dur_var" in df.columns:
            dv = "dur_var"  # created by a callback such as ts_to_win_tbl
        if dv is not None:
            return WinTable(
                df,
                id_vars=[cols.id_var],
                index_var=cols.index_var,
                interval=interval,
                dur_var=dv,
                bin_mode=bin_mode,
                validate=False,
            )
        # No dur_var available yet — fall back to TsTable
        # (dur_var may be added later by a concept-level callback)
        return TsTable(
            df,
            id_vars=[cols.id_var],
            index_var=cols.index_var,
            interval=interval,
            bin_mode=bin_mode,
            validate=False,
        )

    raise ValueError(f"Unknown target table type: '{target}'")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

# Maps R/config aggregation names → Polars Expr method names.
# "any" and "all" are special-cased in _build_agg_expr.
_AGG_METHOD_MAP: dict[str, str] = {
    "median": "median",
    "mean": "mean",
    "min": "min",
    "max": "max",
    "sum": "sum",
    "first": "first",
    "last": "last",
    "prod": "product",
    "var": "var",
    "sd": "std",
    "list": "implode",  # collect into list
}

_ALL_AGG_FUNCTIONS = set(_AGG_METHOD_MAP) | {"any", "all"}


def _build_agg_expr(col: str, func_name: str) -> pl.Expr:
    """Build a Polars aggregation expression for a single column.

    For ``any``/``all`` uses sum-then-boolean logic matching R's gforce:
    ``any`` → ``sum > 0``, ``all`` → ``sum == count``.
    """
    if func_name == "any":
        return (pl.col(col).sum() > 0).alias(col)
    if func_name == "all":
        return (pl.col(col).sum() == pl.col(col).count()).alias(col)
    method = _AGG_METHOD_MAP.get(func_name)
    if method is None:
        raise ValueError(
            f"Unknown aggregation function '{func_name}'. Supported: {sorted(_ALL_AGG_FUNCTIONS)}"
        )
    result: pl.Expr = getattr(pl.col(col), method)()
    return result


def _detect_agg_function(df: pl.DataFrame, data_cols: list[str]) -> str:
    """Auto-detect a single aggregation function when all columns share a type category.

    Matches R's ``aggregate.id_tbl()`` dispatch:

    - numeric / Duration → ``"median"``
    - Boolean → ``"any"``
    - String / Categorical → ``"first"``

    For mixed types, drops String/Categorical columns and retries with the
    remaining columns (graceful fallback matching R's behaviour where extra
    string columns from the table are simply ignored).

    Raises:
        ValueError: If columns have mixed type categories even after dropping strings.
    """
    types = [df.schema[c] for c in data_cols]

    if all(t.is_numeric() or isinstance(t, pl.Duration) for t in types):
        return "median"
    if all(t == pl.Boolean for t in types):
        return "any"
    if all(t in (pl.String, pl.Utf8, pl.Categorical) or t == pl.String for t in types):
        return "first"

    # Mixed types: try to detect from non-string columns only
    primary_cols = [
        c
        for c in data_cols
        if df.schema[c] not in (pl.String, pl.Utf8, pl.Categorical)
        and str(df.schema[c]) not in ("String", "Categorical", "Utf8")
    ]
    if primary_cols and len(primary_cols) < len(data_cols):
        return _detect_agg_function(df, primary_cols)

    type_map = {c: str(df.schema[c]) for c in data_cols}
    raise ValueError(
        f"Cannot auto-detect a single aggregation function for mixed data types. "
        f"Column types: {type_map}"
    )


def _aggregate_duplicates(
    df: pl.DataFrame,
    meta_vars: list[str],
    agg_func_name: str | None,
) -> pl.DataFrame:
    """Aggregate duplicate rows within the same time bin.

    Args:
        df: DataFrame that may have duplicate ``[id, time]`` rows.
        meta_vars: Group-by columns (ID vars + index var).
        agg_func_name: Aggregation function name (``"median"``, ``"mean"``, etc.)
            or ``None`` to auto-detect by column data type.

    Returns:
        DataFrame with at most one row per ``meta_vars`` group.
    """
    if df.is_empty():
        return df

    # Separate Duration columns (structural metadata like dur_var in win_tbl)
    # from data columns that need user-specified aggregation.
    dur_cols = [
        c for c in df.columns if c not in meta_vars and isinstance(df.schema[c], pl.Duration)
    ]
    data_cols = [
        c for c in df.columns if c not in meta_vars and not isinstance(df.schema[c], pl.Duration)
    ]
    if not data_cols and not dur_cols:
        return df.unique(subset=meta_vars)

    # Auto-detect if no function specified
    if agg_func_name is None:
        try:
            agg_func_name = _detect_agg_function(df, data_cols)
        except ValueError:
            agg_func_name = "first"

        # _detect_agg_function may return a non-string function (e.g., "any")
        # after internally filtering out string columns.  We must drop those
        # string columns from data_cols too, otherwise aggregation fails.
        if agg_func_name not in ("first",):
            primary_cols = [
                c
                for c in data_cols
                if str(df.schema[c]) not in ("String", "Categorical", "Utf8", "Enum")
            ]
            if primary_cols and len(primary_cols) < len(data_cols):
                drop_cols = [c for c in data_cols if c not in primary_cols]
                df = df.drop(drop_cols)
                data_cols = primary_cols

    agg_exprs = [_build_agg_expr(col, agg_func_name) for col in data_cols]
    # Duration columns (e.g., dur_var in win_tbl) use max aggregation.
    # When multiple items contribute rows at the same (id, time), max picks
    # the longest duration, matching R's behavior.
    agg_exprs.extend(pl.col(c).max().alias(c) for c in dur_cols)
    return df.group_by(meta_vars, maintain_order=True).agg(agg_exprs)


def expand_aggregated(tbl: WinTable, aggregate: bool | str | None = None) -> TsTable:
    """Expand a :class:`WinTable` to time steps, aggregating overlapping windows.

    As ricu does when it merges a ``win_tbl``.

    Args:
        tbl: The windows.
        aggregate: As for :func:`~pricu.load_concept`, but ``None`` and
            ``True`` ignore the concept's setting.

    Returns:
        The expanded :class:`TsTable`.
    """
    expanded = tbl.expand()
    if aggregate is False:
        return expanded
    func = aggregate if isinstance(aggregate, str) else None
    df = _aggregate_duplicates(expanded.df, expanded.meta_vars(), func)
    return TsTable(
        df,
        id_vars=expanded.id_vars,
        index_var=expanded.index_var,
        interval=expanded.interval,
        bin_mode=expanded.bin_mode,
        units=expanded.units,
        validate=False,
    )


# ---------------------------------------------------------------------------
# Concept loading API
# ---------------------------------------------------------------------------


def _resolve_aggregate(
    concept_cfg: ConceptConfig,
    user_aggregate: bool | str | None,
) -> str | None | Literal[False]:
    """Resolve the aggregation function to use.

    Returns:
        ``str``: Explicit function name (e.g., ``"median"``).
        ``None``: Auto-detect by data type (matches R's default).
        ``False``: Skip aggregation entirely.
    """
    if user_aggregate is False:
        return False
    if isinstance(user_aggregate, str):
        return user_aggregate
    # user_aggregate is None or True → fall back to concept config
    cfg_agg = concept_cfg.aggregate
    if cfg_agg is None:
        return None  # triggers auto-detection
    if isinstance(cfg_agg, str):
        return cfg_agg
    # A list aggregate (rec_cncpt) is resolved per sub-concept by
    # _resolve_rec_aggregate; here it falls back to auto-detection.
    return None


def _rebuild_table(
    original: IdTable | TsTable | WinTable,
    new_df: pl.DataFrame,
) -> IdTable | TsTable | WinTable:
    """Reconstruct a typed table with new data, preserving metadata.

    Filters ``id_vars`` to only those present in *new_df* so that column
    renames (e.g. val_var → concept_name) don't leave stale references.
    """
    new_cols = set(new_df.columns)
    id_vars = [v for v in original.id_vars if v in new_cols] or None
    new_units = {k: v for k, v in (original.units or {}).items() if k in new_cols} or None
    if isinstance(original, WinTable):
        if original.dur_var in new_cols:
            return WinTable(
                new_df,
                id_vars=id_vars,
                index_var=original.index_var,
                interval=original.interval,
                dur_var=original.dur_var,
                bin_mode=original.bin_mode,
                units=new_units,
                validate=False,
            )
        # dur_var dropped → degrade to TsTable
        if original.index_var in new_cols:
            return TsTable(
                new_df,
                id_vars=id_vars,
                index_var=original.index_var,
                interval=original.interval,
                bin_mode=original.bin_mode,
                units=new_units,
                validate=False,
            )
        return IdTable(new_df, id_vars=id_vars, units=new_units, validate=False)
    if isinstance(original, TsTable):
        return TsTable(
            new_df,
            id_vars=id_vars,
            index_var=original.index_var,
            interval=original.interval,
            bin_mode=original.bin_mode,
            units=new_units,
            validate=False,
        )
    return IdTable(new_df, id_vars=id_vars, units=new_units, validate=False)


def _resolve_rec_aggregate(
    concept_cfg: ConceptConfig,
    user_aggregate: bool | str | None,
    sub_index: int,
) -> bool | str | None:
    """Resolve aggregation for a single sub-concept of a rec_cncpt.

    R's ``load_concepts.rec_cncpt`` applies per-sub aggregation from the
    concept config's aggregate list.  If the user passes an explicit aggregate,
    it overrides (via ``coalesce``).

    Args:
        concept_cfg: The rec_cncpt configuration.
        user_aggregate: User-supplied aggregate override (or None).
        sub_index: Index of the sub-concept in the concepts list.

    Returns:
        Aggregate to pass to ``_load_concept()`` for this sub-concept.
    """
    # User override takes precedence
    if isinstance(user_aggregate, str) or user_aggregate is False:
        return user_aggregate

    cfg_agg = concept_cfg.aggregate
    if cfg_agg is None:
        return None

    if isinstance(cfg_agg, str):
        return cfg_agg

    # List form: one per sub-concept
    if isinstance(cfg_agg, list) and sub_index < len(cfg_agg):
        item = cfg_agg[sub_index]
        if isinstance(item, str):
            return item
        if isinstance(item, bool) and item is False:
            return False
        if isinstance(item, list):
            # Nested list: e.g., ["sum"] or [false]
            if len(item) == 1:
                inner = item[0]
                if isinstance(inner, str):
                    return inner
                if isinstance(inner, bool) and inner is False:
                    return False
            return None
        return None

    return None


def _sub_concept_calls(
    concept_cfg: ConceptConfig,
    interval: timedelta,
    aggregate: bool | str | None,
) -> tuple[timedelta, list[tuple[str, bool | str | None]]]:
    """How a recursive concept loads its sub-concepts.

    Returns the interval the sub-concepts are loaded at (the concept's own
    ``interval`` overrides the caller's; R: ``coalesce(x[["interval"]],
    interval)``) and ``(sub_name, aggregate)`` per sub-concept, in config order.
    Shared by :func:`load_rec_concept` and the parallel loader's planner so
    both derive identical sub-concept calls.
    """
    effective_interval = interval
    if concept_cfg.interval is not None:
        # Parse interval string like "00:01:00"
        parts = concept_cfg.interval.split(":")
        if len(parts) == 3:
            h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
            effective_interval = timedelta(hours=h, minutes=m, seconds=s)
    calls = [
        (sub_name, _resolve_rec_aggregate(concept_cfg, aggregate, i))
        for i, sub_name in enumerate(concept_cfg.concepts or [])
    ]
    return effective_interval, calls


def _resolve_concept_callback(
    callback_str: str,
) -> Callable[..., IdTable | TsTable]:
    """Resolve a concept-level callback string to a callable.

    Simple names (e.g., ``"bmi"``) are looked up in ``CONCEPT_CALLBACKS``.
    Parameterized calls (``"name(args)"``) are ``eval()``'d using the concept
    callbacks as namespace.
    """
    from pricu.data.callbacks.concept_callbacks import CONCEPT_CALLBACKS

    # Try direct lookup first
    if callback_str in CONCEPT_CALLBACKS:
        return CONCEPT_CALLBACKS[callback_str]  # type: ignore[return-value]

    # Parameterized callback — eval with CONCEPT_CALLBACKS as namespace
    try:
        result = eval(callback_str, {"__builtins__": {}}, CONCEPT_CALLBACKS)  # noqa: S307
    except Exception as exc:
        raise ValueError(f"Failed to resolve concept callback: {callback_str!r}") from exc

    if callable(result):
        return result  # type: ignore[no-any-return]

    raise ValueError(f"Concept callback did not evaluate to a callable: {callback_str!r}")


def load_rec_concept(
    concept_name: str,
    concept_cfg: ConceptConfig,
    env: SourceEnv,
    *,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    id_type: str | None = None,
    patient_ids: PatientIds | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
    _memo: _ConceptMemo | None = None,
) -> IdTable | TsTable:
    """Load a recursive concept (``rec_cncpt``).

    Recursive concepts are computed from other sub-concepts rather than raw
    data tables.  This function:

    1. Resolves the concept-level interval (``concept_cfg.interval`` overrides).
    2. Loads each sub-concept via ``_load_concept()`` recursively (source
       column names; the public time-column rename is not applied here).
    3. Applies the concept-level callback to the loaded sub-tables.

    R equivalent: ``load_concepts.rec_cncpt()`` in ``concept-load.R``.
    """
    if not concept_cfg.concepts:
        raise ValueError(f"Recursive concept '{concept_name}' has no sub-concepts")

    effective_interval, sub_calls = _sub_concept_calls(concept_cfg, interval, aggregate)

    # Load each sub-concept
    sub_tables: dict[str, IdTable | TsTable] = {}
    for sub_name, sub_agg in sub_calls:
        try:
            sub_result = _load_concept(
                sub_name,
                env,
                interval=effective_interval,
                bin_mode=bin_mode,
                aggregate=sub_agg,
                id_type=id_type,
                patient_ids=patient_ids,
                max_grid_span=max_grid_span,
                _memo=_memo,
            )
            sub_tables[sub_name] = sub_result
        except ConceptUnavailableError as e:
            # Only "not available on this source" is absorbed (R also yields a
            # 0-row table then); real load errors propagate instead of letting
            # the composite silently score from a missing component.
            logger.warning(
                "Sub-concept '%s' of '%s' unavailable: %s — using empty table",
                sub_name,
                concept_name,
                e,
            )
            # Create an empty placeholder table so collect_dots doesn't fail.
            # R does similarly: missing sub-concepts yield 0-row tables.
            sub_tables[sub_name] = _make_empty_sub(sub_name, env, effective_interval, bin_mode)

    # Resolve and call concept-level callback
    if concept_cfg.callback is None:
        raise ValueError(f"Recursive concept '{concept_name}' has no callback defined")

    callback = _resolve_concept_callback(concept_cfg.callback)
    # R passes the CALLER's interval to the callback (not the concept's own
    # interval which was only used for loading sub-concepts).
    # R: do_callback(x, dat, ..., interval = interval)  — caller's interval
    cb_kwargs: dict[str, Any] = {"interval": interval}
    # Only forward max_grid_span to callbacks that accept it (those that call
    # fill_gaps internally, e.g. sofa_score).  An explicit caller value (incl.
    # None to disable the cap) then governs the recursive concept's internal
    # fill_gaps span, matching R's uncapped grid when max_grid_span=None.
    if not isinstance(max_grid_span, _Unset):
        try:
            if "max_grid_span" in inspect.signature(callback).parameters:
                cb_kwargs["max_grid_span"] = max_grid_span
        except (TypeError, ValueError):
            pass
    result = callback(sub_tables, **cb_kwargs)

    # Clean up spurious "index_var" data column that can leak through when
    # sub-concepts have different index_var names and _merge_two carries
    # through the renamed column as a data column.
    from pricu.core.tables import TsTable, WinTable

    if (
        "index_var" in result.columns
        and hasattr(result, "index_var")
        and result.index_var != "index_var"
    ):
        df = result.df.drop("index_var")
        if isinstance(result, WinTable):
            result = WinTable(
                df,
                id_vars=result.id_vars,
                index_var=result.index_var,
                interval=result.interval,
                dur_var=result.dur_var,
                bin_mode=result.bin_mode,
                validate=False,
            )
        elif isinstance(result, TsTable):
            result = TsTable(
                df,
                id_vars=result.id_vars,
                index_var=result.index_var,
                interval=result.interval,
                bin_mode=result.bin_mode,
                validate=False,
                _finalize=False,
            )

    # If concept target is id_tbl but callback returned TsTable, downgrade
    # by keeping only the last row per id (R does this implicitly).
    if concept_cfg.target == "id_tbl" and hasattr(result, "index_var"):
        from pricu.core.tables import IdTable

        df = result.df.sort(result.meta_vars(), maintain_order=True)
        df = df.group_by(result.id_vars, maintain_order=True).last()
        # Drop the index column — id_tbl has no time dimension
        idx = getattr(result, "index_var", None)
        if idx and idx in df.columns:
            df = df.drop(idx)
        result = IdTable(df, id_vars=result.id_vars)

    return result


def _make_empty_sub(
    sub_name: str,
    env: SourceEnv,
    interval: timedelta,
    bin_mode: BinMode,
) -> TsTable | IdTable:
    """Create an empty typed table placeholder for a missing sub-concept.

    The table type matches the sub-concept's target (``id_tbl`` → IdTable,
    otherwise → TsTable) so that merges with non-empty tables produce the
    correct table type.

    The ``id_var`` dtype is inferred from the source's id_cfg table when
    possible (e.g. a ``String`` id built from composite keys).
    """
    id_var = resolve_id_var(env.config)

    # Infer id_var dtype from the source's id_cfg table (default: Int64).
    id_dtype: pl.DataType = pl.Int64()
    for level in env.config.id_cfg.values():
        if level.id == id_var and level.table is not None:
            try:
                tbl_schema = env[level.table].schema
                if id_var in tbl_schema:
                    id_dtype = tbl_schema[id_var]
                    break
            except (KeyError, FileNotFoundError):
                pass

    # Determine target type from sub-concept config
    try:
        sub_cfg = load_concept_cfg(sub_name)
        target = sub_cfg.target
    except KeyError:
        target = "ts_tbl"

    if target == "id_tbl":
        df = pl.DataFrame(
            schema={
                id_var: id_dtype,
                sub_name: pl.Float64,
            }
        )
        return IdTable(df, id_vars=[id_var], validate=False)

    df = pl.DataFrame(
        schema={
            id_var: id_dtype,
            "index_var": pl.Duration("us"),
            sub_name: pl.Float64,
        }
    )
    return TsTable(
        df,
        id_vars=[id_var],
        index_var="index_var",
        interval=interval,
        bin_mode=bin_mode,
        validate=False,
    )


def _load_concept(
    concept_name: str,
    env: SourceEnv,
    *,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    id_type: str | None = None,
    patient_ids: PatientIds | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
    n_workers: int = 1,
    _memo: _ConceptMemo | None = None,
) -> IdTable | TsTable:
    """Load one concept with source column names (internal loader).

    Implementation behind the public :func:`load_concept`, with the same
    arguments plus the per-call memo ``_memo``. The result keeps the source's
    index / duration column names (e.g. ``charttime``, ``labresultoffset``);
    the memo stores these tables. Internal callers (recursive concepts,
    concept-loading callbacks, parallel prefetch, ``load_concepts``) must use
    this function, not the public loader, so that joins on shared column names
    inside the pipeline keep working.
    """
    concept_cfg = load_concept_cfg(concept_name)

    workers = resolve_n_workers(n_workers)
    if workers > 1:
        # Compute the concept's sub-concept tree concurrently into a memo; the
        # serial code below then finds the concept itself there.
        if _memo is None:
            _memo = _ConceptMemo()
        prefetch_concepts(
            [concept_name],
            env,
            memo=_memo,
            n_workers=workers,
            interval=interval,
            bin_mode=bin_mode,
            aggregate=aggregate,
            id_type=id_type,
            patient_ids=patient_ids,
            max_grid_span=max_grid_span,
        )

    # Per-call memo: return a cached copy if this exact concept (same name +
    # interval + bin_mode + id_type + aggregate + cohort + max_grid_span) has
    # already been computed within the current load_concepts call.
    memo_key: tuple | None = None
    if _memo is not None:
        memo_key = _ConceptMemo.make_key(
            concept_name,
            interval=interval,
            bin_mode=bin_mode,
            aggregate=aggregate,
            id_type=id_type,
            patid_token=_patid_token(patient_ids),
            max_grid_span=max_grid_span,
        )
        cached = _memo.get(memo_key)
        if cached is not None:
            return cached

    # Dispatch recursive concepts (rec_cncpt) to dedicated loader
    if concept_cfg.is_recursive:
        result = load_rec_concept(
            concept_name,
            concept_cfg,
            env,
            interval=interval,
            bin_mode=bin_mode,
            aggregate=aggregate,
            id_type=id_type,
            patient_ids=patient_ids,
            max_grid_span=max_grid_span,
            _memo=_memo,
        )
        if _memo is not None and memo_key is not None:
            _memo.put(memo_key, result)
        return result

    source_name = env.config.name
    items = concept_cfg.items_for_source(source_name)

    if not items:
        raise ConceptUnavailableError(
            f"Concept '{concept_name}' has no items for source '{source_name}'. "
            f"Available sources: {concept_cfg.source_names}"
        )

    # Filter to supported item types
    supported = [it for it in items if it.class_ in _ITEM_LOADERS]
    unsupported = [it for it in items if it.class_ not in _ITEM_LOADERS]

    if unsupported:
        unsup_classes = {it.class_.value for it in unsupported}
        logger.info(
            "Concept '%s' has unsupported item types %s for source '%s' — skipping those",
            concept_name,
            unsup_classes,
            source_name,
        )

    if not supported:
        raise ConceptUnavailableError(
            f"Concept '{concept_name}' has no supported item types for source "
            f"'{source_name}'. Item classes: {[it.class_.value for it in items]}. "
            f"Supported: {[c.value for c in _ITEM_LOADERS]}"
        )

    # Resolve adapter and ID var
    adapter = get_adapter(source_name, env.config)
    preferred_id_var = resolve_id_var(env.config, id_type)

    # Determine concept-level target
    target = concept_cfg.target

    # unt_cncpt: values are converted to the concept's unit (R's align_units).
    unit_target = _unit_concept_target(concept_cfg)
    unit_terms = (
        parse_unit_mapping((m.symbol, m.definition) for m in env.config.unit_mapping)
        if unit_target is not None
        else {}
    )

    # Load each item, renaming val_var → concept_name before concat.
    # This matches R's do_callback.itm which renames to role names before
    # rbind, ensuring all items share the same value column name.
    loaded: list[IdTable | TsTable] = []
    concept_unit_var: str | None = None  # first item's unit_var, for report_set_unit
    all_unit_vars: set[str] = set()  # track all unit_var names for cleanup
    for item in supported:
        try:
            result = load_item(
                item,
                env,
                adapter,
                id_var=preferred_id_var,
                interval=interval,
                bin_mode=bin_mode,
                target=target,
            )
        except MissingColumnError as e:
            raise MissingColumnError(
                f"Concept '{concept_name}' on source '{source_name}': {e}"
            ) from e

        # Identify this item's val_var and unit_var
        item_val_var: str | None = None
        item_unit_var: str | None = None
        if item.table is not None:
            table_cfg = env.config.tables[item.table]
            item_val_var = item.val_var or table_cfg.defaults.val_var
            item_unit_var = item.unit_var or table_cfg.defaults.unit_var
        else:
            # fun_itm: no table, use item-level val_var or the conventional "val_var"
            item_val_var = item.val_var or "val_var"
            item_unit_var = item.unit_var

        # Track all unit_var names and first one for report_set_unit
        if item_unit_var:
            all_unit_vars.add(item_unit_var)
        if concept_unit_var is None and item_unit_var:
            concept_unit_var = item_unit_var

        if result is None:
            continue

        if unit_target is not None and item_val_var and item_val_var in result.columns:
            result = _align_item_units(result, item_val_var, item_unit_var, unit_target, unit_terms)

        # Rename val_var → concept_name, drop extra data cols
        # Keep unit_var through trimming so report_set_unit can use it after concat
        if item_val_var and item_val_var in result.columns:
            meta = set(result.meta_vars())
            keep = meta | {item_val_var}
            if item_unit_var and item_unit_var in result.columns:
                keep.add(item_unit_var)
            # Preserve dur_var columns for win_tbl concepts (e.g. ett_gcs)
            if target == "win_tbl":
                keep |= {
                    c
                    for c, dt in result.schema.items()
                    if isinstance(dt, pl.Duration) and c not in meta
                }
            drop = [c for c in result.columns if c not in keep]
            if drop:
                result = _rebuild_table(result, result.df.drop(drop))
            if item_val_var != concept_name:
                result = _rename_value_column(result, item_val_var, concept_name)

        loaded.append(result)

    if not loaded:
        raise ConceptUnavailableError(
            f"No items loaded for concept {concept_name!r} from {env.config.name!r}"
        )

    # Align index_vars across items from different tables before concat.
    # Matches R's rbind_lst do_rename (tbl-base.R:277-340) which renames
    # all items' meta_vars to match the prototype table.
    proto = loaded[0]
    if len(loaded) > 1 and isinstance(loaded[0], TsTable):
        # Pick prototype from first non-empty table (R's rbind_lst filters
        # out 0-row tables before choosing the prototype).
        proto = next(
            (t for t in loaded if isinstance(t, TsTable) and len(t) > 0),
            loaded[0],
        )
        target_index = proto.index_var
        for i in range(len(loaded)):
            tbl = loaded[i]
            if isinstance(tbl, TsTable) and tbl.index_var != target_index:
                loaded[i] = _rebuild_table(
                    proto,
                    tbl.df.rename({tbl.index_var: target_index}),
                )

    # Concatenate multiple items (e.g., two chartevents itemids for same concept)
    if len(loaded) == 1:
        merged = loaded[0]
    else:
        merged_df = pl.concat([r.df for r in loaded], how="diagonal_relaxed")
        merged = _rebuild_table(proto, merged_df)

    # --- Concept-level processing pipeline (matches R's load_concepts.<type>) ---
    if isinstance(merged, (TsTable, IdTable)) and concept_name in merged.columns:
        # 1. force_type: coerce value column to expected dtype
        target_dtype = _concept_class_target_dtype(concept_cfg.primary_class)
        if target_dtype is not None:
            merged = _rebuild_table(merged, _force_type(merged.df, concept_name, target_dtype))

        # 2. filter_bounds: drop out-of-range values
        merged = _rebuild_table(
            merged, _filter_bounds(merged.df, concept_name, concept_cfg.min, concept_cfg.max)
        )

        # 3. report_set_unit: log unit distribution, drop unit_var column
        merged = _rebuild_table(
            merged,
            _report_set_unit(merged.df, concept_unit_var, concept_name, concept_cfg.unit),
        )

        # 3b. Drop any remaining unit columns from other items.
        # R's rm_cols(res, setdiff(data_vars(res), "val_var")) catches all
        # stray columns; we only need to drop unit_var names that weren't
        # already removed by report_set_unit.
        extra_unit_cols = [
            uv for uv in all_unit_vars if uv in merged.columns and uv != concept_name
        ]
        if extra_unit_cols:
            merged = _rebuild_table(merged, merged.df.drop(extra_unit_cols))

        # 4. filter_levels: for fct_cncpt, keep only values in configured levels
        # Matches R's load_concepts.fct_cncpt (concept-load.R:543-547)
        if concept_cfg.primary_class == ConceptClass.FCT and concept_cfg.levels:
            n_before = len(merged)
            filtered = merged.df.filter(pl.col(concept_name).is_in(concept_cfg.levels))
            n_removed = n_before - len(filtered)
            if n_removed > 0:
                pct = 100.0 * n_removed / n_before if n_before > 0 else 0.0
                logger.info(
                    "removed %d (%.1f%%) of rows due to level mismatch in '%s'",
                    n_removed,
                    pct,
                    concept_name,
                )
            merged = _rebuild_table(merged, filtered)

    # Drop rows with null values in the concept value column
    # (matches R's rm_na_val_var). R's load_concepts.character_cncpt
    # deliberately skips rm_na_val_var(), so we skip drop_nulls for CHR.
    if (
        isinstance(merged, (TsTable, IdTable))
        and concept_name in merged.columns
        and concept_cfg.primary_class != ConceptClass.CHR
    ):
        cleaned_df = merged.df.drop_nulls(subset=[concept_name])
        if len(cleaned_df) < len(merged):
            merged = _rebuild_table(merged, cleaned_df)

    # If concept target is win_tbl and we have a dur_var column but only a
    # TsTable, wrap as WinTable. This is the case when a callback
    # (e.g. ts_to_win_tbl, grp_mount_to_rate, hirid_vent) added a "dur_var"
    # column at the item level; in R these callbacks return a win_tbl.
    # Done before aggregating, so duplicates are grouped by the win_tbl
    # meta_vars (id, index, dur_var) as in R, not by (id, index) alone.
    if (
        target == "win_tbl"
        and isinstance(merged, TsTable)
        and not isinstance(merged, WinTable)
        and "dur_var" in merged.columns
    ):
        merged = WinTable(
            merged.df,
            id_vars=merged.id_vars,
            index_var=merged.index_var,
            interval=merged.interval,
            dur_var="dur_var",
            bin_mode=merged.bin_mode,
            validate=False,
        )

    # Aggregate duplicates
    agg = _resolve_aggregate(concept_cfg, aggregate)
    if agg is not False and isinstance(merged, (TsTable, IdTable)):
        merged_df = _aggregate_duplicates(merged.df, merged.meta_vars(), agg)
        merged = _rebuild_table(merged, merged_df)

    # Post-aggregation re-coercion for integer concepts: aggregation
    # (e.g., median) may produce Float64 from Int64 columns.
    # Matches R's load_concepts.integer_cncpt post-aggregate force_type.
    if (
        concept_cfg.primary_class in (ConceptClass.INT, ConceptClass.INTEGER)
        and concept_name in merged.columns
    ):
        merged = _rebuild_table(merged, _force_type(merged.df, concept_name, pl.Int64()))

    # Attach concept unit from config as table metadata
    if concept_cfg.unit is not None and concept_name in merged.columns:
        raw_unit: object = concept_cfg.unit
        # Normalize nested list/list[list] to a single string
        if isinstance(raw_unit, list):
            raw_unit = raw_unit[0] if raw_unit else None
        if isinstance(raw_unit, list):
            raw_unit = raw_unit[0] if raw_unit else None
        if raw_unit:
            existing = merged.units or {}
            merged.units = {**existing, concept_name: str(raw_unit)}

    # Restrict to the requested patient/stay cohort (R's merge_patid).
    if patient_ids is not None:
        merged = _merge_patid(merged, patient_ids, preferred_id_var)

    if _memo is not None and memo_key is not None:
        _memo.put(memo_key, merged)

    return merged


def load_concept(
    concept_name: str,
    env: SourceEnv,
    *,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    id_type: str | None = None,
    patient_ids: PatientIds | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
    n_workers: int = 1,
) -> IdTable | TsTable:
    """Load one concept from an attached source.

    Args:
        concept_name: Concept name, e.g. ``"hr"``.
        env: Attached source with imported data.
        interval: Time step the times are binned to.
        bin_mode: How times are binned (:class:`~pricu.BinMode`).
        aggregate: How rows with the same id and time are combined. ``None``
            or ``True``: the concept's ``aggregate`` setting or, if it has none,
            a function chosen by the type of the value columns (numeric
            ``median``, logical ``any``, text ``first``; text columns are
            dropped when mixed with others), as in ricu. A string names the
            function: ``median``, ``mean``, ``min``, ``max``, ``sum``,
            ``prod``, ``var``, ``sd``, ``first``, ``last``, ``any``, ``all``
            or ``list``. ``False``: no aggregation.
        id_type: Id level of the result (e.g. ``"icustay"``, ``"hadm"``).
            ``None``: the finest level of the source.
        patient_ids: Keep only these ids: a list, a Series, or a table or
            DataFrame with the id column (as ricu's ``merge_patid``).
            ``None``: all.
        max_grid_span: Cap on the grid span when composite concepts (e.g.
            ``sofa``) fill gaps (:meth:`~pricu.TsTable.fill_gaps`). Omitted:
            that method's default. ``None``: no cap.
        n_workers: See :func:`load_concepts`.

    Returns:
        A :class:`~pricu.TsTable` (a :class:`~pricu.WinTable` for window
        concepts) or, for static concepts, an :class:`~pricu.IdTable`. The
        time column is ``time`` and the duration column ``duration``; id
        columns keep the source's name (e.g. ``stay_id``).

    Raises:
        KeyError: If the concept does not exist.
        ValueError: If the concept has no items for this source, or only
            unsupported item types.

    Example::

        from pricu import attach_src, load_concept
        env = attach_src("mimic_demo", data_dir="/path/to/data")
        hr = load_concept("hr", env)
    """
    return standardize_time_names(
        _load_concept(
            concept_name,
            env,
            interval=interval,
            bin_mode=bin_mode,
            aggregate=aggregate,
            id_type=id_type,
            patient_ids=patient_ids,
            max_grid_span=max_grid_span,
            n_workers=n_workers,
        )
    )


def _load_concepts_raw(
    concept_names: list[str],
    env: SourceEnv,
    *,
    patient_ids: PatientIds | None = None,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    id_type: str | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
    cache: bool = True,
    n_workers: int = 1,
) -> dict[str, IdTable | TsTable]:
    """Load the concepts that can be loaded (the load step of :func:`load_concepts`).

    The tables keep the source's time column names. Concepts that fail to load
    are logged and left out.
    """
    if not concept_names:
        raise ValueError("load_concepts requires at least one concept name")

    # Per-call sub-concept memo: shared components of recursive concepts
    # (e.g. the ``gcs`` needed by both ``sofa`` and ``qsofa``) are
    # computed once and reused within this call. Discarded on return, so there
    # is no cross-call memory growth. Disable with ``cache=False``.
    workers = resolve_n_workers(n_workers)
    memo = _ConceptMemo() if cache or workers > 1 else None
    if workers > 1:
        # Compute all concepts and their sub-concepts concurrently into the
        # memo; the serial loop below then only collects them (and raises /
        # logs exactly the errors a serial load would).
        assert memo is not None
        prefetch_concepts(
            list(dict.fromkeys(concept_names)),
            env,
            memo=memo,
            n_workers=workers,
            interval=interval,
            bin_mode=bin_mode,
            aggregate=aggregate,
            id_type=id_type,
            patient_ids=patient_ids,
            max_grid_span=max_grid_span,
        )

    loaded: dict[str, IdTable | TsTable] = {}
    for name in concept_names:
        try:
            loaded[name] = _load_concept(
                name,
                env,
                interval=interval,
                bin_mode=bin_mode,
                aggregate=aggregate,
                id_type=id_type,
                patient_ids=patient_ids,
                max_grid_span=max_grid_span,
                _memo=memo,
            )
        except ConceptUnavailableError as e:
            logger.warning("Concept '%s' is unavailable: %s", name, e)

    if memo is not None:
        logger.debug(
            "load_concepts memo: %d hits, %d misses (%d distinct concepts)",
            memo.hits,
            memo.misses,
            len(memo),
        )

    return loaded


def _check_mergeable(concept_names: list[str], aggregate: bool | str | None) -> None:
    """Raise if *concept_names* cannot be merged with this *aggregate*."""
    # R forbids disabling aggregation while merging multiple concepts — a
    # wide merge needs unique rows per id/index (load_concepts.concept).
    if aggregate is False and len(concept_names) > 1:
        raise ValueError(
            "Data aggregation cannot be disabled (aggregate=False) when "
            "merging more than one concept; pass merge=False instead."
        )


def _merge_loaded(
    loaded: dict[str, IdTable | TsTable],
    concept_names: list[str],
    aggregate: bool | str | None,
) -> IdTable | TsTable:
    """Merge loaded concepts into one wide table (the merge step of :func:`load_concepts`).

    The time columns keep the names they have in *loaded*.
    """
    if not loaded:
        raise ValueError(f"None of the requested concepts could be loaded: {concept_names}")

    raw = list(loaded.values())

    # Single concept: return it directly, as-is (R returns res[[1L]] — note
    # a lone win_tbl concept is deliberately NOT expanded).
    if len(raw) == 1:
        return raw[0]

    # Expand win_tbl concepts to explicit grids — a win_tbl cannot be merged
    # with a ts_tbl directly. Like R (load_concepts.concept:
    # Map(expand, res[wn], aggregate = aggregate[wn])), overlapping windows
    # are aggregated so each (id, step) is one row.
    tables = [expand_aggregated(t, aggregate) if isinstance(t, WinTable) else t for t in raw]

    # Order ts-tables before id-tables so the merge result keeps a time index
    # (R: ind <- c(which(ts), which(id))).
    ts_tables = [t for t in tables if isinstance(t, TsTable)]
    id_tables = [t for t in tables if not isinstance(t, TsTable)]
    merged = _merge_tables(ts_tables + id_tables)

    # Column order = meta_vars + concept names (R: setcolorder); sort rows by
    # meta_vars for a deterministic result.
    meta = merged.meta_vars()
    concept_cols = [c for c in concept_names if c in merged.columns and c not in meta]
    extras = [c for c in merged.columns if c not in meta and c not in concept_cols]
    merged = _rebuild(
        merged,
        merged.df.select(meta + concept_cols + extras).sort(meta),
    )

    return merged


@overload
def load_concepts(
    concept_names: list[str],
    env: SourceEnv,
    *,
    merge: Literal[True] = ...,
    patient_ids: PatientIds | None = None,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    id_type: str | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
    cache: bool = True,
    n_workers: int = 1,
) -> IdTable | TsTable: ...


@overload
def load_concepts(
    concept_names: list[str],
    env: SourceEnv,
    *,
    merge: Literal[False],
    patient_ids: PatientIds | None = None,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    id_type: str | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
    cache: bool = True,
    n_workers: int = 1,
) -> dict[str, IdTable | TsTable]: ...


@overload
def load_concepts(
    concept_names: list[str],
    env: SourceEnv,
    *,
    merge: bool = ...,
    patient_ids: PatientIds | None = None,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    id_type: str | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
    cache: bool = True,
    n_workers: int = 1,
) -> IdTable | TsTable | dict[str, IdTable | TsTable]: ...


def load_concepts(
    concept_names: list[str],
    env: SourceEnv,
    *,
    merge: bool = True,
    patient_ids: PatientIds | None = None,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    id_type: str | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
    cache: bool = True,
    n_workers: int = 1,
) -> IdTable | TsTable | dict[str, IdTable | TsTable]:
    """Load several concepts, by default merged into one wide table.

    Merging (as ricu's ``merge_data = TRUE``) full-outer-joins the concepts on
    their metadata columns; window concepts are first expanded to time steps
    (:func:`~pricu.data.concepts.expand_aggregated`) and static concepts are
    repeated at every time step. A single concept is returned as loaded.
    Concepts that are not available for the source are logged and left out;
    any other load error, including an unknown concept name, is raised.

    Args:
        concept_names: Concept names.
        env: Attached source with imported data.
        merge: ``True``: one wide table. ``False``: a dict of tables.
        patient_ids: See :func:`load_concept`.
        interval: See :func:`load_concept`.
        bin_mode: See :func:`load_concept`.
        aggregate: See :func:`load_concept`.
        id_type: See :func:`load_concept`.
        max_grid_span: See :func:`load_concept`.
        cache: Compute sub-concepts shared by several concepts (e.g. the
            ``gcs`` of ``sofa`` and ``qsofa``) once per call. Results are the
            same either way. Always on when ``n_workers > 1``.
        n_workers: Number of concepts, including sub-concepts of composite
            concepts such as ``sofa``, loaded in parallel (threads); ``1``:
            serial. Results are identical; peak memory grows with it. The
            threads share the Polars thread pool, which pricu caps at
            ``min(8, available CPUs)`` when ``pricu`` is imported before
            ``polars`` and ``POLARS_MAX_THREADS`` is unset.

    Returns:
        One wide table ``[<metadata columns>, <concepts>]``, sorted by the
        metadata columns, or, with ``merge=False``, a dict from concept name to
        table. Column names as in :func:`load_concept`.

    Raises:
        ValueError: If *concept_names* is empty or *n_workers* < 1; if
            ``aggregate=False`` with ``merge`` and several concepts; or if no
            concept is available for the source while merging.
        KeyError: If a concept name is unknown.

    Example::

        from pricu import attach_src, load_concepts
        env = attach_src("mimic_demo", data_dir="/path/to/data")
        wide = load_concepts(["hr", "map", "glu"], env)          # one TsTable
        parts = load_concepts(["hr", "map"], env, merge=False)   # dict
    """
    if merge:
        _check_mergeable(concept_names, aggregate)
    loaded = _load_concepts_raw(
        concept_names,
        env,
        patient_ids=patient_ids,
        interval=interval,
        bin_mode=bin_mode,
        aggregate=aggregate,
        id_type=id_type,
        max_grid_span=max_grid_span,
        cache=cache,
        n_workers=n_workers,
    )

    if not merge:
        return {n: standardize_time_names(t) for n, t in loaded.items()}

    return standardize_time_names(_merge_loaded(loaded, concept_names, aggregate))
