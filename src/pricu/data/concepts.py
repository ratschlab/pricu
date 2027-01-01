"""Load concepts from imported Parquet tables into typed tables.

Each item scans its table and selects rows. ``sel_itm`` keeps rows whose
``sub_var`` is in ``ids``, ``rgx_itm`` rows whose ``sub_var`` matches a regex,
and ``col_itm`` all rows. The source adapter converts times before binning,
following R's ``load_concepts()`` → ``do_itm_load()`` → ``load_difftime()``.

Internal tables keep source time column names until the public loaders apply
:func:`~pricu.core.tables.standardize_time_names` to their results.
"""

from __future__ import annotations

import inspect
import logging
import re as _re
import threading
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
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
# would recompute those shared sub-concepts several times. The memo lives for one
# ``load_concepts`` call only, so it cannot grow across calls. Every value that can
# change a concept's result is part of the key, so entries never go stale.


def _patid_token(patient_ids: PatientIds | None) -> Any:
    """Return a hashable, value-stable token for the cohort in the memo key.

    The cohort restricts every sub-concept of the call, so it belongs in the key.
    The token hashes the unique id values. Equivalent cohorts thus share an entry
    and different cohorts do not collide.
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
    """Thread-safe cache of concept tables for one ``load_concepts`` call.

    Keys include the name, interval, bin mode, ID type, resolved aggregate,
    cohort and grid span cap. Hits return shallow copies to protect cached
    tables from changes to metadata or frames.

    The parallel loader records failures with :meth:`put_error` so subsequent
    lookups re-raise the same error.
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
        # Return a new wrapper around a copy-on-write clone of the frame so callers
        # cannot mutate the cached entry. The entry is already a finalized
        # _load_concept result with source names, so _finalize=False keeps it as is.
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


_VALUE_COL = "val_var"
"""Name of the value column of an item that has none of its own, as in ricu."""


def _value_column(val_var: str | None, src_cfg: SourceConfig) -> str | None:
    """The column that holds an item's value: *val_var*, or ``_VALUE_COL`` if that is an ID.

    An ID column identifies the rows, and a change of the ID level replaces it. An item
    whose value is an ID, such as ``admission_id``, needs a column of its own for the value.
    """
    ids = {level.id for level in src_cfg.id_cfg.values()}
    return _VALUE_COL if val_var in ids else val_var


def _separate_value(
    df: pl.DataFrame, cols: ResolvedColumns, src_cfg: SourceConfig
) -> tuple[pl.DataFrame, ResolvedColumns]:
    """Copy a value that is an ID to a column of its own (see :func:`_value_column`)."""
    value = _value_column(cols.val_var, src_cfg)
    if value is None or cols.val_var is None or value == cols.val_var:
        return df, cols
    return df.with_columns(pl.col(cols.val_var).alias(value)), replace(cols, val_var=value)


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
    """Use *preferred_id_var* if present, otherwise the table's finest ID level.

    Matches R's ``resolve_id_hint``.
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
    """Build ``[source_id, target_id, __shift__, __end__]`` for ID upgrade.

    As in R's ``id_map()`` (``data-utils.R``), join the target windows to the
    source ID origins. ``__shift__`` and ``__end__`` give the target start
    and end on the source timeline. The rolling join uses ``__end__``.

    Floor offsets in minutes from the target start, then subtract the floored
    source origin offset. This preserves R's rounding because negation and
    floor do not commute for fractional minutes.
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
    # always uses id_windows(). Use `_id_map_helper` because its adjusted Duration
    # bounds are already on the source ID timeline. They supply `__shift__` and
    # `__end__` directly. The raw-time arithmetic below would ignore the pmax/pmin
    # adjustments and mix Duration bounds with integer-minute origins.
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

    # Floor offsets from the target start before subtracting the source
    # origin offset, matching the rounding in R's id_map().

    # For relative-time sources (e.g. eICU) the operations/id
    # table stores integer minutes. Convert to Duration("us") for shared arithmetic.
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
    """Move data to a finer or coarser ID level.

    The target ID takes the place of the source ID, and of a column of the
    target ID in *df*.

    For a downgrade, match R's ``change_id_helper`` with ``dir = "down"``.
    Use :func:`~pricu.data.id_windows.id_map` to add each matched window's
    start on the coarser timeline to the time columns. Drop unmapped rows
    and sort by the source ID as in ``merge(x, map, by = idx)``.

    For an upgrade, follow R's ``upgrade_id.ts_tbl()`` (``data-utils.R``).
    Join each measurement to the first target window end at or after its
    time, then subtract the shift between origins. Use an inner join if
    *index_var* is absent or the target has no configured ``end`` column.

    Ties follow ``map[x, on = .(id, index), roll = -Inf, rollends = TRUE]``
    with ``id_map()`` keyed by source ID and then target ID. The result
    therefore does not depend on row order, thread count or run.

    - several windows of one source id with the *same* end (e.g. several
      operations sharing an ICU stay): a measurement rolled forward onto
      that end goes to the smallest target ID. An exact match goes to all
      tied windows in target ID order (``mult = "all"``).
    - A measurement after the last end goes to the last window in key order.
    - The rolling join preserves input row order. The inner join orders by
      source ID, input row order, then target ID, as in R's ``merge()``.
    """
    source_level = _id_level_for_var(src_cfg, source_id_var)
    target_level = _id_level_for_var(src_cfg, target_id_var)
    if source_level is None or target_level is None:
        return df
    if source_level.position == target_level.position:
        return df
    df = df.drop(target_id_var, strict=False)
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
        # Exclude null ends from the forward join. Sort ties by target ID so
        # the forward roll picks the first window in R's id_map() key order.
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

        # Exact end matches return every tied window, as in R's mult = "all".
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

        # Match R's rollends = TRUE by assigning measurements beyond the
        # final end to the last window per source ID. Keep null ends in this
        # lookup and sort them first so an ID with only null ends still
        # maps to its last window in target ID order.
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

        # Drop unmapped rows and restore input order, keeping ties in target ID order.
        result = result.drop_nulls(subset=[target_id_var]).sort(row, maintain_order=True).drop(row)
    else:
        # Match R's merge key order so `first` picks the same row for static
        # concepts such as `adm`.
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
    """Cast *col* to *target_dtype* as in R's ``force_type()`` (``callback-itm.R``).

    Invalid values become null (``strict=False``). The count of new nulls is
    logged. Absent columns and columns already of the target type are left
    unchanged.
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

    # Skip the integer cast to preserve the datetime type, as R does with
    # storage.mode(POSIXct) <- "integer".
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
    """Apply inclusive bounds to *col* as in R's ``filter_bounds()``.

    Keep nulls for the separate ``drop_nulls`` step and log the count and
    percentage of rows removed by the bounds.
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
            extra={"n_values": n_total - df[col].null_count()},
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
    """Unit frequencies and validation flags for a concept load.

    :func:`_analyze_unit_distribution` returns this value so the checks can
    be tested independently of :func:`_report_set_unit` and its warnings.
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
    """Summarize *unit_var* and check *expected_unit* without logging or mutation.

    Compare case-insensitively as in R's ``tolower(nm) %in% tolower(unit)``.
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
    """Check units and drop *unit_var* as in R's ``report_set_unit()``.

    Warn via :func:`logging.warning` about units outside the configured
    ``unit``, or about mixed units when no unit is configured. Units are not
    converted here. Resolve mismatches in the concept configuration, e.g. in
    the ``unit`` field or with a ``convert_unit`` item callback.
    """
    if unit_var is None or unit_var not in df.columns:
        return df

    if not df.is_empty():
        # Rows without a value are dropped later, as R does before this check.
        valued = df.drop_nulls(val_var) if val_var in df.columns else df
        report = _analyze_unit_distribution(valued, unit_var, expected_unit)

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


# Unit column that the loader of an item class adds, used if no other is configured.
_JOINED_UNIT_VARS = {
    ItemClass.HRD: "unit",
    ItemClass.SIC: "referenceunit",
}

# Column that holds the unit of every item while the items are combined.
_UNIT_COL = "__unit__"

# Concept classes without a unit.
_UNITLESS_CLASSES = (ConceptClass.LGL, ConceptClass.FCT, ConceptClass.CHR)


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
    """Convert an item's values to the ``unt_cncpt`` unit as in R's ``align_units``.

    Convert by unit before concatenating items because their unit columns may
    have different names. Use the configured *unit_var* or the ``unit_var``
    role column supplied by callbacks such as ``eicu_dex_med`` and
    ``eicu_dex_inf``. The bounds step removes values that cannot be converted.

    This also converts callback rates to the concept unit. For example,
    ``grp_mount_to_rate`` at a one-minute interval produces ``ml/min`` and
    ``aumc_rate`` can produce ``ml/uur`` or ``ml/min``. The ``dex`` concept
    uses ``ml/hr``.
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
    """Store a single distinct non-null *unit_var* value in ``units`` for *val_var*.

    Metadata carries the unit through concept loading after
    :func:`_report_set_unit` drops the unit column. Mixed units are flagged
    at concept load and left unattached.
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


def _rename_unit_column(
    result: IdTable | TsTable, unit_var: str | None, val_var: str | None
) -> IdTable | TsTable:
    """Rename an item's unit column to ``_UNIT_COL``, so that the units of all items are checked.

    Items can take the unit from columns of different names. A callback that sets the unit
    itself writes it to ``unit_var``, as in R, and that is the unit of the returned values.
    """
    cols = [c for c in ("unit_var", unit_var) if c is not None and c != val_var]
    cols = [c for c in dict.fromkeys(cols) if c in result.columns]
    if not cols:
        return result
    return _rebuild_table(result, result.df.drop(cols[1:]).rename({cols[0]: _UNIT_COL}))


def _change_index_interval(tbl: TsTable, interval: timedelta) -> TsTable:
    """Snap *tbl*'s index to *interval* while preserving window tables.

    Rebuild the ``WinTable`` with its duration column after
    ``TsTable.change_interval`` to match R's ``change_interval``.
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

# Item loaders by item class.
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
    # Include derived ID columns when resolving the finest available ID level.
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

    lf = env[item.table].lazy()

    # Filter by exact match for sel_itm and by regex for rgx_itm.
    if item.class_ in (ItemClass.SEL, ItemClass.SIC, ItemClass.HRD) and item.ids and cols.sub_var:
        ids = item.ids
        # Cast IDs to match the column dtype (e.g. a config with string
        # IDs for an integer item column).
        col_dtype = lf.collect_schema()[cols.sub_var]
        if col_dtype.is_integer() and any(isinstance(v, str) for v in ids):
            ids = [int(v) if isinstance(v, str) else v for v in ids]
        elif col_dtype == pl.Utf8 and any(isinstance(v, (int, float)) for v in ids):
            ids = [str(v) if isinstance(v, (int, float)) else v for v in ids]
        lf = lf.filter(pl.col(cols.sub_var).is_in(ids))
    elif item.class_ in (ItemClass.RGX,) and item.regex and cols.sub_var:
        # R uses grepl(regex, x, ignore.case=TRUE, perl=TRUE)
        pattern = f"(?i){item.regex}"
        # Emulate negative lookaheads with a match and an exclusion because
        # Polars' regex engine lacks lookahead support.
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

    # Derive IDs after filtering to limit the work to matching rows.
    if any(c in select_cols for c in derived_ids):
        lf = adapter.add_derived_ids(lf, item.table, env)

    lf = lf.select(select_cols)

    df, cols = _separate_value(lf.collect(), cols, env.config)

    # Intersect time_vars with actually selected columns
    effective_time_vars = [tv for tv in cols.time_vars if tv in df.columns]

    # RAW mode keeps source times.
    if bin_mode != BinMode.RAW and effective_time_vars:
        df = adapter.normalize_time(df, effective_time_vars, cols.id_var, env)

    # For dur_is_end, subtract the index from the normalized end offset
    # to get a duration, as in R's load_win. Grid snapping and ID changes
    # apply to time offsets and leave this duration out.
    win_dur_var = cols.dur_var
    if win_dur_var and win_dur_var in df.columns and cols.index_var in df.columns:
        df = df.with_columns((pl.col(win_dur_var) - pl.col(cols.index_var)).alias(win_dur_var))
        # Floor durations to whole minutes as in R's as_win_tbl(interval=mins(1L)).
        one_min_us = 60_000_000
        if isinstance(df.schema[win_dur_var], pl.Duration):
            df = df.with_columns(_snap_duration_expr(win_dur_var, one_min_us, BinMode.LEFT))

    # Exclude dur_var from time operations as in R's load_win.
    non_dur_time_vars = (
        [tv for tv in cols.time_vars if tv != win_dur_var] if win_dur_var else cols.time_vars
    )

    # Change ID when the table uses a different level from the requested one.
    actual_id = cols.id_var
    if actual_id != id_var and bin_mode != BinMode.RAW:
        time_cols = [tv for tv in non_dur_time_vars if tv in df.columns]
        # R's upgrade_id.id_tbl uses a plain merge, not a rolling join. Pass the
        # index only for ts_tbl/win_tbl targets, so id_tbl takes the inner join.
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

    # Order windows by their exact start (to the minute, as in R) before it is binned, since a
    # WinTable keeps the order of equal starts. Ties, as in R: the shorter window first, then the
    # row order of the source.
    if win_dur_var and win_dur_var in df.columns:
        win_keys = [cols.id_var, cols.index_var, win_dur_var]
        df = df.sort([c for c in win_keys if c in df.columns], maintain_order=True)

    # An item's own interval, if set, applies through its callback, as in R's
    # do_itm_load.itm. The caller's interval is restored after the callback.
    caller_interval = interval
    if item.interval is not None:
        try:
            h, m, s = (int(x) for x in item.interval.split(":"))
            interval = timedelta(hours=h, minutes=m, seconds=s)
        except (ValueError, AttributeError):
            pass  # keep concept-level interval on parse failure

    from pricu.data.callbacks import parse_callback
    from pricu.data.callbacks.general import EXACT_TIME, takes_exact_time

    cb_fn = parse_callback(item.callback) if item.callback is not None else None

    # In LEFT and RIGHT modes, snap every time column as in R's load_ts.
    if bin_mode in (BinMode.LEFT, BinMode.RIGHT):
        interval_us = int(interval.total_seconds() * 1_000_000)
        time_cols_to_snap = [
            tv
            for tv in non_dur_time_vars
            if tv in df.columns and isinstance(df.schema[tv], pl.Duration)
        ]
        if time_cols_to_snap:
            # Sort stably before binning so callbacks such as create_intervals
            # receive tied rows in ascending order of their original offsets.
            # For id_tbl targets, sort by ID alone to preserve R's `first`
            # aggregation order for concepts such as adm.
            if target == "id_tbl":
                sort_keys = [cols.id_var] if cols.id_var in df.columns else []
            else:
                sort_keys = [c for c in [cols.id_var, cols.index_var] if c in df.columns]
            if sort_keys:
                df = df.sort(sort_keys, maintain_order=True)
            if takes_exact_time(cb_fn) and cols.index_var in time_cols_to_snap:
                df = df.with_columns(pl.col(cols.index_var).alias(EXACT_TIME))
            df = df.with_columns(
                [_snap_duration_expr(tv, interval_us, bin_mode) for tv in time_cols_to_snap]
            )

    # Use item-level target override if present
    effective_target = item.target or target

    # 6b. Pre-callback hook (lets an item loader prepare the data, e.g. join a
    #     reference table and set unit_var, before the callback runs).
    if pre_callback_hook is not None and df is not None:
        df, cols = pre_callback_hook(df, cols, item, env)

    # Keep sub_var through R's do_callback.itm step so callbacks such as
    # eicu_rate_kg() can extract units from it.
    if cb_fn is not None:
        # Pass a typed table so callbacks can read the index, interval
        # and ID metadata as they can from R's ts_tbl.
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

    if (
        df is not None
        and cols.sub_var
        and cols.sub_var in df.columns
        and cols.sub_var not in (cols.id_var, cols.val_var)
    ):
        df = df.drop(cols.sub_var)

    # Drop columns selected solely as callback inputs.
    if df is not None:
        output_cols = {cols.id_var, cols.index_var, cols.val_var, cols.unit_var, cols.dur_var}
        output_cols.discard(None)
        # Extra columns selected for the callback (may or may not be in df now)
        extra_selected = set(_item_var_kwargs(item).values())
        # Columns created by the callback (not in original select_cols)
        original_cols = set(select_cols)
        new_from_callback = {c for c in df.columns if c not in original_cols}
        # Keep output columns and columns the callback added. Time columns outside
        # the output are dropped like the callback inputs.
        keep = output_cols | new_from_callback
        drop_cols = [
            c for c in df.columns if c not in keep and (c in extra_selected or c in cols.time_vars)
        ]
        if drop_cols:
            df = df.drop(drop_cols)

    result = _make_table(df, cols, effective_target, interval, bin_mode=bin_mode)

    # After the callback, rename explicit item overrides such as index_var
    # and aux_time to their role names, as in R's do_callback.itm. Columns
    # inherited from the table keep their physical names.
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

    # If aux_time names the index column, use "aux_time" as the output index
    # name, as in R.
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

    # Use the "dur_var" role name in the output as in R's do_callback.itm.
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

    # As in R's load_concepts.itm, restore the caller's interval on the
    # index alone so durations and other time columns keep the item's
    # resolution. Leave rows sharing a bin for concept-level aggregation.
    # Equal intervals and static tables require no resampling.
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
    """Join ``d_references`` and resolve ``unit_var`` before SIC callbacks.

    Follow R's ``do_itm_load.sic_itm`` and ``do_callback.sic_itm`` so
    ``convert_unit`` and ``sic_rate_kg`` can use ``referenceunit`` by default.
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
            .filter(pl.col("referenceunit") != "None")  # SICdb's text for "no unit"
            .unique()
        )
        df = df.join(
            unit_info,
            left_on=sub_var,
            right_on="referenceglobalid",
            how="left",
            maintain_order="left",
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
    """Load a ``sic_itm`` item: ``sel_itm`` loading plus the ``d_references`` unit merge.

    The merge runs before the callback (see the pre-callback hook), in R's order.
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
    """Join ``variables`` so HiRID callbacks such as ``convert_unit`` can use ``unit``.

    Mirrors R's ``get_hirid_ids()`` in ``init_itm.hrd_itm``.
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
            .drop_nulls()  # R's rm_na(units)
            .unique()
        )
        df = df.join(
            unit_info,
            left_on=sub_var,
            right_on="id",
            how="left",
            maintain_order="left",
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
    """Load an ``hrd_itm`` with ``sel_itm`` filtering.

    Join ``variables`` for the ``unit`` column in the pre-callback hook,
    matching R's execution order.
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
    """Load a ``fun_itm`` through its callback, typically via ``fwd_concept()``.

    The callback receives ``df=None`` and the usual keyword arguments,
    including the caller's ID variable, interval and bin mode. It must return
    a DataFrame or a typed table.

    :class:`ConceptUnavailableError` makes the item unavailable (``None``).
    Other errors propagate. A missing callback or a return value other than
    a table raises a configuration error.

    Matches R's ``load_ts.fun_itm`` and ``do_callback.fun_itm``.
    """
    where = f"source {env.config.name!r}"
    if item.callback is None:
        raise ValueError(f"fun_itm item of {where} has no callback")

    from pricu.data.callbacks import parse_callback

    # Let callback parsing errors propagate as configuration errors.
    cb_fn = parse_callback(item.callback)
    assert cb_fn is not None  # parse_callback only returns None for a None string

    item_vars = _item_var_kwargs(item)
    try:
        result = cb_fn(
            None,  # df = None for fun_itm
            **item_vars,
            val_var=item.val_var or _VALUE_COL,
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

    # Infer the index from the first Duration column other than the ID.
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
    """Raise if an item references an undeclared column.

    This prevents a ``col_itm`` with a missing ``val_var`` from returning
    the table's rows without a concept value.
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
    """Return the columns to select, including extra inputs for item callbacks.

    Raise :class:`MissingColumnError` for a referenced column that is in
    neither *table_columns* nor *synthesized* (columns the loader creates).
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
        # Use TsTable until a duration is available, for example from a concept callback.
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
# "any", "all" and "median_low" are special-cased in _build_agg_expr.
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

_ALL_AGG_FUNCTIONS = set(_AGG_METHOD_MAP) | {"any", "all", "median_low"}

# The functions that also work on text.
_TEXT_AGG_FUNCTIONS = {"min", "max", "first", "last", "list"}


def _build_agg_expr(col: str, func_name: str) -> pl.Expr:
    """Build a Polars aggregation expression for a single column.

    For ``any``/``all`` uses sum-then-boolean logic matching R's gforce:
    ``any`` → ``sum > 0``, ``all`` → ``sum == count``. ``median_low`` takes the lower of
    the two middle values if their number is even, so the result is always one of the values,
    also of a column that is logical or text.
    """
    if func_name == "any":
        return (pl.col(col).sum() > 0).alias(col)
    if func_name == "all":
        return (pl.col(col).sum() == pl.col(col).count()).alias(col)
    if func_name == "median_low":
        # Without a value the index is -1, and the last of the nulls is null
        middle = (pl.col(col).count().cast(pl.Int64) - 1) // 2
        return pl.col(col).sort(nulls_last=True).get(middle)
    method = _AGG_METHOD_MAP.get(func_name)
    if method is None:
        raise ValueError(
            f"Unknown aggregation function '{func_name}'. Supported: {sorted(_ALL_AGG_FUNCTIONS)}"
        )
    result: pl.Expr = getattr(pl.col(col), method)()
    return result


def _detect_agg_function(df: pl.DataFrame, data_cols: list[str]) -> str:
    """Choose an aggregation from the shared column category as in R's ``aggregate.id_tbl()``.

    - Numeric or Duration columns use ``"median"``.
    - Boolean columns use ``"any"``.
    - String or Categorical columns use ``"first"``.

    For mixed categories, retry without String or Categorical columns.

    Raises:
        ValueError: If the remaining column categories are mixed.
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

        # Omit text columns when inference chooses a function for the other
        # columns so aggregation only receives compatible types.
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
    # For duration columns at the same (id, time), max picks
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


def _is_text_input(concept_cfg: ConceptConfig, sub_index: int) -> bool:
    """Whether the sub-concept at *sub_index* is a factor or character concept."""
    subs = concept_cfg.concepts or []
    try:
        sub_cfg = load_concept_cfg(subs[sub_index])
    except (IndexError, KeyError):  # an unknown name raises when it is loaded
        return False
    return sub_cfg.primary_class in (ConceptClass.FCT, ConceptClass.CHR)


def _resolve_rec_aggregate(
    concept_cfg: ConceptConfig,
    user_aggregate: bool | str | None,
    sub_index: int,
) -> bool | str | None:
    """Resolve a sub-concept's aggregation as in R's ``load_concepts.rec_cncpt``.

    A function given by the user overrides the corresponding config entry, unless it
    needs numbers and the sub-concept holds text. ``False`` keeps the config entry: the
    inputs are merged by id and time step, so each needs one row there (R repeats them).

    Args:
        concept_cfg: The ``rec_cncpt`` configuration.
        user_aggregate: User-supplied aggregate override or ``None``.
        sub_index: Index of the sub-concept in the concepts list.

    Returns:
        Aggregate to pass to ``_load_concept()`` for this sub-concept.
    """
    if isinstance(user_aggregate, str) and (
        user_aggregate in _TEXT_AGG_FUNCTIONS or not _is_text_input(concept_cfg, sub_index)
    ):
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
) -> list[tuple[str, timedelta, bool | str | None]]:
    """Return ``(sub_name, interval, aggregate)`` for each sub-concept in config order.

    The configured ``interval`` takes precedence over the caller's, as in R. It can also be set
    for single sub-concepts by name. With ``max_interval``, the caller's holds for the others
    unless it is longer.
    :func:`load_rec_concept` and the parallel planner share this resolution
    so they load sub-concepts with the same settings.
    """

    def parse(text: str) -> timedelta:
        h, m, s = (int(part) for part in text.split(":"))
        return timedelta(hours=h, minutes=m, seconds=s)

    by_name: dict[str, timedelta] = {}
    if isinstance(concept_cfg.interval, str):
        interval = parse(concept_cfg.interval)
    else:
        if concept_cfg.interval is not None:
            by_name = {name: parse(text) for name, text in concept_cfg.interval.items()}
        if concept_cfg.max_interval is not None:
            interval = min(interval, parse(concept_cfg.max_interval))
    return [
        (name, by_name.get(name, interval), _resolve_rec_aggregate(concept_cfg, aggregate, i))
        for i, name in enumerate(concept_cfg.concepts or [])
    ]


def _resolve_concept_callback(
    callback_str: str,
) -> Callable[..., IdTable | TsTable]:
    """Resolve a concept-level callback string to a callable.

    Simple names (e.g., ``"bmi"``) are looked up in ``CONCEPT_CALLBACKS``.
    Parameterized calls (e.g., ``"miiv_year_correction_callback('_age', 'age')"``)
    are ``eval()``'d using the concept callbacks as namespace.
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
    """Load a recursive concept as in R's ``load_concepts.rec_cncpt()``.

    Load sub-concepts at the configured interval or the caller's interval
    when unset. Pass their tables with source column names to the
    concept-level callback.
    """
    if not concept_cfg.concepts:
        raise ValueError(f"Recursive concept '{concept_name}' has no sub-concepts")

    # RAW keeps the ids of each source table, which can differ between the inputs. A static
    # concept has no times to keep, so its inputs are loaded on a common id.
    sub_bin_mode = bin_mode
    if bin_mode == BinMode.RAW and concept_cfg.target == "id_tbl":
        sub_bin_mode = BinMode.LEFT

    # Load each sub-concept
    sub_tables: dict[str, IdTable | TsTable] = {}
    for sub_name, sub_interval, sub_agg in _sub_concept_calls(concept_cfg, interval, aggregate):
        try:
            sub_result = _load_concept(
                sub_name,
                env,
                interval=sub_interval,
                bin_mode=sub_bin_mode,
                aggregate=sub_agg,
                id_type=id_type,
                patient_ids=patient_ids,
                max_grid_span=max_grid_span,
                _memo=_memo,
            )
            sub_tables[sub_name] = sub_result
        except ConceptUnavailableError as e:
            # Allow unavailable sub-concepts as in R. Propagate other load
            # errors to prevent scoring from an incomplete set of components.
            logger.warning(
                "Sub-concept '%s' of '%s' unavailable: %s — using empty table",
                sub_name,
                concept_name,
                e,
            )
            # Supply an empty table for collect_dots, as R does for unavailable inputs.
            sub_tables[sub_name] = _make_empty_sub(
                sub_name, env, sub_interval, sub_bin_mode, id_type
            )

    # Resolve and call concept-level callback
    if concept_cfg.callback is None:
        raise ValueError(f"Recursive concept '{concept_name}' has no callback defined")

    callback = _resolve_concept_callback(concept_cfg.callback)
    # R's do_callback uses the caller's interval. The concept interval
    # governs sub-concept loading.
    cb_kwargs: dict[str, Any] = {"interval": interval}
    # Forward an explicit max_grid_span only to callbacks that accept it, so it
    # governs their internal fill_gaps calls. None gives R's uncapped grid.
    if not isinstance(max_grid_span, _Unset):
        try:
            if "max_grid_span" in inspect.signature(callback).parameters:
                cb_kwargs["max_grid_span"] = max_grid_span
        except (TypeError, ValueError):
            pass
    result = callback(sub_tables, **cb_kwargs)

    # _merge_two can retain a renamed index as a data column when
    # sub-concept index names differ. Drop that extra column.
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
        df = result.df.sort(result.meta_vars(), maintain_order=True)
        df = df.group_by(result.id_vars, maintain_order=True).last()
        # Drop the index column — id_tbl has no time dimension
        idx = getattr(result, "index_var", None)
        if idx and idx in df.columns:
            df = df.drop(idx)
        result = IdTable(df, id_vars=result.id_vars)

    # As for other concepts: the configured limits and unit. ricu applies neither here.
    if isinstance(result, (IdTable, TsTable)):
        bounded = _filter_bounds(result.df, concept_name, concept_cfg.min, concept_cfg.max)
        if len(bounded) < len(result):
            result = _rebuild(result, bounded)
        _attach_config_unit(result, concept_name, concept_cfg)
    return result


def _attach_config_unit(
    table: IdTable | TsTable, concept_name: str, concept_cfg: ConceptConfig
) -> None:
    """Name the configured unit of the concept in the ``units`` of *table*."""
    units = _normalize_expected_units(concept_cfg.unit)
    if units and concept_name in table.columns:
        table.units = {**(table.units or {}), concept_name: units[0]}


def _make_empty_sub(
    sub_name: str,
    env: SourceEnv,
    interval: timedelta,
    bin_mode: BinMode,
    id_type: str | None = None,
) -> TsTable | IdTable:
    """Create an empty table with the sub-concept's target type for merges.

    Use an ``IdTable`` for ``id_tbl`` targets and a ``TsTable`` otherwise.
    Infer the ``id_var`` dtype from the source's ``id_cfg`` table when
    possible (e.g. a ``String`` id built from composite keys).
    """
    id_var = resolve_id_var(env.config, id_type)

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
    item_ids: Collection[int] | None = None,
    _memo: _ConceptMemo | None = None,
) -> IdTable | TsTable:
    """Load one concept with source index and duration column names.

    Implements :func:`load_concept` with the same arguments plus the per-call
    memo ``_memo``, which stores these tables. Internal callers must use this
    function, not the public loader, so joins on shared column names inside
    the pipeline keep working.

    With ``item_ids``, only the items with one of these ids are loaded. This is for
    callbacks that need some of the items of a concept. The memo does not know the ids,
    so they pass neither ``_memo`` nor ``n_workers``.
    """
    concept_cfg = load_concept_cfg(concept_name)

    workers = resolve_n_workers(n_workers)
    if workers > 1:
        # Populate the memo concurrently so the serial loader can retrieve the result.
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

    # Reuse a cached copy when the concept and its load settings match.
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
    items = concept_cfg.items_for_source(source_name, env.config.version)
    if item_ids is not None:
        items = [it for it in items if not set(item_ids).isdisjoint(it.ids or ())]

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

    # Align value column names before concatenation, as R's do_callback.itm
    # does with role names before rbind.
    loaded: list[IdTable | TsTable] = []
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
            item_val_var = _value_column(item.val_var or table_cfg.defaults.val_var, env.config)
            item_unit_var = item.unit_var or table_cfg.defaults.unit_var
        else:
            # fun_itm: no table, use item-level val_var or the conventional "val_var"
            item_val_var = item.val_var or _VALUE_COL
            item_unit_var = item.unit_var
        # The loaders of these classes join the units from the source's item dictionary.
        item_unit_var = item_unit_var or _JOINED_UNIT_VARS.get(item.class_)

        if result is None:
            continue

        if unit_target is not None and item_val_var and item_val_var in result.columns:
            result = _align_item_units(result, item_val_var, item_unit_var, unit_target, unit_terms)
        result = _rename_unit_column(result, item_unit_var, item_val_var)

        # Trim to meta, value, unit and window duration columns, then rename the value
        # column to the concept name. The unit is checked after the items are combined.
        if item_val_var and item_val_var in result.columns:
            meta = set(result.meta_vars())
            keep = meta | {item_val_var, _UNIT_COL}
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
            if concept_name in meta and result.df[concept_name].equals(result.df[item_val_var]):
                # The ID is the value and has its name, if the source calls it `patient_id`.
                result = _rebuild_table(result, result.df.drop(item_val_var))
            elif item_val_var != concept_name:
                result = _rename_value_column(result, item_val_var, concept_name)

        loaded.append(result)

    if not loaded:
        raise ConceptUnavailableError(
            f"No items loaded for concept {concept_name!r} from {env.config.name!r}"
        )

    # Align item indexes to the prototype before concatenation, as in R's rbind_lst.
    proto = loaded[0]
    if len(loaded) > 1 and isinstance(loaded[0], TsTable):
        # Use the first non-empty table as the prototype, as in R's rbind_lst.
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

    if len(loaded) == 1:
        merged = loaded[0]
    else:
        frames = [r.df for r in loaded]
        n_filled = sum(len(df) > 0 for df in frames)
        if n_filled:
            # The duration column of an item without rows does not make windows of entries that
            # have a start only. R's rbind_lst leaves out such items.
            frames = [df if len(df) else df.drop("dur_var", strict=False) for df in frames]
        merged_df = pl.concat(frames, how="diagonal_relaxed")
        # Of windows from several items that start in the same time step, the shorter one comes
        # first, as in R's rbind_lst. With rows from one item only, the exact start decides.
        # Either the items ask for windows, or the concept does and a callback made the durations.
        win_keys: list[str] = []
        if isinstance(proto, WinTable):
            win_keys = proto.meta_vars()
        elif isinstance(proto, TsTable) and target == "win_tbl" and "dur_var" in merged_df.columns:
            win_keys = [*proto.meta_vars(), "dur_var"]
        if win_keys and n_filled > 1:
            merged_df = merged_df.sort(win_keys, maintain_order=True)
        merged = _rebuild_table(proto, merged_df)

    # --- Concept-level processing pipeline (matches R's load_concepts.<type>) ---
    if isinstance(merged, (TsTable, IdTable)) and concept_name in merged.columns:
        target_dtype = _concept_class_target_dtype(concept_cfg.primary_class)
        if target_dtype is not None:
            merged = _rebuild_table(merged, _force_type(merged.df, concept_name, target_dtype))

        merged = _rebuild_table(
            merged, _filter_bounds(merged.df, concept_name, concept_cfg.min, concept_cfg.max)
        )

        # Only numeric concepts have a unit to check, as in R.
        if concept_cfg.primary_class not in _UNITLESS_CLASSES:
            merged = _rebuild_table(
                merged,
                _report_set_unit(merged.df, _UNIT_COL, concept_name, concept_cfg.unit),
            )
        elif _UNIT_COL in merged.columns:
            merged = _rebuild_table(merged, merged.df.drop(_UNIT_COL))

        # Keep configured factor levels as in R's load_concepts.fct_cncpt.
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

    # Drop rows with a null concept value, as R's rm_na_val_var does. Character
    # concepts keep them because R's load_concepts.character_cncpt skips that step.
    if (
        isinstance(merged, (TsTable, IdTable))
        and concept_name in merged.columns
        and concept_cfg.primary_class != ConceptClass.CHR
    ):
        cleaned_df = merged.df.drop_nulls(subset=[concept_name])
        if len(cleaned_df) < len(merged):
            merged = _rebuild_table(merged, cleaned_df)

    # Wrap callback-created durations as a WinTable before aggregation
    # so windows group by ID, index and duration as in R.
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

    # Aggregations such as median can return floats. Restore the integer type
    # as in R's load_concepts.integer_cncpt.
    if (
        concept_cfg.primary_class in (ConceptClass.INT, ConceptClass.INTEGER)
        and concept_name in merged.columns
    ):
        merged = _rebuild_table(merged, _force_type(merged.df, concept_name, pl.Int64()))

    _attach_config_unit(merged, concept_name, concept_cfg)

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
            function: ``median``, ``median_low`` (of an even number of values,
            the lower of the two in the middle), ``mean``, ``min``, ``max``,
            ``sum``, ``prod``, ``var``, ``sd``, ``first``, ``last``, ``any``,
            ``all`` or ``list``. ``False``: no aggregation. A composite concept
            (e.g. ``map`` or ``sofa``) passes a string on to its inputs. With
            ``False``, it still takes one row per id and time from each input,
            combined by the input's own setting, and gives one row per id and
            time. ricu repeats the rows there.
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
    # reused within this call unless ``cache=False``.
    workers = resolve_n_workers(n_workers)
    memo = _ConceptMemo() if cache or workers > 1 else None
    if workers > 1:
        # Fill the memo concurrently and let the serial loop collect results
        # and handle errors as in a serial load.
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
    # A wide merge needs unique rows per ID and index, so R's
    # load_concepts.concept requires aggregation when merging concepts.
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

    # Follow R's res[[1L]] and return a lone concept as loaded, including win_tbl.
    if len(raw) == 1:
        return raw[0]

    # Expand win_tbl concepts to join them with ts_tbl concepts. Aggregate
    # overlaps to one row per (id, step), as in R's load_concepts.concept.
    tables = [expand_aggregated(t, aggregate) if isinstance(t, WinTable) else t for t in raw]

    # Order ts-tables before id-tables so the merge result keeps a time index
    # (R: ind <- c(which(ts), which(id))).
    ts_tables = [t for t in tables if isinstance(t, TsTable)]
    id_tables = [t for t in tables if not isinstance(t, TsTable)]
    merged = _merge_tables(ts_tables + id_tables)

    # Put metadata columns first as in R's setcolorder, and sort by them for stable row order.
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
