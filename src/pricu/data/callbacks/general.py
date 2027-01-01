"""Generic transforms, callback factories, expand helpers, and cross-dataset callbacks.

These are reusable across all data sources (eICU, MIMIC, MIIV, etc.).
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from datetime import timedelta
from typing import Any, cast

import polars as pl

from pricu.core.merge import _align_key_dtypes
from pricu.core.tables import BinMode
from pricu.data.env import (
    CacheToken,
    SourceEnv,
    cache_get,
    cache_put,
    cache_token,
    register_env_cache,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

# Callbacks take a DataFrame or typed table (None for fun_itm) and item
# fields as keyword arguments. Any covers DataFrame, TsTable, IdTable,
# WinTable, and None results.
CallbackFn = Callable[..., Any]


# ---------------------------------------------------------------------------
# Series-level transform functions  (Series → Series)
# ---------------------------------------------------------------------------


def fahr_to_cels(s: pl.Series) -> pl.Series:
    return (s - 32) * 5 / 9


def as_numeric(s: pl.Series) -> pl.Series:
    # Trim surrounding whitespace to match R's as.numeric().
    if s.dtype == pl.Utf8 or s.dtype == pl.String:
        s = s.str.strip_chars()
    return s.cast(pl.Float64, strict=False)


def binary_op(op: Callable, y: float | int) -> Callable[[pl.Series], pl.Series]:
    def _apply(s: pl.Series) -> pl.Series:
        result: pl.Series = op(s, y)
        return result

    return _apply


def set_val(val: object) -> Callable[[pl.Series], pl.Series]:
    def _apply(s: pl.Series) -> pl.Series:
        return pl.Series(s.name, [val] * len(s))

    return _apply


def set_val_nan(val: object) -> Callable[[pl.Series], pl.Series]:
    """Set non-null values to *val*; leave nulls unchanged."""

    def _apply(s: pl.Series) -> pl.Series:
        name = s.name
        # pl.lit(val) infers the Polars dtype, so no explicit cast is needed.
        return (
            s.to_frame()
            .select(
                pl.when(pl.col(name).is_not_null()).then(pl.lit(val)).otherwise(None).alias(name)
            )
            .to_series()
        )

    return _apply


def set_val_nan_nonzero(val: object) -> Callable[[pl.Series], pl.Series]:
    """Set zeros to null, then set non-null values to *val*."""

    def _apply(s: pl.Series) -> pl.Series:
        name = s.name
        return (
            s.to_frame()
            .select(
                pl.when(pl.col(name).is_null() | (pl.col(name).cast(pl.Float64, strict=False) == 0))
                .then(pl.lit(None))
                .otherwise(pl.lit(val))
                .alias(name)
            )
            .to_series()
        )

    return _apply


def clip_upper(val: float) -> Callable[[pl.Series], pl.Series]:
    """Clip values to upper bound *val* (pmin equivalent)."""

    def _apply(s: pl.Series) -> pl.Series:
        return s.clip(upper_bound=val)

    return _apply


def clip_upper_and_drop_zeros(val: float) -> Callable[[pl.Series], pl.Series]:
    """Set zeros to null, then clip to upper bound *val*.

    Rates that end with a zero keep it (:func:`ends_with_zero`).
    """

    def _apply(s: pl.Series) -> pl.Series:
        name = s.name
        return (
            s.to_frame()
            .select(
                pl.when(pl.col(name) == 0)
                .then(pl.lit(None).cast(s.dtype))
                .otherwise(pl.col(name).clip(upper_bound=val))
                .alias(name)
            )
            .to_series()
        )

    _apply.with_zeros = clip_upper(val)  # type: ignore[attr-defined]
    return _apply


def percent_as_numeric(s: pl.Series) -> pl.Series:
    """Strip % and cast to float."""
    return (
        s.cast(pl.Utf8, strict=False)
        .str.replace("%", "", literal=True)
        .cast(pl.Float64, strict=False)
    )


def sub_trans(regex: str, repl: str) -> Callable[[pl.Series], pl.Series]:
    """Apply ``str.replace(regex, repl, ignore_case=True)`` to a series."""

    def _apply(s: pl.Series) -> pl.Series:
        return s.cast(pl.Utf8, strict=False).str.replace(f"(?i){regex}", repl, literal=False)

    return _apply


def comp_na(op: Callable, y: object) -> Callable[[pl.Series], pl.Series]:
    def _apply(s: pl.Series) -> pl.Series:
        result: pl.Series = s.is_not_null() & op(s, y)
        return result

    return _apply


def identity_callback(s: pl.Series) -> pl.Series:
    return s


# ---------------------------------------------------------------------------
# Callback factories  (return (df, val_var, unit_var, **kwargs) → df)
# ---------------------------------------------------------------------------


def transform_fun(fun: Callable[[pl.Series], pl.Series], *args: object) -> CallbackFn:
    """Apply *fun* to the val_var column.

    Use ``fun.with_zeros`` instead, if there is one, for rates that end with a zero.
    """

    def _cb(
        df: pl.DataFrame | None, val_var: str | None = None, **kwargs: object
    ) -> pl.DataFrame | None:
        if df is None:
            return df
        if val_var is None or val_var not in df.columns:
            return df
        apply = getattr(fun, "with_zeros", fun) if kwargs.get("zero_ends") else fun
        return df.with_columns(apply(df[val_var], *args).alias(val_var))

    return _cb


def convert_unit(
    fun: Callable[[pl.Series], pl.Series] | list,
    new: str | list,
    rgx: str | list | None = None,
    ignore_case: bool = True,
) -> CallbackFn:
    """Apply *fun* and set *unit_var* to *new* where *unit_var* matches *rgx*.

    A ``None`` or empty *rgx* matches every row. When *fun*, *new*, and
    *rgx* are lists (R's ``c(...)``), apply the corresponding entries in
    order, as in R's ``convert_unit``.
    """
    fun_list = fun if isinstance(fun, list) else [fun]
    new_list = new if isinstance(new, list) else [new] * len(fun_list)
    if rgx is None:
        rgx_list: list = [None] * len(fun_list)
    elif isinstance(rgx, list):
        rgx_list = rgx
    else:
        rgx_list = [rgx] * len(fun_list)

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        unit_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if df is None:
            return df
        if val_var is None or val_var not in df.columns:
            return df

        for i, fn in enumerate(fun_list):
            cur_new = new_list[i]
            cur_rgx = rgx_list[i]

            if cur_rgx is None or cur_rgx == "":
                df = df.with_columns(fn(df[val_var]).alias(val_var))
                if unit_var is not None and unit_var in df.columns:
                    df = df.with_columns(pl.lit(cur_new).alias(unit_var))
                continue

            if unit_var is None or unit_var not in df.columns:
                continue

            pattern = f"(?i){cur_rgx}" if ignore_case else cur_rgx
            mask = df[unit_var].cast(pl.Utf8, strict=False).str.contains(pattern)

            converted = (
                pl.when(mask).then(fn(df[val_var])).otherwise(pl.col(val_var)).alias(val_var)
            )
            new_unit = (
                pl.when(mask).then(pl.lit(cur_new)).otherwise(pl.col(unit_var)).alias(unit_var)
            )
            df = df.with_columns(converted, new_unit)

        return df

    return _cb


def apply_map(map_dict: dict, var: str = "val_var") -> CallbackFn:
    """Map values from the column named by keyword *var* into ``val_var``.

    Match the selected column's values against the keys in *map_dict*.
    """

    # Clean _bq_ prefix from keys (backtick-quoted R identifiers)
    clean_map: dict = {}
    for k, v in map_dict.items():
        if isinstance(k, str) and k.startswith("_bq_"):
            stripped = k[4:]
            try:
                key: int | str = int(stripped)
            except (ValueError, TypeError):
                key = stripped
        else:
            key = k
        clean_map[key] = v

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if df is None:
            return df
        if var == "val_var":
            map_col = val_var
        else:
            map_col = kwargs.get(var)  # type: ignore[assignment]
        if map_col is None or map_col not in df.columns:
            return df
        if val_var is None:
            return df

        series = df[map_col]
        # Try int cast if all keys are int
        if clean_map and all(isinstance(k, int) for k in clean_map):
            series = series.cast(pl.Int64, strict=False)

        # Coerce map values to common type when mixed (e.g. int + float)
        vals = list(clean_map.values())
        if (
            vals
            and any(isinstance(v, float) for v in vals)
            and any(isinstance(v, int) for v in vals)
        ):
            coerced_map = {
                k: float(v) if isinstance(v, (int, float)) else v for k, v in clean_map.items()
            }
        else:
            coerced_map = clean_map
        mapped = series.replace_strict(coerced_map, default=None)
        return df.with_columns(mapped.alias(val_var))

    return _cb


EXACT_TIME = "__exact_time"
"""Column with the time of a row before it is rounded to the time step."""


def with_exact_time(callback: CallbackFn) -> CallbackFn:
    """Let the loader add the column ``EXACT_TIME`` to the table *callback* gets."""
    callback.exact_time = True  # type: ignore[attr-defined]
    return callback


def takes_exact_time(callback: CallbackFn | None) -> bool:
    """Whether *callback* is marked by :func:`with_exact_time`."""
    return getattr(callback, "exact_time", False)


def ends_with_zero(callback: CallbackFn) -> CallbackFn:
    """Mark a *callback* whose rates end with a 0 in ``BinMode.IRREGULAR``."""
    callback.zero_ends = True  # type: ignore[attr-defined]
    return callback


def combine_callbacks(*funs: CallbackFn) -> CallbackFn:
    """Chain callbacks and pass typed-table metadata to later steps.

    Pass ``index_var`` from ``TsTable`` and ``WinTable`` results through
    *kwargs*. Rewrap bare ``DataFrame`` results with the preceding table's
    metadata so later steps still receive a typed table. This mirrors R,
    where ``ts_tbl`` carries the metadata and callbacks read it via
    ``index_var(x)``. Later steps get ``zero_ends=True`` after a callback marked by
    :func:`ends_with_zero`.
    """
    from pricu.core.tables import IdTable, TsTable, WinTable, wrap_callback_result

    def _cb(
        x: pl.DataFrame | IdTable | TsTable | WinTable | None, **kwargs: object
    ) -> pl.DataFrame | IdTable | TsTable | WinTable | None:
        for fn in funs:
            result: Any = fn(x, **kwargs)
            if isinstance(x, (IdTable, TsTable, WinTable)) and isinstance(result, pl.DataFrame):
                result = wrap_callback_result(result, x)
            if isinstance(result, (TsTable, WinTable)):
                kwargs = {**kwargs, "index_var": result.index_var}
            if getattr(fn, "zero_ends", False) and kwargs.get("bin_mode") == BinMode.IRREGULAR:
                kwargs = {**kwargs, "zero_ends": True}
            x = result
        return x

    return with_exact_time(_cb) if any(map(takes_exact_time, funs)) else _cb


def ts_to_win_tbl(win_dur: timedelta) -> CallbackFn:
    """Add a fixed *dur_var* column of duration *win_dur*.

    Mirrors R's ``ts_to_win_tbl()``.
    """

    def _cb(df: pl.DataFrame | None, **kwargs: object) -> pl.DataFrame | None:
        if df is None:
            return df
        return df.with_columns(pl.lit(win_dur).alias("dur_var"))

    return _cb


# ---------------------------------------------------------------------------
# Core expand helpers
# ---------------------------------------------------------------------------


def _expand_df(
    df: pl.DataFrame,
    id_vars: list[str],
    index_var: str,
    end_var: str,
    step_us: int,
    keep_cols: list[str] | None = None,
) -> pl.DataFrame:
    """Expand each row at regular time steps, as in R's ``expand()``.

    Generate steps from *index_var* through the inclusive bound *end_var*.

    Args:
        df: Input DataFrame.
        id_vars: ID column names (metadata).
        index_var: Start-time column (Duration dtype).
        end_var: End-time column (Duration dtype).
        step_us: Step size in microseconds.
        keep_cols: Columns to retain in output. Defaults to id_vars + [index_var].

    Returns:
        Expanded DataFrame.
    """
    from pricu.core.tables import IdTable

    if isinstance(df, IdTable):
        df = df.df

    if keep_cols is None:
        keep_cols = id_vars + [index_var]

    if df.is_empty():
        avail = [c for c in keep_cols if c in df.columns]
        return df.select(avail) if avail else df

    # Filter: start ≤ end, both not null
    df = df.filter(
        pl.col(index_var).is_not_null()
        & pl.col(end_var).is_not_null()
        & (pl.col(index_var) <= pl.col(end_var))
    )
    if df.is_empty():
        avail = [c for c in keep_cols if c in df.columns]
        return df.select(avail) if avail else df

    df = df.with_row_index("__row")
    df = df.with_columns(
        pl.col(index_var).dt.total_microseconds().alias("__start"),
        (
            (pl.col(end_var).dt.total_microseconds() - pl.col(index_var).dt.total_microseconds())
            // step_us
        )
        .clip(lower_bound=0)
        .cast(pl.Int64)
        .alias("__n"),
    )

    steps = (
        df.select(["__row", "__start", "__n"])
        .with_columns(pl.int_ranges(0, pl.col("__n") + 1).alias("__s"))
        .drop("__n")
        .explode("__s")
    )

    # Join back (drop helpers + end_var from the main df side)
    main_cols = [c for c in df.columns if c not in {"__start", "__n"}]
    result = steps.join(df.select(main_cols), on="__row", how="left")

    result = result.with_columns(
        (pl.col("__start") + pl.col("__s") * step_us).cast(pl.Duration("us")).alias(index_var)
    )

    to_drop = ["__row", "__s", "__start", end_var]
    result = result.drop([c for c in to_drop if c in result.columns])

    final_cols = [c for c in keep_cols if c in result.columns]
    return result.select(final_cols) if final_cols else result


def _create_intervals(
    df: pl.DataFrame,
    id_vars: list[str],
    index_var: str,
    interval: timedelta,
    overhang: timedelta = timedelta(hours=1),
    max_len: timedelta = timedelta(hours=6),
) -> pl.DataFrame:
    """Compute end times for expand_intervals (R's create_intervals).

    For each row: endtime = index_var + min(diff_to_next, max_len) - interval,
    where diff_to_next is the difference to the next observation within the
    same group.  The last observation uses *overhang* as the diff.

    Both limits are at least one step. In R, a step longer than a limit puts the
    end before the start, which drops the observation. Of several observations
    in one step only the last one counts, as in R.
    """
    overhang = max(overhang, interval)
    max_len = max(max_len, interval)
    interval_us = int(interval.total_seconds() * 1_000_000)
    overhang_us = int(overhang.total_seconds() * 1_000_000)
    max_len_us = int(max_len.total_seconds() * 1_000_000)

    df = df.sort(id_vars + [index_var], maintain_order=True)

    next_us = pl.col(index_var).shift(-1).over(id_vars).dt.total_microseconds()
    curr_us = pl.col(index_var).dt.total_microseconds()
    diff_us = (next_us - curr_us).fill_null(overhang_us)

    # Clamp the gap to [0, max_len] and subtract one step for inclusive expansion.
    clamped = diff_us.clip(lower_bound=0, upper_bound=max_len_us)

    df = df.with_columns((curr_us + clamped - interval_us).cast(pl.Duration("us")).alias("endtime"))
    return df


def group_measurements(
    df: pl.DataFrame,
    id_vars: list[str],
    index_var: str,
    interval: timedelta,
    max_gap: timedelta,
    group_var: str = "grp_var",
) -> pl.DataFrame:
    """Start a new measurement group when the gap exceeds *max_gap*.

    The gap is measured from the previous observation, as in R's
    ``group_measurements()``.
    """
    max_gap_us = int(max_gap.total_seconds() * 1_000_000)

    df = df.sort(id_vars + [index_var], maintain_order=True)

    prev_us = pl.col(index_var).shift(1).over(id_vars).dt.total_microseconds()
    curr_us = pl.col(index_var).dt.total_microseconds()
    diff_us = curr_us - prev_us

    is_new_group = diff_us.is_null() | (diff_us > max_gap_us)

    df = df.with_columns(is_new_group.cast(pl.Int64).cum_sum().over(id_vars).alias(group_var))
    return df


def calc_dur(
    df: pl.DataFrame,
    val_var: str,
    min_var: str,
    max_var: str,
    grp_var: str | None,
    id_vars: list[str],
    index_var: str,
) -> pl.DataFrame:
    """Compute durations per *id_vars* and *grp_var*, as in R's ``calc_dur()``.

    Set *index_var* to ``min(min_var)`` and *val_var* to ``max(max_var) - min(min_var)``.
    The groups keep the order in which they first appear, as with ``by`` in R.
    """
    if df.is_empty():
        return df.with_columns(pl.col(index_var).alias(val_var))

    by_cols = id_vars + ([grp_var] if grp_var else [])
    result = df.group_by(by_cols, maintain_order=True).agg(
        pl.col(min_var).min().alias(index_var),
        pl.col(max_var).max().alias("__max"),
    )
    result = result.with_columns((pl.col("__max") - pl.col(index_var)).alias(val_var)).drop("__max")
    return result


def _r_strsplit_format(s: str | None, sep: str = r",\s*") -> str | None:
    """Split *s* at the regex *sep* and format the parts as a string.

    Keep a single part as plain text and format multiple parts as ``c("a", "b")``.
    """
    if s is None:
        return None
    import re

    # Cut at each match by hand. re.split would add captured groups of *sep* to the parts.
    parts: list[str] = []
    start = 0
    for m in re.finditer(sep, s):
        parts.append(s[start : m.start()])
        start = m.end()
    parts.append(s[start:])
    if len(parts) == 1:
        return parts[0]
    quoted = ", ".join(f'"{p}"' for p in parts)
    return f"c({quoted})"


def list_split(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    sep: str = r",\s*",
    **kwargs: object,
) -> pl.DataFrame | None:
    """Split codes stored together in ``val_var`` at the regex *sep*.

    Keep single-part values as is and format multiple parts as ``c("a", "b")``.
    The callback has no counterpart in ricu.
    """
    if df is None or val_var is None:
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df
    raw = raw.with_columns(
        pl.col(val_var).map_elements(lambda s: _r_strsplit_format(s, sep), return_dtype=pl.String)
    )
    return raw


def aggregate_fun(fun: str, new_unit: str) -> CallbackFn:
    """Drop ``unit_var``, aggregate ``val_var`` with *fun*, and set *new_unit*.

    Mirrors R's ``aggregate_fun``.
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        unit_var: str | None = None,
        id_var: str | None = None,
        index_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if df is None or val_var is None or id_var is None:
            return df

        from pricu.core.tables import IdTable, TsTable

        raw = df.df if isinstance(df, (IdTable, TsTable)) else df

        # Drop unit_var before aggregation (R: set(x, j = unit_var, value = NULL))
        if unit_var and unit_var in raw.columns:
            raw = raw.drop(unit_var)

        meta = [c for c in [id_var, index_var] if c and c in raw.columns]
        agg_map = {"sum": pl.col(val_var).sum(), "mean": pl.col(val_var).mean()}
        agg_expr = agg_map.get(fun, pl.col(val_var).first())
        raw = raw.group_by(meta).agg(agg_expr)

        if unit_var:
            raw = raw.with_columns(pl.lit(new_unit).alias(unit_var))

        return raw

    return _cb


def _floor_series(s: pl.Series) -> pl.Series:
    """Element-wise floor for a numeric Series (R's ``floor``)."""
    return s.cast(pl.Float64, strict=False).floor()


def _expand_intervals_df(
    df: pl.DataFrame,
    id_var: str,
    index_var: str,
    interval: timedelta,
    keep_vars: list[str],
    grp_var: str | None = None,
) -> pl.DataFrame:
    """Create intervals then expand (R's ``expand_intervals()``)."""
    by_vars = [id_var] + ([grp_var] if grp_var and grp_var in df.columns else [])
    df = _create_intervals(df, by_vars, index_var, interval)
    step_us = int(interval.total_seconds() * 1_000_000)
    keep_cols = [id_var, index_var] + [
        v for v in keep_vars if v != id_var and v != index_var and v in df.columns
    ]
    return _expand_df(df, [id_var], index_var, "endtime", step_us, keep_cols)


# ---------------------------------------------------------------------------
# Table-level callbacks
# ---------------------------------------------------------------------------


def vent_flag(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    index_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Keep rows with a non-null, nonzero ``val_var``, as in R's ``vent_flag()``.

    Copy the duration offset in ``val_var`` to ``index_var`` as the event time,
    then set ``val_var`` to ``True``.
    """
    if df is None or val_var is None or val_var not in df.columns:
        return df
    col = df[val_var]
    # R keeps rows whose value is neither NA nor zero. Durations cannot be cast to
    # Boolean, so test null and zero explicitly.
    if col.dtype in (pl.Duration("us"), pl.Duration("ms"), pl.Duration("ns")) or str(
        col.dtype
    ).startswith("Duration"):
        zero_dur = pl.duration(microseconds=0)
        mask = pl.col(val_var).is_not_null() & (pl.col(val_var) != zero_dur)
    else:
        mask = pl.col(val_var).is_not_null() & (pl.col(val_var).cast(pl.Float64, strict=False) != 0)
    df = df.filter(mask)
    if index_var and index_var in df.columns and val_var in df.columns:
        df = df.with_columns(pl.col(val_var).alias(index_var))
    return df.with_columns(pl.lit(True).alias(val_var))


def repeat_until_stop(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    stop_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Expand each row from index_var to stop_var at *interval* steps.

    Mirrors R's ``repeat_until_stop()``.
    """
    if df is None:
        return df
    if stop_var is None or stop_var not in df.columns:
        return df
    if index_var is None or index_var not in df.columns:
        return df
    if interval is None or id_var is None:
        return df

    # A missing stop time keeps the start row as a single point.
    df = df.with_columns(
        pl.when(pl.col(stop_var).is_null())
        .then(pl.col(index_var))
        .otherwise(pl.col(stop_var))
        .alias(stop_var)
    )

    step_us = int(interval.total_seconds() * 1_000_000)
    # Keep ALL columns (R: keep_vars = colnames(x))
    keep_cols = [c for c in df.columns if c != stop_var]
    return _expand_df(df, [id_var], index_var, stop_var, step_us, keep_cols)


def dex_to_10(ids: list | object, factors: list | object) -> CallbackFn:
    """Scale val_var by *factor* for rows whose sub_var matches each ID group.

    Mirrors R's ``dex_to_10()``.
    """
    if not isinstance(ids, list):
        ids = [ids]
    if not isinstance(factors, list):
        factors = [factors]

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        sub_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if df is None or val_var is None or sub_var is None:
            return df
        if val_var not in df.columns or sub_var not in df.columns:
            return df

        sub_series = df[sub_var].cast(pl.Int64, strict=False)
        val_expr = pl.col(val_var)
        for id_group, factor in zip(ids, factors, strict=True):
            if not isinstance(id_group, list):
                id_group = [id_group]
            mask = sub_series.is_in(id_group)
            val_expr = pl.when(mask).then(val_expr * factor).otherwise(val_expr)
        return df.with_columns(val_expr.alias(val_var))

    return _cb


# ---------------------------------------------------------------------------
# Weight / concept loading helpers
# ---------------------------------------------------------------------------


_concept_agg_cache: dict[tuple[str, str, str, timedelta], tuple[CacheToken, pl.DataFrame]] = {}
"""Cache for patient-level aggregated concept lookups (e.g. weight).

Keyed on (source_name, concept, id_var, interval); the aggregate is stored
under ``_AGG_COL`` and named for the caller only when it is joined.
"""
register_env_cache(_concept_agg_cache)

_AGG_COL = "__concept_agg__"


def _add_concept_to_df(
    df: pl.DataFrame,
    concept_name: str,
    env: object,
    interval: timedelta,
    id_var: str,
    var_name: str,
) -> pl.DataFrame:
    """Load *concept_name* from *env* and join its per-ID median into *df* by *id_var*.

    Cache by ``(source, concept, id_var, interval)`` so items can reuse the
    aggregate with their own column names.
    """
    # Use the internal loader to retain source column names.
    from pricu.data.concepts import (  # avoid circular at module level
        ConceptUnavailableError,
        _load_concept,
    )

    src_env = cast("SourceEnv", env)
    # The key holds the id column, which implies the id level loaded below.
    cache_key = (src_env.config.name, concept_name, id_var, interval)

    agg = cache_get(_concept_agg_cache, cache_key, src_env)
    if agg is None:
        token = cache_token(src_env)
        # Load at the requested ID level so the aggregate uses the join's IDs.
        id_type = next(
            (name for name, cfg in src_env.config.id_cfg.items() if cfg.id == id_var), None
        )
        if id_type is None:
            raise ValueError(
                f"id_var {id_var!r} is not an id column of source '{src_env.config.name}'"
            )
        try:
            concept_tbl = _load_concept(concept_name, src_env, interval=interval, id_type=id_type)
        except ConceptUnavailableError as exc:
            logger.warning("%s: not added (%s)", concept_name, exc)
            return df
        cdf = concept_tbl.df
        meta = set(concept_tbl.id_vars)
        data_cols = [c for c in cdf.columns if c not in meta]
        if not data_cols:
            # Same outcome as an unavailable concept: no value to add.
            logger.warning("%s: not added (loaded without a value column)", concept_name)
            return df
        agg = cdf.group_by(id_var).agg(pl.col(data_cols[0]).median().alias(_AGG_COL))
        cache_put(_concept_agg_cache, cache_key, token, agg)

    df, agg = _align_key_dtypes(df, agg.rename({_AGG_COL: var_name}), [id_var])
    return df.join(agg, on=id_var, how="left")


def _add_weight_to_df(
    df: pl.DataFrame,
    weight_var: str | None,
    env: object,
    interval: timedelta,
    id_var: str,
    *,
    assume: bool = False,
) -> pl.DataFrame:
    """Add patient weight to *df*, preferring weights already in the table.

    Join concept-level weight by *id_var* to fill missing weights, as in R's
    ``add_weight()``. With *assume*, rows that still have
    none get one as in :func:`with_assumed_weight`.
    """
    col = weight_var or "weight"
    has_existing = col in df.columns

    if has_existing:
        # Keep the source weight under a temporary name for the concept join.
        tmp = "__existing_weight"
        df = df.rename({col: tmp})
        df = df.with_columns(pl.col(tmp).cast(pl.Float64, strict=False))

    df = _add_concept_to_df(df, "weight", env, interval, id_var, col)

    if has_existing:
        df = df.with_columns(
            pl.when(pl.col(tmp).is_not_null()).then(pl.col(tmp)).otherwise(pl.col(col)).alias(col)
        ).drop(tmp)

    if assume:
        # avoid circular imports
        from pricu.data.callbacks.concept_callbacks.sofa import _assumed_weight
        from pricu.data.concepts import ConceptUnavailableError, _load_concept, _make_empty_sub

        if has_existing:
            # the weight recorded with another infusion of the stay
            df = _add_concept_to_df(
                df, "_infusion_weight", env, interval, id_var, "__infusion_weight"
            )
        known = [c for c in (col, "__infusion_weight") if c in df.columns]
        no_weight = pl.lit(None, dtype=pl.Float64)
        df = df.with_columns(pl.coalesce(*known, no_weight).alias(col))
        df = df.drop("__infusion_weight", strict=False)
        if df[col].null_count() == 0:
            return df

        src_env = cast("SourceEnv", env)
        id_type = _id_type_of(env, id_var, "with_assumed_weight")
        stay = {}
        # the age by the minute, so that a newborn is one at every time step
        for name, step in (("sex", interval), ("_age", timedelta(minutes=1))):
            try:
                stay[name] = _load_concept(name, src_env, interval=step, id_type=id_type)
            except ConceptUnavailableError:
                stay[name] = _make_empty_sub(name, src_env, step, BinMode.LEFT, id_type)
        assumed = _assumed_weight(df, [id_var], stay["sex"], stay["_age"])
        df = df.with_columns(pl.col(col).fill_null(assumed))

    return df


def with_assumed_weight(callback: CallbackFn) -> CallbackFn:
    """Let a callback that divides by the weight assume one in stays without one.

    A newborn gets another weight than an adult, whose weight goes by sex.

    Everything else stays as in *callback*: rates that are per kg already are
    not divided, and a known weight is always used. If the source records weights
    with its infusions, a row without one takes the median of its stay, whatever
    the drug, before a weight is assumed.
    """
    # Most callbacks accept any argument, and would ignore this one
    if "assume_weight" not in inspect.signature(callback).parameters:
        raise TypeError(f"{callback} does not take a weight to assume")

    def _cb(df: pl.DataFrame | None, **kwargs: Any) -> Any:
        return callback(df, assume_weight=True, **kwargs)

    return with_exact_time(_cb) if takes_exact_time(callback) else _cb


# ---------------------------------------------------------------------------
# fun_itm support: fwd_concept
# ---------------------------------------------------------------------------


def _id_type_of(env: object, id_var: str | None, who: str) -> str | None:
    """Name of the id level whose column is *id_var* (``None`` if *id_var* is ``None``).

    Callbacks receive the caller's id column; concept loads take the id level.
    """
    if id_var is None:
        return None
    for name, cfg in env.config.id_cfg.items():  # type: ignore[attr-defined]
        if cfg.id == id_var:
            return str(name)
    raise ValueError(f"{who}: id column {id_var!r} is not an id level of the source")


def fwd_concept(concept: str) -> CallbackFn:
    """Load *concept* from ``env`` and rename its value column to ``val_var``.

    Used by ``fun_itm`` to derive one concept from another. Return a typed
    table so ``combine_callbacks`` can pass its metadata, such as
    ``index_var``, to downstream callbacks.

    R's ``fwd_concept`` passes
    ``aggregate = FALSE`` to ``load_concepts()`` to preserve individual
    observations so that downstream callbacks (e.g. ``urine_rate``)
    can use them before the outer concept aggregates them.

    Load at the caller's ID level, interval and bin mode, retaining the
    inner table's metadata. R forwards ``id_type`` and ``interval``.
    The bin mode is specific to pricu. Errors propagate. If the concept
    is unavailable for the source, it raises
    :class:`~pricu.data.concepts.ConceptUnavailableError`, which the
    ``fun_itm`` loader treats as "item unavailable".
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        env: object = None,
        interval: timedelta | None = None,
        id_var: str | None = None,
        bin_mode: BinMode = BinMode.LEFT,
        **kwargs: object,
    ) -> Any:
        if env is None:
            logger.warning("fwd_concept(%r): env is None", concept)
            return df
        # Use the internal loader to retain source column names.
        from pricu.data.concepts import _load_concept, _rename_value_column  # avoid circular import

        id_type = _id_type_of(env, id_var, f"fwd_concept({concept!r})")

        result_tbl = _load_concept(
            concept,
            env,  # type: ignore[arg-type]
            interval=interval or timedelta(hours=1),
            bin_mode=bin_mode,
            aggregate=False,
            id_type=id_type,
        )

        # Keep the typed table so combine_callbacks can pass its metadata.
        # GCS needs WinTable to expand ett_gcs sedation windows.
        data_cols = result_tbl.data_vars()
        if data_cols and val_var and data_cols[0] != val_var:
            return _rename_value_column(result_tbl, data_cols[0], val_var)
        return result_tbl

    return _cb


def repeat_with_last(concept: str, *ids: int) -> CallbackFn:
    """Expand each row like :func:`repeat_until_stop`, with the last value of other items.

    These are the items of *concept* with *ids*, usually of the same concept as the row. A time
    step takes their value that was recorded last in or before it, but not before the step in
    which the row starts. Without one, it keeps the value of the row.
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        index_var: str | None = None,
        interval: timedelta | None = None,
        id_var: str | None = None,
        env: object = None,
        bin_mode: BinMode = BinMode.LEFT,
        **kwargs: Any,
    ) -> Any:
        if df is None or not (val_var and index_var and interval and id_var):
            return df
        from pricu.data.concepts import _load_concept  # avoid circular import

        rows = repeat_until_stop(
            getattr(df, "df", df).with_columns(pl.col(index_var).alias("__from")),
            val_var=val_var,
            index_var=index_var,
            interval=interval,
            id_var=id_var,
            **kwargs,
        )
        assert rows is not None
        last = _load_concept(
            concept,
            env,  # type: ignore[arg-type]
            interval=interval,
            bin_mode=bin_mode,
            id_type=_id_type_of(env, id_var, f"repeat_with_last({concept!r})"),
            item_ids=ids,
        )
        time = pl.col(last.index_var)
        values = last.df.select(
            id_var, time.alias(index_var), time.alias("__at"), pl.col(concept).alias("__last")
        )
        rows, values = _align_key_dtypes(rows, values, [id_var])
        # Of rows that overlap, the first one to start has a value if any of them has.
        rows = rows.sort(index_var, "__from", maintain_order=True).join_asof(
            values.sort(index_var), on=index_var, by=id_var, check_sortedness=False
        )
        since_start = pl.col("__at") >= pl.col("__from")
        return rows.with_columns(
            pl.when(since_start).then("__last").otherwise(val_var).alias(val_var)
        ).drop("__from", "__at", "__last")

    return _cb


# ---------------------------------------------------------------------------
# LOS callback
# ---------------------------------------------------------------------------


def los_callback(
    df: pl.DataFrame | None,
    env: object | None = None,
    id_var: str | None = None,
    win_type: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Compute length of stay as ``end - start`` in days.

    Ports R's ``los_callback``, which keeps only the first of
    several stays of an ID. Here each stay has one row, in the order of the starts, and the
    concept's ``aggregate`` combines them.
    """
    if env is None or id_var is None or win_type is None:
        logger.debug("los_callback: missing env/id_var/win_type, returning df")
        return df

    from pricu.data.id_windows import id_map

    id_cfg = env.config.id_cfg  # type: ignore[attr-defined]
    if all(cfg.id != id_var for cfg in id_cfg.values()):
        logger.debug("los_callback: id_var=%r not found in id_cfg", id_var)
        return df
    if win_type not in id_cfg:
        logger.debug("los_callback: win_type=%r not in id_cfg", win_type)
        return df
    win_var = id_cfg[win_type].id

    # A stay that contains several finer ones can have rows that differ by a minute, because
    # the times are rounded from the start of each finer stay. It must count once in a sum.
    length = (pl.col("end") - pl.col("start")).dt.total_microseconds() / 86_400_000_000.0
    keys = list(dict.fromkeys([id_var, win_var]))
    return (
        id_map(env, id_var, win_var, "start", "end")  # type: ignore[arg-type]
        .with_columns(length.alias("val_var"))
        .group_by(keys)
        .agg(pl.col("start").min(), pl.col("val_var").median())
        .sort([id_var, "start", win_var])
        .select(id_var, "val_var")
    )


# ---------------------------------------------------------------------------
# Blood cell ratio
# ---------------------------------------------------------------------------


def _empty_ratio(df: pl.DataFrame, val_var: str, unit_var: str | None) -> pl.DataFrame:
    """Return an empty table with the schema of :func:`blood_cell_ratio`."""
    out = df.with_columns(pl.col(val_var).cast(pl.Float64, strict=False))
    if unit_var and unit_var in out.columns:
        out = out.with_columns(pl.col(unit_var).cast(pl.String))
    return out.filter(pl.lit(False))


def blood_cell_ratio(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    env: object | None = None,
    id_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    bin_mode: BinMode = BinMode.LEFT,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert absolute blood cell counts to percentages of WBC.

    As in R's ``blood_cell_ratio()``, load ``wbc``
    at the same ID level, interval and bin mode, join on ``[id_var, index_var]``,
    and compute ``100 * val / wbc``. Return an empty table if ``wbc`` is
    unavailable for the source, never the raw counts. Other load errors propagate.

    With ``BinMode.RAW``, both tables retain their native ID columns. The
    concept dictionary selects the same table for both within each source.
    If the ID columns ever differed, the join would raise rather than pair
    unrelated rows.
    """
    if df is None or val_var is None or env is None:
        return df
    if val_var not in df.columns:
        return df

    # The internal loader keeps the source index name of wbc. The join below aligns it.
    from pricu.core.ts_utils import _temporary_column_names, align_join_keys
    from pricu.data.concepts import ConceptUnavailableError, _load_concept  # avoid circular import

    if interval is None:
        interval = timedelta(hours=1)

    try:
        wbc_tbl = _load_concept(
            "wbc",
            env,  # type: ignore[arg-type]
            interval=interval,
            bin_mode=bin_mode,
            id_type=_id_type_of(env, id_var, "blood_cell_ratio"),
        )
    except ConceptUnavailableError as exc:
        # A missing denominator yields an empty table with the percentage output schema.
        logger.warning("blood_cell_ratio: wbc unavailable, returning no rows: %s", exc)
        return _empty_ratio(df, val_var, unit_var)

    wbc_df = wbc_tbl.df
    # The loaded concept table names its value column after the concept.
    wbc_val = "wbc"
    if wbc_val not in wbc_df.columns:
        raise ValueError("blood_cell_ratio: the loaded wbc table has no value column")

    # Choose a denominator name unused in either table.
    other_cols = [c for c in wbc_df.columns if c != wbc_val]
    wbc_col = _temporary_column_names([*df.columns, *other_cols], "wbc")[0]
    wbc_df = wbc_df.rename({wbc_val: wbc_col})

    # Align time columns explicitly so both indexes participate even when
    # named differently. Join on IDs alone for a static wbc table.
    if id_var is None or id_var not in df.columns:
        raise ValueError("blood_cell_ratio: the id column is required to join wbc")
    wbc_idx = getattr(wbc_tbl, "index_var", None)
    if wbc_idx is not None and index_var is not None and index_var not in df.columns:
        raise ValueError(f"blood_cell_ratio: time column {index_var!r} not in data")
    wbc_df, join_on = align_join_keys(
        wbc_df, list(wbc_tbl.id_vars), wbc_idx, [id_var], index_var, [wbc_col]
    )
    wbc_df = wbc_df.unique(subset=join_on)

    df = df.join(wbc_df, on=join_on, how="left")
    df = df.with_columns(
        (100.0 * pl.col(val_var).cast(pl.Float64, strict=False) / pl.col(wbc_col)).alias(val_var)
    )
    if unit_var and unit_var in df.columns:
        df = df.with_columns(pl.lit("%").alias(unit_var))
    return df.drop(wbc_col)


# ---------------------------------------------------------------------------
# Urine rate
# ---------------------------------------------------------------------------


def urine_rate(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Calculate urine output rate (ml/hour) from cumulative amounts.

    Mirrors R's ``urine_rate()`` (ricu development version):
    Divide each patient's amount by the hours since the previous observation.
    Use one hour for zero, missing, or over-24-hour gaps to keep the rate defined
    and avoid implausibly long intervals.
    """
    if df is None or val_var is None or index_var is None or id_var is None:
        return df
    if val_var not in df.columns or index_var not in df.columns:
        return df

    max_gap_hours = 24.0

    # Sort by patient and time to compute chronological gaps.
    # Preserve input order for tied timestamps, as R's data.table does.
    df = df.sort([id_var, index_var], maintain_order=True)

    # Rename val_var → __urine to avoid collision with output
    df = df.with_columns(pl.col(val_var).cast(pl.Float64, strict=False).alias("__urine"))

    prev_us = pl.col(index_var).shift(1).over(id_var).dt.total_microseconds()
    curr_us = pl.col(index_var).dt.total_microseconds()
    tm_hours = (curr_us - prev_us) / 3_600_000_000.0

    tm_safe = (
        pl.when(tm_hours.is_null() | (tm_hours == 0) | (tm_hours > max_gap_hours))
        .then(1.0)
        .otherwise(tm_hours)
    )

    df = df.with_columns((pl.col("__urine") / tm_safe).alias(val_var))
    return df.drop("__urine")
