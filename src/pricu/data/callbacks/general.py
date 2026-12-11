"""Generic transforms, callback factories, expand helpers, and cross-dataset callbacks.

These are reusable across all data sources (eICU, MIMIC, MIIV, etc.).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import timedelta
from typing import Any, cast

import polars as pl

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

# Callbacks accept a DataFrame or typed table (or None for fun_itm) plus
# all item fields via keyword arguments (val_var, unit_var, stop_var, …).
# Return type is Any because callbacks may return pl.DataFrame, typed
# tables (TsTable, IdTable, WinTable), or None.
CallbackFn = Callable[..., Any]


# ---------------------------------------------------------------------------
# Series-level transform functions  (Series → Series)
# ---------------------------------------------------------------------------


def fahr_to_cels(s: pl.Series) -> pl.Series:
    return (s - 32) * 5 / 9


def as_numeric(s: pl.Series) -> pl.Series:
    # Strip whitespace before casting to match R's as.numeric() which
    # ignores leading/trailing whitespace (e.g. "36 " → 36.0).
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


def clip_upper_and_drop_zeros(val: float) -> Callable[[pl.Series], pl.Series]:
    """Set zeros to null, then clip to upper bound *val*."""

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


# ---------------------------------------------------------------------------
# Callback factories  (return (df, val_var, unit_var, **kwargs) → df)
# ---------------------------------------------------------------------------


def transform_fun(fun: Callable[[pl.Series], pl.Series], *args: object) -> CallbackFn:
    """Apply *fun* to the val_var column."""

    def _cb(
        df: pl.DataFrame | None, val_var: str | None = None, **kwargs: object
    ) -> pl.DataFrame | None:
        if df is None:
            return df
        if val_var is None or val_var not in df.columns:
            return df
        return df.with_columns(fun(df[val_var], *args).alias(val_var))

    return _cb


def convert_unit(
    fun: Callable[[pl.Series], pl.Series] | list,
    new: str | list,
    rgx: str | list | None = None,
    ignore_case: bool = True,
) -> CallbackFn:
    """Conditionally convert values and set unit.

    If *rgx* is ``None`` or ``""``, apply *fun* to ALL rows and set
    *unit_var* to *new*.  Otherwise only touch rows whose *unit_var*
    matches *rgx*.

    Vectorized form: when *fun*/*new*/*rgx* are lists (R's ``c(...)``),
    apply each (fun[i], new[i], rgx[i]) tuple sequentially. Matches R's
    ``convert_unit`` (callback-itm.R:406-453).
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
    """Map values from column *var* into val_var column.

    *map_dict* keys are matched against the column specified by *var*
    (the column whose name equals the kwarg for *var*).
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
        # The column to look up is named by the kwarg *var*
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


def combine_callbacks(*funs: CallbackFn) -> CallbackFn:
    """Chain several callback functions sequentially.

    When a step returns a typed table (``TsTable``, ``WinTable``), its
    metadata (``index_var``) is injected into *kwargs* for subsequent
    steps.  If a step returns a bare ``DataFrame``, it is re-wrapped
    using the previous step's metadata so downstream callbacks still
    receive a typed table.  This mirrors R where the typed ``ts_tbl``
    carries metadata implicitly and downstream callbacks extract it
    via ``index_var(x)``.
    """
    from pricu.core.tables import IdTable, TsTable, WinTable, wrap_callback_result

    def _cb(
        x: pl.DataFrame | IdTable | TsTable | WinTable | None, **kwargs: object
    ) -> pl.DataFrame | IdTable | TsTable | WinTable | None:
        for fn in funs:
            result: Any = fn(x, **kwargs)
            # Re-wrap bare DataFrame results using previous typed table's metadata
            if isinstance(x, (IdTable, TsTable, WinTable)) and isinstance(result, pl.DataFrame):
                result = wrap_callback_result(result, x)
            # Propagate typed-table metadata into kwargs for subsequent steps
            if isinstance(result, (TsTable, WinTable)):
                kwargs = {**kwargs, "index_var": result.index_var}
            x = result
        return x

    return _cb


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
    """Expand each row into multiple rows at regular time steps.

    Like R's ``expand()`` function.  Generates rows at *index_var*,
    *index_var+step*, …, *end_var* (inclusive) for each source row.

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
    # Unwrap typed tables — this helper operates on raw polars DataFrames.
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

    # Add row index + helpers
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

    # Explode: 0 … n_steps per row
    steps = (
        df.select(["__row", "__start", "__n"])
        .with_columns(pl.int_ranges(0, pl.col("__n") + 1).alias("__s"))
        .drop("__n")
        .explode("__s")
    )

    # Join back (drop helpers + end_var from the main df side)
    main_cols = [c for c in df.columns if c not in {"__start", "__n"}]
    result = steps.join(df.select(main_cols), on="__row", how="left")

    # Set new index_var
    result = result.with_columns(
        (pl.col("__start") + pl.col("__s") * step_us).cast(pl.Duration("us")).alias(index_var)
    )

    # Drop helpers and end_var
    to_drop = ["__row", "__s", "__start", end_var]
    result = result.drop([c for c in to_drop if c in result.columns])

    # Select keep_cols in order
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
    """
    interval_us = int(interval.total_seconds() * 1_000_000)
    overhang_us = int(overhang.total_seconds() * 1_000_000)
    max_len_us = int(max_len.total_seconds() * 1_000_000)

    df = df.sort(id_vars + [index_var], maintain_order=True)

    # diff to next within group: shift(-1) - current, last row = overhang
    next_us = pl.col(index_var).shift(-1).over(id_vars).dt.total_microseconds()
    curr_us = pl.col(index_var).dt.total_microseconds()
    diff_us = (next_us - curr_us).fill_null(overhang_us)

    # Clamp diff to [0, max_len] then subtract interval
    # R: idx + pmin(pmax(diff, 0), max_len) - interval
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
    """Assign group IDs based on time gaps between consecutive measurements.

    A new group starts where the gap to the previous measurement exceeds
    *max_gap*.  Equivalent to R's ``group_measurements()``.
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
    """Compute duration: max(max_var) - min(min_var) per group.

    Mirrors R's ``calc_dur()``:  groups by *id_vars* + *grp_var*,
    assigns min(min_var) → index_var, max(max_var)-min(min_var) → val_var.
    """
    if df.is_empty():
        return df.with_columns(pl.col(index_var).alias(val_var))

    by_cols = id_vars + ([grp_var] if grp_var else [])
    result = df.group_by(by_cols).agg(
        pl.col(min_var).min().alias(index_var),
        pl.col(max_var).max().alias("__max"),
    )
    result = result.with_columns((pl.col("__max") - pl.col(index_var)).alias(val_var)).drop("__max")
    return result


def _r_strsplit_format(s: str | None, sep: str = r",\s*") -> str | None:
    """Split *s* at the regex *sep* and format the parts as a string.

    A single part stays a plain string (e.g. ``"518.82"``); several parts
    become ``c("a", "b")``.
    """
    if s is None:
        return None
    import re

    # Cut at each match by hand: re.split would add the text of capture groups
    # in *sep* to the parts.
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
    """Split the strings in ``val_var`` at *sep* (a regular expression).

    A value with a single part is kept as is, one with several parts becomes
    the string ``c("a", "b")``. There is no counterpart in ricu; the callback
    serves concepts that hold several codes in one field.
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
    """Aggregate val_var with *fun* and set unit_var to *new_unit*.

    Mirrors R's ``aggregate_fun`` (callback-itm.R:262-271):
    drops unit_var, aggregates with *fun* (e.g. ``"sum"``), sets unit_var.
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

        # Aggregate by meta_vars
        meta = [c for c in [id_var, index_var] if c and c in raw.columns]
        agg_map = {"sum": pl.col(val_var).sum(), "mean": pl.col(val_var).mean()}
        agg_expr = agg_map.get(fun, pl.col(val_var).first())
        raw = raw.group_by(meta).agg(agg_expr)

        # Set unit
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
    """Filter truthy val_var rows, copy val_var into index_var, set val_var to True.

    Mirrors R's ``vent_flag()``:
    1. Filter rows where val_var is truthy (not null, not zero).
    2. Copy val_var (a Duration offset = the real event time) into index_var.
    3. Set val_var to TRUE.
    """
    if df is None or val_var is None or val_var not in df.columns:
        return df
    col = df[val_var]
    # R: filter rows where val_var is not NA and not 0.
    # For Duration columns (eICU timestamps) we can't cast to Boolean, so use
    # is_not_null + non-zero check instead.
    if col.dtype in (pl.Duration("us"), pl.Duration("ms"), pl.Duration("ns")) or str(
        col.dtype
    ).startswith("Duration"):
        zero_dur = pl.duration(microseconds=0)
        mask = pl.col(val_var).is_not_null() & (pl.col(val_var) != zero_dur)
    else:
        mask = pl.col(val_var).is_not_null() & (pl.col(val_var).cast(pl.Float64, strict=False) != 0)
    df = df.filter(mask)
    # R: set(x, j = c(index_var(x), val_var), value = list(x[[val_var]], TRUE))
    # Copy val_var (Duration offset = event timestamp) into index_var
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

    # Where stop_var is null, set to index_var (no expansion)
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
    """Load *concept_name* from *env* and merge into *df* by *id_var*.

    The concept is aggregated to the patient level (median) before merging.
    Results are cached per (source, concept, id_var, interval) since the
    patient-level aggregate is constant across items; callers may name the
    column differently, so the cache does not hold that name.
    """
    # Internal loader: source column names (not the public ``time``).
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
        # Load at the level of ``id_var`` so that the aggregate is per id of
        # that level rather than per id of the finest level.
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
        # Aggregate to id level and cache
        agg = cdf.group_by(id_var).agg(pl.col(data_cols[0]).median().alias(_AGG_COL))
        cache_put(_concept_agg_cache, cache_key, token, agg)

    return df.join(agg.rename({_AGG_COL: var_name}), on=id_var, how="left")


def _add_weight_to_df(
    df: pl.DataFrame,
    weight_var: str | None,
    env: object,
    interval: timedelta,
    id_var: str,
) -> pl.DataFrame:
    """Add patient weight to *df*.

    Mirrors R's ``add_weight()`` (callback-itm.R:551-571):
    1. If the table already has a weight column (e.g. ``patientweight``),
       keep it as a fallback.
    2. Load concept-level weight and merge by *id_var*.
    3. Prefer in-table weight; fall back to concept weight where the
       in-table value is null.
    """
    col = weight_var or "weight"
    has_existing = col in df.columns

    if has_existing:
        # Rename existing weight column temporarily, cast to numeric
        tmp = "__existing_weight"
        df = df.rename({col: tmp})
        df = df.with_columns(pl.col(tmp).cast(pl.Float64, strict=False))

    # Load concept-level weight
    df = _add_concept_to_df(df, "weight", env, interval, id_var, col)

    if has_existing:
        # Prefer in-table weight, fall back to concept weight
        df = df.with_columns(
            pl.when(pl.col(tmp).is_not_null()).then(pl.col(tmp)).otherwise(pl.col(col)).alias(col)
        ).drop(tmp)

    return df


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
    """Load *concept* from env and return as a typed table with val_var renamed.

    Used in ``fun_itm`` items to derive one concept from another.
    Mirrors R's ``fwd_concept()`` — returns the typed table so that
    ``combine_callbacks`` can propagate its metadata (``index_var``, etc.)
    to downstream callbacks.

    R's ``fwd_concept`` (callback-itm.R:1594-1606) passes
    ``aggregate = FALSE`` to ``load_concepts()``, skipping the
    concept-level aggregation step.  This preserves individual
    observations so that downstream callbacks (e.g. ``urine_rate``)
    can operate on the raw, un-aggregated data before the outer
    concept applies its own aggregation.

    The forwarded concept is loaded at the caller's id level, interval and
    bin mode (R forwards ``id_type`` and ``interval``; the bin mode is
    pricu-only), and the returned table keeps the inner table's metadata.
    Errors propagate; in particular a forwarded concept that is unavailable
    for the source raises :class:`~pricu.data.concepts.ConceptUnavailableError`,
    which the ``fun_itm`` loader turns into "item unavailable".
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
        # Internal loader: source column names (not the public ``time``).
        from pricu.data.concepts import _load_concept, _rename_value_column  # avoid circular import

        id_type = _id_type_of(env, id_var, f"fwd_concept({concept!r})")

        # Unaggregated, as in R; the outer concept aggregates afterwards.
        result_tbl = _load_concept(
            concept,
            env,  # type: ignore[arg-type]
            interval=interval or timedelta(hours=1),
            bin_mode=bin_mode,
            aggregate=False,
            id_type=id_type,
        )

        # Rename the data column to val_var.  Return the typed table (not bare
        # .df) so combine_callbacks can extract metadata for downstream
        # callbacks; windows are kept as WinTable (gcs expands ett_gcs
        # sedation windows from them).
        data_cols = result_tbl.data_vars()
        if data_cols and val_var and data_cols[0] != val_var:
            return _rename_value_column(result_tbl, data_cols[0], val_var)
        return result_tbl

    return _cb


# ---------------------------------------------------------------------------
# ICD code version filter
# ---------------------------------------------------------------------------


def miiv_icd_code_version_filter(target_version: int = 9) -> CallbackFn:
    """Filter ICD codes by version, then drop the version column.

    Ports R's ``miiv_icd_code_version_filter`` (callback-itm.R:1630-1641).
    """
    from pricu.core.tables import IdTable, TsTable, WinTable

    def _cb(
        df: object, val_var: str | None = None, version_var: str | None = None, **kwargs: object
    ) -> object:
        if df is None or version_var is None:
            return df
        raw: pl.DataFrame = df.df if isinstance(df, (IdTable, TsTable, WinTable)) else df  # type: ignore[assignment]
        if version_var not in raw.columns:
            return df
        raw = raw.filter(pl.col(version_var) == target_version)
        raw = raw.drop(version_var)
        return raw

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
    """Compute length of stay in days.

    Ports R's ``los_callback`` (callback-itm.R:1394-1423).

    LOS is ``(end - start)`` in days for both same-level and cross-level
    windows.
    """
    if env is None or id_var is None or win_type is None:
        logger.debug("los_callback: missing env/id_var/win_type, returning df")
        return df

    from pricu.data.id_windows import id_map

    src_cfg = env.config  # type: ignore[attr-defined]

    # Resolve id_type (level name) from id_var (column name)
    id_type = next(
        (name for name, cfg in src_cfg.id_cfg.items() if cfg.id == id_var),
        None,
    )
    if id_type is None:
        logger.debug("los_callback: id_var=%r not found in id_cfg", id_var)
        return df

    # Resolve win_var (column name) from win_type (level name)
    win_cfg = src_cfg.id_cfg.get(win_type)
    if win_cfg is None:
        logger.debug("los_callback: win_type=%r not in id_cfg", win_type)
        return df
    win_var = win_cfg.id

    if id_type == win_type:
        # Same level: LOS = (end - start) in days.
        #
        # R's ``los_callback`` uses ``end / 1440``, relying on the
        # ``<baseline>_start == 0`` post-condition of ``id_windows()``
        # (data-utils.R:304), which pricu's helpers also guarantee.
        # Subtracting ``start`` gives the same answer and does not depend
        # on that invariant.
        result = id_map(env, id_var, win_var, "start", "end")  # type: ignore[arg-type]
        result = result.with_columns(
            ((pl.col("end") - pl.col("start")).dt.total_microseconds() / 86_400_000_000.0).alias(
                "val_var"
            )
        ).drop(["start", "end"])
    else:
        # Cross-level: LOS = (end - start) in days
        result = id_map(env, id_var, win_var, "start", "end")  # type: ignore[arg-type]
        result = result.with_columns(
            ((pl.col("end") - pl.col("start")).dt.total_microseconds() / 86_400_000_000.0).alias(
                "val_var"
            )
        ).drop(["start", "end"])

        # Drop win_var column if different from id_var
        if win_var in result.columns and win_var != id_var:
            result = result.drop(win_var)

        # Deduplicate if win is finer than id (higher position)
        win_pos = src_cfg.id_cfg[win_type].position
        id_pos = src_cfg.id_cfg[id_type].position
        if win_pos > id_pos:
            result = result.unique()

    return result


# ---------------------------------------------------------------------------
# Blood cell ratio
# ---------------------------------------------------------------------------


def _empty_ratio(df: pl.DataFrame, val_var: str, unit_var: str | None) -> pl.DataFrame:
    """Zero rows with the columns and dtypes :func:`blood_cell_ratio` returns."""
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
    """Convert absolute blood cell count to percentage of WBC.

    Loads the ``wbc`` concept at the same interval, joins on
    ``[id_var, index_var]``, and computes ``100 * val / wbc``.

    Mirrors R's ``blood_cell_ratio()`` (callback-itm.R:573-581).  ``wbc`` is
    loaded at the table's id level and bin mode.  If ``wbc`` is unavailable
    for the source the item has no percentages: an empty table is returned
    (never the raw counts); other load errors propagate.

    With ``BinMode.RAW`` ids are not remapped, so numerator and ``wbc`` keep
    their tables' native id columns. The concept dictionary takes both from
    the same table in every source, and if they ever differed the join raises
    (id columns do not match) rather than pairing unrelated rows.
    """
    if df is None or val_var is None or env is None:
        return df
    if val_var not in df.columns:
        return df

    # Internal loader: wbc keeps its source index name, which the join below
    # aligns to the data's.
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
        # Without the denominator no percentage can be formed, and the raw
        # counts must not pass for percentages: return no rows, typed like
        # the normal output.
        logger.warning("blood_cell_ratio: wbc unavailable, returning no rows: %s", exc)
        return _empty_ratio(df, val_var, unit_var)

    wbc_df = wbc_tbl.df
    # The loaded concept table names its value column after the concept.
    wbc_val = "wbc"
    if wbc_val not in wbc_df.columns:
        raise ValueError("blood_cell_ratio: the loaded wbc table has no value column")

    # Collision-free name for the denominator, so it cannot clash with a
    # column of the data or of the wbc table.
    other_cols = [c for c in wbc_df.columns if c != wbc_val]
    wbc_col = _temporary_column_names([*df.columns, *other_cols], "wbc")[0]
    wbc_df = wbc_df.rename({wbc_val: wbc_col})

    # Join on id_var + index_var (time-series join).  The wbc time column may
    # be named differently, so align it explicitly instead of joining on the
    # shared columns, which could shrink to the id alone.  A static (id-only)
    # wbc table is the one case that joins on the ids alone.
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
    1. Compute time difference to previous observation per patient (hours).
    2. Replace 0, null, or >24h gaps with 1 (avoid division by zero / unrealistic gaps).
    3. Divide urine amount by time delta to get rate.
    """
    if df is None or val_var is None or index_var is None or id_var is None:
        return df
    if val_var not in df.columns or index_var not in df.columns:
        return df

    max_gap_hours = 24.0

    # Sort by patient and time so shift(1) references the chronologically previous row.
    # maintain_order=True preserves file ordering for rows with equal (id, time),
    # matching R's data.table which preserves input order within groups.
    df = df.sort([id_var, index_var], maintain_order=True)

    # Rename val_var → __urine to avoid collision with output
    df = df.with_columns(pl.col(val_var).cast(pl.Float64, strict=False).alias("__urine"))

    # Time diff in hours: (current - previous) per patient
    prev_us = pl.col(index_var).shift(1).over(id_var).dt.total_microseconds()
    curr_us = pl.col(index_var).dt.total_microseconds()
    tm_hours = (curr_us - prev_us) / 3_600_000_000.0

    # Replace 0 → 1, null → 1, > max_gap → 1
    tm_safe = (
        pl.when(tm_hours.is_null() | (tm_hours == 0) | (tm_hours > max_gap_hours))
        .then(1.0)
        .otherwise(tm_hours)
    )

    df = df.with_columns((pl.col("__urine") / tm_safe).alias(val_var))
    return df.drop("__urine")
