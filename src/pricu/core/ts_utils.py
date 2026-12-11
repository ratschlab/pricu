"""Time series utility functions: slide, merge_ranges, locf, and helpers.

Primitives of the composite-concept callbacks
(clinical scores, SOFA, sepsis, etc.).

R equivalents: ``R/utils-ts.R`` (slide, merge_ranges) and
``R/utils-misc.R`` (locf, min_or_na, max_or_na, map_vals).
"""

from __future__ import annotations

import bisect
import math
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pricu.core.tables import IdTable, TsTable


# ---------------------------------------------------------------------------
# Scalar aggregators
# ---------------------------------------------------------------------------


def locf(s: pl.Series) -> Any:
    """Return the last non-null value of *s*, ``None`` if all are null (LOCF).

    R equivalent: ``R/utils-ts.R:543-557``

    Args:
        s: Values.
    """
    if len(s) == 0:
        return None
    last = s[-1]
    if last is not None:
        return last
    non_null = s.drop_nulls()
    if len(non_null) == 0:
        return None
    return non_null[-1]


def max_or_na(s: pl.Series) -> Any:
    """Return the maximum of *s*, ``None`` (not ``-inf``) if all values are null.

    R equivalent: ``R/utils-misc.R:73``

    Args:
        s: Values.
    """
    if s.is_null().all():
        return None
    return s.max()


def min_or_na(s: pl.Series) -> Any:
    """Return the minimum of *s*, ``None`` (not ``inf``) if all values are null.

    R equivalent: ``R/utils-misc.R:69``

    Args:
        s: Values.
    """
    if s.is_null().all():
        return None
    return s.min()


def sum_na(s: pl.Series) -> Any:
    """Return the sum of the non-null values of *s*, ``None`` if all are null.

    Args:
        s: Values.
    """
    if s.is_null().all():
        return None
    return s.sum()


# ---------------------------------------------------------------------------
# map_vals — R's findInterval-based step-function scoring
# ---------------------------------------------------------------------------


def map_vals(pts: list[int | None], vals: list[float]) -> Callable[[pl.Series], pl.Series]:
    """Return a step function, as R's ``map_vals(pts, vals)``.

    A value ``x`` with ``vals[i - 1] < x <= vals[i]`` scores ``pts[i]``, the
    first and last bins being unbounded; nulls stay null.

    Args:
        pts: Score of each bin, ``len(vals) + 1`` values.
        vals: Bin boundaries, ascending.

    Returns:
        A function from a Series to its ``Int32`` scores.
    """
    assert len(pts) == len(vals) + 1

    def _scorer(x: pl.Series) -> pl.Series:
        def score_in_python() -> pl.Series:
            # Keep bisect's behavior for unusual inputs and comparisons that
            # would lose precision when Polars coerces integers to floats.
            result = [None if v is None else pts[bisect.bisect_left(vals, v)] for v in x.to_list()]
            return pl.Series(x.name, result, dtype=pl.Int32)

        numeric = x.dtype.is_integer() or x.dtype.is_float()
        safe_vals = all(
            type(v) in (int, float)
            and not (isinstance(v, float) and math.isnan(v))
            and (not isinstance(v, int) or abs(v) <= 2**53)
            for v in vals
        )
        safe_pts = all(p is None or type(p) is int and -(2**31) <= p < 2**31 for p in pts)
        ordered = safe_vals and all(
            left <= right for left, right in zip(vals, vals[1:], strict=False)
        )
        if not (numeric and ordered and safe_pts and len(pts) == len(vals) + 1):
            return score_in_python()

        # Float64 represents all integers through 2**53 exactly. Outside that
        # range Python's int/float comparisons can differ from a Polars cast.
        if x.dtype.is_integer():
            minimum, maximum = x.min(), x.max()
            if (isinstance(minimum, (int, float)) and minimum < -(2**53)) or (
                isinstance(maximum, (int, float)) and maximum > 2**53
            ):
                return score_in_python()

        value = pl.col(x.name).cast(pl.Float64)
        score = pl.lit(pts[-1], dtype=pl.Int32)
        for index in range(len(vals) - 1, -1, -1):
            score = (
                pl.when(value <= vals[index])
                .then(pl.lit(pts[index], dtype=pl.Int32))
                .otherwise(score)
            )
        score = pl.when(value.is_nan()).then(pl.lit(pts[0], dtype=pl.Int32)).otherwise(score)
        score = pl.when(pl.col(x.name).is_null()).then(None).otherwise(score)
        return x.to_frame().select(score.alias(x.name)).to_series()

    return _scorer


# ---------------------------------------------------------------------------
# replace_na_fill — forward/backward fill with step limit
# ---------------------------------------------------------------------------


def replace_na_fill(
    s: pl.Series,
    fill_type: str = "locf",
    max_n: int | float = float("inf"),
) -> pl.Series:
    """Forward or backward fill with optional step limit.

    Like ricu's ``replace_na`` with ``type`` ``"locf"`` or ``"nocb"``, plus a step limit.

    Args:
        s: Input series.
        fill_type: "locf" for forward fill, "nocb" for backward fill.
        max_n: Maximum number of consecutive nulls to fill.

    Returns:
        Filled series.
    """
    if max_n == float("inf"):
        if fill_type == "locf":
            return s.forward_fill()
        else:
            return s.backward_fill()

    max_n_int = int(max_n)
    values = s.to_list()
    n = len(values)

    if fill_type == "locf":
        result = list(values)
        count = 0
        last_val = None
        for i in range(n):
            if result[i] is not None:
                last_val = result[i]
                count = 0
            else:
                count += 1
                if last_val is not None and count <= max_n_int:
                    result[i] = last_val
    else:  # nocb
        result = list(values)
        count = 0
        next_val = None
        for i in range(n - 1, -1, -1):
            if result[i] is not None:
                next_val = result[i]
                count = 0
            else:
                count += 1
                if next_val is not None and count <= max_n_int:
                    result[i] = next_val

    return pl.Series(s.name, result, dtype=s.dtype)


# ---------------------------------------------------------------------------
# Temporary columns
# ---------------------------------------------------------------------------


def _temporary_column_names(existing: list[str], *bases: str) -> list[str]:
    """Choose distinct helper names without replacing any input column."""
    used = set(existing)
    names = []
    for base in bases:
        name = base
        suffix = 1
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        used.add(name)
        names.append(name)
    return names


# ---------------------------------------------------------------------------
# Join keys
# ---------------------------------------------------------------------------


def check_join_keys(
    right_id_vars: list[str],
    right_index_var: str | None,
    left_id_vars: list[str],
    left_index_var: str | None,
) -> list[str]:
    """Return the join keys for an auxiliary table, or raise if none can be formed.

    The keys are every id column and, for a time-series auxiliary table, the
    time column; they never shrink to the ids alone for a time series.  An
    auxiliary table without a time column (static data) is joined on the ids
    only.  The check depends on the table metadata alone, not on the values.

    Raises:
        ValueError: If the id columns differ, or if a time series would have to
            be joined to a table without a time column.
    """
    if sorted(right_id_vars) != sorted(left_id_vars):
        raise ValueError(
            f"cannot align join keys: id columns {right_id_vars} do not match {left_id_vars}"
        )
    keys = list(left_id_vars)
    if right_index_var is None:
        return keys
    if left_index_var is None:
        raise ValueError(
            f"cannot align join keys: time column {right_index_var!r} has no counterpart "
            "in a table without a time column"
        )
    return [*keys, left_index_var]


def align_join_keys(
    right: pl.DataFrame,
    right_id_vars: list[str],
    right_index_var: str | None,
    left_id_vars: list[str],
    left_index_var: str | None,
    keep: list[str],
) -> tuple[pl.DataFrame, list[str]]:
    """Make an auxiliary table joinable to a main table on id and time.

    The auxiliary table is reduced to its key columns plus *keep* first, so an
    unrelated column cannot collide with the renamed time column.  Its time
    column is then renamed to the main table's name.  See
    :func:`check_join_keys` for the keys and the errors raised; for a time series
    a *keep* column named like the main table's time column also raises.
    """
    keys = check_join_keys(right_id_vars, right_index_var, left_id_vars, left_index_var)
    if right_index_var is None:
        return right.select([*right_id_vars, *keep]), keys
    if left_index_var in keep:
        raise ValueError(f"cannot align join keys: value column {left_index_var!r} is a key name")
    right = right.select([*right_id_vars, right_index_var, *keep])
    if right_index_var != left_index_var:
        right = right.rename({right_index_var: str(left_index_var)})
    return right, keys


# ---------------------------------------------------------------------------
# slide — time-based rolling window aggregation
# ---------------------------------------------------------------------------


def slide(
    x: TsTable | IdTable,
    agg_map: Mapping[str, Callable[[pl.Series], Any]],
    before: timedelta,
    after: timedelta = timedelta(0),
    *,
    full_window: bool = False,
    left_closed: bool = True,
    right_closed: bool = True,
) -> TsTable | IdTable:
    """Aggregate each row's window ``[time - before, time + after]`` per id.

    R equivalent: ``R/utils-ts.R:319-357`` (slide → hopper).

    Args:
        x: Time series (a :class:`~pricu.TsTable`).
        agg_map: Column name to aggregation function (Series → scalar).
        before: Window start before each row's time.
        after: Window end after each row's time.
        full_window: Return null where the window extends beyond the id's
            first or last time.
        left_closed: Include the window start.
        right_closed: Include the window end.

    Returns:
        *x*, sorted, with the *agg_map* columns replaced by the aggregates.
    """
    from pricu.core.tables import TsTable

    if len(x) == 0:
        return x

    # slide is a time-series operation: the body accesses index_var/interval,
    # which only exist on TsTable. The assert states that and narrows the type.
    assert isinstance(x, TsTable), "slide requires a TsTable input"

    id_vars = x.id_vars
    idx_var = x.index_var

    # Sort by id + index for correctness
    df = x.df.sort(id_vars + [idx_var])

    # --- Fast path: pure locf (last non-null value in [t - before, t]) ---
    # Used by gcs and the sirs/qsofa/news/mews scores. Replicates the slow
    # path below exactly, but via forward_fill + staleness mask instead of a
    # Python loop with one window per row. Identity (not name) check so a
    # user-supplied function that merely happens to be called "locf" is never
    # misrouted.
    if (
        after == timedelta(0)
        and right_closed
        and not full_window
        and agg_map
        and all(fn is locf for fn in agg_map.values())
    ):
        return TsTable(
            _slide_locf(df, id_vars, idx_var, list(agg_map), before, left_closed),
            id_vars=x.id_vars,
            index_var=x.index_var,
            interval=x.interval,
            bin_mode=x.bin_mode,
            units=x._copy_units(),
            validate=False,
        )

    # --- Fast path: use Polars rolling for standard aggregations ---
    # This is much faster than the Python-loop fallback.
    if after == timedelta(0) and left_closed and right_closed and not full_window:
        result_df = _slide_fast(df, id_vars, idx_var, agg_map, before)
        if result_df is not None:
            return TsTable(
                result_df,
                id_vars=x.id_vars,
                index_var=x.index_var,
                interval=x.interval,
                bin_mode=x.bin_mode,
                units=x._copy_units(),
                validate=False,
            )

    # Also try fast path for left_closed=False (shift by 1 interval)
    if after == timedelta(0) and not left_closed and right_closed and not full_window:
        # left_closed=False means window is (t-before, t].
        # Polars rolling uses closed="right" for (start, end].
        result_df = _slide_fast(df, id_vars, idx_var, agg_map, before, closed="right")
        if result_df is not None:
            return TsTable(
                result_df,
                id_vars=x.id_vars,
                index_var=x.index_var,
                interval=x.interval,
                bin_mode=x.bin_mode,
                units=x._copy_units(),
                validate=False,
            )

    # --- Slow path: per-row Python loop with bisect ---
    before_us = int(before.total_seconds() * 1_000_000)
    after_us = int(after.total_seconds() * 1_000_000)

    result_cols: dict[str, list[Any]] = {col: [] for col in agg_map}
    other_cols: dict[str, list[Any]] = {col: [] for col in df.columns if col not in agg_map}

    for _group_key, group_df in df.group_by(id_vars, maintain_order=True):
        group_df = group_df.sort(idx_var)
        n = len(group_df)

        times_us = group_df[idx_var].dt.total_microseconds().to_list()

        if full_window:
            grp_min = times_us[0]
            grp_max = times_us[-1]

        col_series: dict[str, pl.Series] = {}
        for col in agg_map:
            if col in group_df.columns:
                col_series[col] = group_df[col]
            else:
                col_series[col] = pl.Series(col, [None] * n)

        for col in other_cols:
            other_cols[col].extend(group_df[col].to_list())

        for i in range(n):
            t = times_us[i]
            lo = t - before_us
            hi = t + after_us

            if full_window and (lo < grp_min or hi > grp_max):
                for col in agg_map:
                    result_cols[col].append(None)
                continue

            if left_closed:
                start_idx = bisect.bisect_left(times_us, lo)
            else:
                start_idx = bisect.bisect_right(times_us, lo)

            if right_closed:
                end_idx = bisect.bisect_right(times_us, hi)
            else:
                end_idx = bisect.bisect_left(times_us, hi)

            for col, agg_fn in agg_map.items():
                window_s = col_series[col].slice(start_idx, end_idx - start_idx)
                result_cols[col].append(agg_fn(window_s))

    new_series = []
    for col in df.columns:
        if col in agg_map:
            orig_dtype = df[col].dtype
            new_series.append(pl.Series(col, result_cols[col], dtype=orig_dtype))
        else:
            new_series.append(pl.Series(col, other_cols[col], dtype=df[col].dtype))

    result_df = pl.DataFrame(new_series)

    return TsTable(
        result_df,
        id_vars=x.id_vars,
        index_var=x.index_var,
        interval=x.interval,
        bin_mode=x.bin_mode,
        units=x._copy_units(),
        validate=False,
    )


def _slide_locf(
    df: pl.DataFrame,
    id_vars: list[str],
    idx_var: str,
    cols: list[str],
    before: timedelta,
    left_closed: bool,
) -> pl.DataFrame:
    """Vectorised ``slide(locf, before, after=0, right_closed=True)``.

    For each row the result is the last non-null value whose time lies in
    ``[t - before, t]`` (``(t - before, t]`` if not *left_closed*) within the
    id group. Rows sharing ``(id, t)`` all see the window ending at the last
    row of that tie group, exactly like the ``bisect_right`` slow path.

    Method: forward-fill each column (and, alongside it, the time at which the
    filled value was observed) within the id group, let every row of a tie
    group take the state of the tie group's last row, then blank the value if
    the observation time is older than the window start.

    *df* must be sorted by ``id_vars + [idx_var]``. Columns of *cols* that are
    not in *df* are ignored, like in the slow path.
    """
    cols = [c for c in cols if c in df.columns]
    before_us = int(before.total_seconds() * 1_000_000)
    t_us = pl.col(idx_var).dt.total_microseconds()
    keys = id_vars + [idx_var]
    names = _temporary_column_names(
        df.columns,
        *[f"__lt_{c}" for c in cols],
        *[f"__lv_{c}" for c in cols],
    )
    last_times = dict(zip(cols, names[: len(cols)], strict=True))
    last_values = dict(zip(cols, names[len(cols) :], strict=True))
    work = df.with_columns(
        [
            pl.when(pl.col(c).is_not_null())
            .then(t_us)
            .forward_fill()
            .over(id_vars)
            .alias(last_times[c])
            for c in cols
        ]
        + [pl.col(c).forward_fill().over(id_vars).alias(last_values[c]) for c in cols]
    ).with_columns(
        [pl.col(last_times[c]).last().over(keys) for c in cols]
        + [pl.col(last_values[c]).last().over(keys) for c in cols]
    )
    lo = t_us - before_us
    out = []
    for c in cols:
        in_win = pl.col(last_times[c]) >= lo if left_closed else pl.col(last_times[c]) > lo
        out.append(pl.when(in_win).then(pl.col(last_values[c])).cast(df.schema[c]).alias(c))
    return work.with_columns(out).select(df.columns)


def _slide_fast(
    df: pl.DataFrame,
    id_vars: list[str],
    idx_var: str,
    agg_map: Mapping[str, Callable[[pl.Series], Any]],
    before: timedelta,
    closed: Literal["left", "right", "both", "none"] = "both",
) -> pl.DataFrame | None:
    """Try to use Polars rolling for standard aggregations.

    Returns None if the aggregation functions aren't recognized (falls back
    to slow path).
    """
    # Polars rolling_*_by requires Int64/Datetime index, not Duration.
    # Convert to Int64 microseconds, do rolling, then restore.
    idx_is_duration = df[idx_var].dtype == pl.Duration
    window_size: str | timedelta
    if idx_is_duration:
        df = df.with_columns(pl.col(idx_var).dt.total_microseconds().alias("__idx_i64__"))
        roll_idx = "__idx_i64__"
        # For Int64 index, window_size must be an integer string
        window_size = f"{int(before.total_seconds() * 1_000_000)}i"
    else:
        roll_idx = idx_var
        window_size = before

    # Map Python agg functions to Polars rolling expressions
    rolling_exprs = []
    for col, fn in agg_map.items():
        if col not in df.columns:
            continue
        # Dispatch on identity: a caller's function may share a built-in's name.
        if fn is max_or_na:
            rolling_exprs.append(
                pl.col(col)
                .rolling_max_by(roll_idx, window_size=window_size, closed=closed)
                .over(id_vars)
            )
        elif fn is min_or_na:
            rolling_exprs.append(
                pl.col(col)
                .rolling_min_by(roll_idx, window_size=window_size, closed=closed)
                .over(id_vars)
            )
        elif fn is sum_na:
            rolling_exprs.append(
                pl.col(col)
                .rolling_sum_by(roll_idx, window_size=window_size, closed=closed)
                .over(id_vars)
            )
        else:
            return None  # Not supported via rolling (e.g. locf) or unknown: fall back

    if not rolling_exprs:
        return None

    result = df.with_columns(rolling_exprs)
    if idx_is_duration:
        result = result.drop("__idx_i64__")
    return result


# ---------------------------------------------------------------------------
# merge_ranges — merge overlapping/adjacent time intervals
# ---------------------------------------------------------------------------


def merge_ranges(
    df: pl.DataFrame,
    id_vars: list[str],
    lwr_var: str,
    upr_var: str,
    max_gap: timedelta = timedelta(0),
) -> pl.DataFrame:
    """Merge each group's intervals that overlap or are at most *max_gap* apart.

    R equivalent: ``R/utils-ts.R:559-593`` (merge_ranges).

    Args:
        df: Intervals.
        id_vars: Grouping columns.
        lwr_var: Interval start column (``Duration``).
        upr_var: Interval end column (``Duration``).
        max_gap: Largest gap between intervals that are merged.

    Returns:
        The *id_vars*, *lwr_var* and *upr_var* (``Duration("us")``) columns,
        one row per merged interval, groups in order of first appearance and
        intervals ascending. Empty input is returned as is.
    """
    if df.height == 0:
        return df

    # Same float -> int truncation as the per-group loop, for both paths.
    max_gap_us = int(max_gap.total_seconds() * 1_000_000)

    if _can_merge_vectorised(df, lwr_var, upr_var):
        return _merge_ranges_vec(df, id_vars, lwr_var, upr_var, max_gap_us)
    return _merge_ranges_loop(df, id_vars, lwr_var, upr_var, max_gap_us)


def _can_merge_vectorised(df: pl.DataFrame, lwr_var: str, upr_var: str) -> bool:
    """True if the gaps-and-islands formulation is exactly equivalent to the loop.

    That requires ``upr >= lwr`` for every interval (otherwise a run's running
    maximum can be smaller than the maximum over all previous rows) and no
    nulls. Everything else (including inputs the loop rejects, such as nulls or
    non-Duration columns) is left to the loop.
    """
    schema = df.schema
    if schema[lwr_var].base_type() != pl.Duration or schema[upr_var].base_type() != pl.Duration:
        return False
    lwr, upr = pl.col(lwr_var), pl.col(upr_var)
    unsafe = df.select((lwr.is_null() | upr.is_null() | (upr < lwr)).any()).item()
    return not unsafe


def _merge_ranges_vec(
    df: pl.DataFrame,
    id_vars: list[str],
    lwr_var: str,
    upr_var: str,
    max_gap_us: int,
) -> pl.DataFrame:
    """Vectorised gaps-and-islands merge (requires ``upr >= lwr``, no nulls).

    Within an id group, sorted by ``(lwr, upr)``, a new run starts exactly when
    ``lwr > max(upr of all previous rows) + max_gap``. With ``upr >= lwr`` the
    maximum over *all* previous rows equals the running maximum of the current
    run whenever that comparison matters, so this is the same cut as the loop's
    ``lwr[j] <= cur_upr + gap`` test, for any sign of the gap.
    """
    gap = pl.duration(microseconds=max_gap_us, time_unit="us")
    row_col, group_col, run_col = _temporary_column_names(
        df.columns, "__row__", "__grp__", "__run__"
    )
    work = (
        # Both columns go to us first: Polars evaluates Duration arithmetic in the
        # coarser unit, which would truncate a sub-unit (negative) gap on ms columns.
        df.select(
            id_vars
            + [pl.col(lwr_var).cast(pl.Duration("us")), pl.col(upr_var).cast(pl.Duration("us"))]
        )
        .with_columns(pl.int_range(pl.len()).alias(row_col))
        # groups are emitted in order of first appearance, like group_by(maintain_order=True)
        .with_columns(pl.col(row_col).min().over(id_vars).alias(group_col))
        .sort([group_col, lwr_var, upr_var])
    )
    prev_upr = pl.col(upr_var).cum_max().shift(1).over(group_col)
    work = work.with_columns(
        (prev_upr.is_null() | (pl.col(lwr_var) > prev_upr + gap)).cum_sum().alias(run_col)
    )
    merged = work.group_by(run_col, maintain_order=True).agg(
        [pl.col(c).first() for c in id_vars] + [pl.col(lwr_var).first(), pl.col(upr_var).max()]
    )
    return merged.select(id_vars + [lwr_var, upr_var])


def _merge_ranges_loop(
    df: pl.DataFrame,
    id_vars: list[str],
    lwr_var: str,
    upr_var: str,
    max_gap_us: int,
) -> pl.DataFrame:
    """Per-group sweep: the general implementation, used when the vectorised
    formulation does not apply (see :func:`_can_merge_vectorised`)."""
    result_parts = []

    for _group_key, group_df in df.group_by(id_vars, maintain_order=True):
        group_df = group_df.sort([lwr_var, upr_var])

        lwrs = group_df[lwr_var].dt.total_microseconds().to_list()
        uprs = group_df[upr_var].dt.total_microseconds().to_list()

        id_row = {col: group_df[col][0] for col in id_vars}

        merged_lwrs: list[int] = []
        merged_uprs: list[int] = []

        n = len(lwrs)
        if n == 0:
            continue

        cur_lwr = lwrs[0]
        cur_upr = uprs[0]

        for j in range(1, n):
            if lwrs[j] <= cur_upr + max_gap_us:
                cur_upr = max(cur_upr, uprs[j])
            else:
                merged_lwrs.append(cur_lwr)
                merged_uprs.append(cur_upr)
                cur_lwr = lwrs[j]
                cur_upr = uprs[j]

        merged_lwrs.append(cur_lwr)
        merged_uprs.append(cur_upr)

        m = len(merged_lwrs)
        part_data: dict[str, Any] = {}
        for col in id_vars:
            part_data[col] = [id_row[col]] * m
        part_data[lwr_var] = [timedelta(microseconds=v) for v in merged_lwrs]
        part_data[upr_var] = [timedelta(microseconds=v) for v in merged_uprs]

        part_df = pl.DataFrame(part_data)
        part_df = part_df.with_columns(
            pl.col(lwr_var).cast(pl.Duration("us")),
            pl.col(upr_var).cast(pl.Duration("us")),
        )
        result_parts.append(part_df)

    if not result_parts:
        return df.head(0).select(id_vars + [lwr_var, upr_var])

    # The per-group frames are built from Python scalars, whose dtypes are
    # inferred (e.g. Int32 -> Int64). Restore the caller's id dtypes so both
    # paths agree.
    return pl.concat(result_parts).cast({c: df.schema[c] for c in id_vars})
