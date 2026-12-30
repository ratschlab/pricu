"""Circulation concept callbacks: vasopressors, circulatory failure and lactate."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _rebuild
from pricu.data.callbacks.concept_callbacks._common import collect_dots
from pricu.data.callbacks.concept_callbacks.treatment import _boolean_or_callback
from pricu.data.callbacks.general import _expand_df

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable


def norepi_equiv(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """Convert the rates of five drugs to norepinephrine equivalents and add them up.

    A drug has one row per id and time step, so the sum only goes over the drugs. One without
    a rate in a step does not count there. A step without any rate stays missing. Drugs that
    follow each other within a step are added up as well.

    Uses factors ``1/c(1, 1, 150, 0.4, 10)`` from R's ``callback-cncpt.R``, which takes
    the median of the drugs.
    """
    from pricu.core.tables import TsTable

    cnc = ["epi_rate", "norepi_rate", "dopa_rate", "adh_rate", "phn_rate"]
    factors = [1.0, 1.0, 1.0 / 150.0, 1.0 / 0.4, 1.0 / 10.0]

    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    parts: list[pl.DataFrame] = []
    proto = None
    for name, factor in zip(cnc, factors, strict=True):
        tbl = tables[name]
        if len(tbl) == 0:
            continue
        if proto is None:
            proto = tbl
        # Multiply by factor and rename to norepi_equiv
        df = tbl.df.with_columns((pl.col(name) * factor).alias("norepi_equiv")).drop(name)
        # The time column keeps its name from the source table, which can differ between drugs
        if isinstance(tbl, TsTable) and isinstance(proto, TsTable):
            df = df.rename({tbl.index_var: proto.index_var})
        parts.append(df)

    if not parts:
        # All empty — return first table renamed
        tbl = tables[cnc[0]]
        return tbl.rename({cnc[0]: "norepi_equiv"})

    assert proto is not None
    concat_df = pl.concat(parts, how="diagonal_relaxed")

    rate = pl.col("norepi_equiv").fill_nan(None)
    # The sum of missing values alone would be 0
    total = pl.when(rate.count() > 0).then(rate.sum())
    agg_df = concat_df.group_by(proto.meta_vars(), maintain_order=True).agg(total)
    return _rebuild(proto, agg_df)


def vaso_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Vasopressor indicator: ``True`` in every time step in which one of the drugs runs.

    An administration runs from its start until start plus duration, both included, as in
    R's ``expand()``. Drugs that start in the same step share a row, where the longest
    duration covers the shorter ones. The durations are minutes.

    R's ``callback-cncpt.R`` passes the duration to ``expand()`` as the end.
    """
    cnc = ["dopa_dur", "norepi_dur", "dobu_dur", "epi_dur"]
    res = collect_dots(cnc, sub_tables, merge=True)

    idx = res.index_var
    longest = (pl.max_horizontal(cnc) * 60_000_000).cast(pl.Duration("us"))
    # Not WinTable.expand(): it moves an end before time zero to zero.
    hours = _expand_df(
        res.df.with_columns((pl.col(idx) + longest).alias("__end__")),
        res.id_vars,
        idx,
        "__end__",
        int(res.interval.total_seconds() * 1_000_000),
    )
    hours = hours.unique(maintain_order=True)
    return _rebuild(res, hours.with_columns(pl.lit(True).alias("vaso_ind")))


def vaso60(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    max_gap: timedelta = timedelta(minutes=5),
) -> TsTable | IdTable:
    """Keep vasopressor rates within administration windows of at least one hour.

    Use the ``_dur`` sub-concepts to compute end times and merge windows with
    ``merge_ranges(max_gap)`` before applying the length threshold. Join
    ``_rate`` rows within those windows and aggregate by maximum at the
    requested interval, as in R's ``callback-cncpt.R``.

    The durations may have shorter time steps than the rate, so that the length of an
    administration does not depend on the steps of the rate. The windows are then widened to
    whole steps of the rate, which keeps it where a drug runs for only a part of a step.
    """
    from pricu.core.tables import TsTable, _snap_duration_expr
    from pricu.core.ts_utils import merge_ranges as _merge_ranges

    # Identify rate and duration sub-concepts by suffix, as ricu does.
    rate_names = [k for k in sub_tables if k.endswith("_rate")]
    dur_names = [k for k in sub_tables if k.endswith("_dur")]

    if not rate_names or not dur_names:
        # Fallback: return empty
        first_tbl = next(iter(sub_tables.values()))
        new_df = first_tbl.df.head(0)
        # Determine output name from rate names
        for rn in rate_names:
            out_name = rn.replace("_rate", "60")
            break
        else:
            out_name = "vaso60"
        new_df = new_df.select(first_tbl.meta_vars()).with_columns(
            pl.lit(None, dtype=pl.Float64).alias(out_name)
        )
        return _rebuild(first_tbl, new_df)

    # Check for empty sub-concepts
    rate_tbl = sub_tables[rate_names[0]]
    dur_tbl = sub_tables[dur_names[0]]

    # Determine output column name
    out_name = rate_names[0].replace("_rate", "60")

    final_int = interval

    if len(rate_tbl) == 0 or len(dur_tbl) == 0:
        # Return empty result
        new_df = rate_tbl.df.head(0).select(rate_tbl.meta_vars())
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias(out_name))
        if isinstance(rate_tbl, TsTable) and final_int is not None:
            result = TsTable(
                new_df,
                id_vars=rate_tbl.id_vars,
                index_var=rate_tbl.index_var,
                interval=final_int,
                bin_mode=rate_tbl.bin_mode,
                validate=False,
            )
            return result
        return _rebuild(rate_tbl, new_df)

    if not isinstance(rate_tbl, TsTable) or not isinstance(dur_tbl, TsTable):
        # Fallback
        return rate_tbl.head(0)

    if final_int is None:
        final_int = rate_tbl.interval

    def _empty_result() -> TsTable:
        # Use the caller's interval for empty results so extract_ts builds the
        # requested grid. _rebuild would keep the rate sub-concept's interval.
        new_df = rate_tbl.df.head(0).select(rate_tbl.meta_vars())
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias(out_name))
        return TsTable(
            new_df,
            id_vars=rate_tbl.id_vars,
            index_var=rate_tbl.index_var,
            interval=final_int,
            bin_mode=rate_tbl.bin_mode,
            validate=False,
        )

    id_vars = dur_tbl.id_vars
    idx_var = dur_tbl.index_var
    dur_col = [c for c in dur_tbl.columns if c not in dur_tbl.meta_vars()][0]

    # Step 1: Filter dur > 0 and compute end time (index + dur)
    dur_df = dur_tbl.df.filter(pl.col(dur_col).gt(0))
    if dur_df.height == 0:
        return _empty_result()

    # End time = index + dur. Add Duration values directly. The concept pipeline
    # can turn durations into Float64 minutes, so convert those first.
    dur_dtype = dur_df[dur_col].dtype
    if dur_dtype == pl.Duration or str(dur_dtype).startswith("Duration"):
        dur_df = dur_df.with_columns((pl.col(idx_var) + pl.col(dur_col)).alias("__end_time__"))
    else:
        # Float64 in minutes → microseconds
        dur_df = dur_df.with_columns(
            (pl.col(idx_var) + (pl.col(dur_col) * 60_000_000).cast(pl.Duration("us"))).alias(
                "__end_time__"
            )
        )

    # Step 2: merge_ranges(max_gap)
    merged_dur = _merge_ranges(
        dur_df.select(id_vars + [idx_var, "__end_time__"]),
        id_vars=id_vars,
        lwr_var=idx_var,
        upr_var="__end_time__",
        max_gap=max_gap,
    )

    # Filter ≥1h
    h1 = pl.duration(hours=1)
    merged_dur = merged_dur.filter((pl.col("__end_time__") - pl.col(idx_var)) >= h1)

    if merged_dur.height == 0:
        return _empty_result()

    # Step 3: widen to the time steps of the rate
    if dur_tbl.interval != rate_tbl.interval:
        step_us = int(rate_tbl.interval.total_seconds() * 1_000_000)
        merged_dur = merged_dur.with_columns(
            pl.min_horizontal(idx_var, _snap_duration_expr(idx_var, step_us, rate_tbl.bin_mode)),
            pl.max_horizontal(
                "__end_time__", _snap_duration_expr("__end_time__", step_us, rate_tbl.bin_mode)
            ),
        )

    # Step 4: match rate times to the merged windows, including both endpoints.
    rate_col = [c for c in rate_tbl.columns if c not in rate_tbl.meta_vars()][0]
    rate_df = rate_tbl.df
    rate_idx = rate_tbl.index_var

    # Cross join per ID and filter
    result_parts = []
    for _gkey, rate_group in rate_df.group_by(id_vars, maintain_order=True):
        id_filter = [pl.col(c) == rate_group[c][0] for c in id_vars]
        dur_group = merged_dur.filter(pl.all_horizontal(id_filter))
        if dur_group.height == 0:
            continue

        # For each duration window, find matching rate rows
        for row in dur_group.iter_rows(named=True):
            lwr = row[idx_var]
            upr = row["__end_time__"]
            mask = (rate_group[rate_idx] >= lwr) & (rate_group[rate_idx] <= upr)
            matched = rate_group.filter(mask)
            if matched.height > 0:
                result_parts.append(matched)

    if not result_parts:
        return _empty_result()

    result_df = pl.concat(result_parts)

    # Rename rate column → output name
    result_df = result_df.rename({rate_col: out_name})

    # change_interval + aggregate(max)
    result = TsTable(
        result_df,
        id_vars=id_vars,
        index_var=rate_idx,
        interval=rate_tbl.interval,
        bin_mode=rate_tbl.bin_mode,
        validate=False,
    )

    if final_int != rate_tbl.interval:
        result = result.change_interval(final_int)

    if max_gap < timedelta(0):
        result = result.unique(subset=result.meta_vars(), maintain_order=True)  # type: ignore[assignment]

    # aggregate(max)
    meta = result.meta_vars()
    agg_df = result.df.group_by(meta, maintain_order=True).agg(pl.col(out_name).max())
    return _rebuild(result, agg_df)


def cf_treat_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Circulatory failure treatment indicator."""
    cnc = [
        "adh_ind",
        "dobu_ind",
        "dopa_ind",
        "epi_ind",
        "levo_ind",
        "milrin_ind",
        "norepi_ind",
        "teophyllin_ind",
    ]
    return _boolean_or_callback("cf_treat_ind", cnc, sub_tables, interval=interval)
