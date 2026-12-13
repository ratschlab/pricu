"""Circulation concept callbacks: vasopressors, circulatory failure and lactate."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _rebuild
from pricu.data.callbacks.concept_callbacks._common import collect_dots
from pricu.data.callbacks.concept_callbacks.treatment import _boolean_or_callback

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable


def norepi_equiv(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """Convert drug rates to norepinephrine equivalents, combine rows and take the median.

    Uses factors ``1/c(1, 1, 150, 0.4, 10)`` from R's ``callback-cncpt.R``.
    """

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
        parts.append(df)

    if not parts:
        # All empty — return first table renamed
        tbl = tables[cnc[0]]
        return tbl.rename({cnc[0]: "norepi_equiv"})

    assert proto is not None
    concat_df = pl.concat(parts, how="diagonal_relaxed")

    # R's aggregate() without a function uses the num_cncpt default, the median.
    result = _rebuild(proto, concat_df)
    meta = result.meta_vars()
    agg_df = concat_df.group_by(meta, maintain_order=True).agg(pl.col("norepi_equiv").median())
    return _rebuild(proto, agg_df)


def vaso_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Vasopressor indicator from the longest vasopressor duration per row.

    Take the row-wise maximum of the duration columns, expand that window and
    set it to ``True``, as in R's ``callback-cncpt.R``. The loaded
    duration columns are ``Float64`` minutes. R converts them to ``difftime``
    before taking the maximum.
    """
    from pricu.core.tables import TsTable, WinTable

    cnc = ["dopa_dur", "norepi_dur", "dobu_dur", "epi_dur"]
    res = collect_dots(cnc, sub_tables, merge=True)

    dur_cols = [c for c in cnc if c in res.columns]
    if not dur_cols:
        raise ValueError("No duration columns found for vaso_ind")

    # pmax across duration columns (Float64 minutes)
    pmax_expr = pl.max_horizontal(*[pl.col(c) for c in dur_cols]).alias("__pmax_min__")
    new_df = res.df.with_columns(pmax_expr)
    new_df = new_df.drop([c for c in dur_cols if c in new_df.columns])

    # Subtract index_var from the latest end because expansion takes a relative duration.
    idx = res.index_var
    new_df = new_df.with_columns(
        ((pl.col("__pmax_min__") * 60_000_000).cast(pl.Duration("us")) - pl.col(idx)).alias(
            "vaso_ind"
        )
    ).drop("__pmax_min__")

    if isinstance(res, TsTable) and "vaso_ind" in new_df.columns:
        # Filter out null/zero durations
        new_df = new_df.filter(pl.col("vaso_ind").is_not_null())

        if new_df.height == 0:
            # Return empty TsTable with boolean column
            empty = new_df.drop("vaso_ind").with_columns(pl.lit(True).alias("vaso_ind"))
            return TsTable(
                empty,
                id_vars=res.id_vars,
                index_var=res.index_var,
                interval=res.interval,
                bin_mode=res.bin_mode,
                validate=False,
            )

        win = WinTable(
            new_df,
            id_vars=res.id_vars,
            index_var=res.index_var,
            interval=res.interval,
            dur_var="vaso_ind",
            bin_mode=res.bin_mode,
            validate=False,
        )
        expanded = win.expand()
        exp_df = expanded.df.with_columns(pl.lit(True).alias("vaso_ind"))
        exp_df = exp_df.unique(subset=expanded.meta_vars(), maintain_order=True)
        return TsTable(
            exp_df,
            id_vars=expanded.id_vars,
            index_var=expanded.index_var,
            interval=expanded.interval,
            bin_mode=expanded.bin_mode,
            validate=False,
        )

    return _rebuild(res, new_df)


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
    """
    from pricu.core.tables import TsTable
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

    # Step 3: match rate times to the merged windows, including both endpoints.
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
