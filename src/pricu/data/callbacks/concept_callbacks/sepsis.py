"""Sepsis concept callbacks: suspected infection, Sepsis-3 and antibiotic continuation."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _rebuild
from pricu.data.callbacks.concept_callbacks._common import _is_true, collect_dots

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable

logger = logging.getLogger(__name__)


def _warn_susp_inf_input_empty(name: str, abx_name: str, abx_n: int, samp_n: int) -> None:
    """Warn that *name* is empty because a required input is empty.

    With ``si_mode="and"``, both an antibiotic and a body-fluid sampling
    event are required. If either input is empty, ``susp_inf`` and ``sep3``
    return empty results with a warning. ricu raises an error in this case.
    """
    missing = [n for n, k in ((abx_name, abx_n), ("samp", samp_n)) if k == 0]
    logger.warning(
        "%s is empty: no data for %s in this source, and suspected infection "
        "needs both antibiotics and sampling events (sep3 is empty as well).",
        name,
        " and ".join(f"'{m}'" for m in missing),
    )


def susp_inf(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    abx_win: timedelta = timedelta(hours=24),
    samp_win: timedelta = timedelta(hours=72),
) -> TsTable | IdTable:
    """Suspected infection: co-occurrence of antibiotics and sampling.

    R: susp_inf + si_and

    Steps:
    1. Keep all abx_ind and samp rows whatever their value (as R's si_abx and
       si_samp do); only their keys are used
    2. Bidirectional rolling join:
       - abx → samp within abx_win (24h)
       - samp → abx within samp_win (72h)
    3. rbind + unique → susp_inf = TRUE
    """
    from pricu.core.tables import TsTable

    cnc = ["abx_ind", "samp"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    abx_tbl = tables["abx_ind"]
    samp_tbl = tables["samp"]

    if len(abx_tbl) == 0 or len(samp_tbl) == 0:
        # Need both for si_mode="and"
        _warn_susp_inf_input_empty("susp_inf", "abx_ind", len(abx_tbl), len(samp_tbl))
        proto = samp_tbl if isinstance(samp_tbl, TsTable) else abx_tbl
        new_df = proto.df.head(0).select(proto.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("susp_inf"))
        return _rebuild(proto, new_df)

    # R's si_abx: set abx_ind = (abx_ind >= 1) but keep ALL rows (including
    # FALSE/NA).  The rolling join uses metadata only, so values don't matter.
    abx_df = abx_tbl.df.drop("abx_ind") if "abx_ind" in abx_tbl.columns else abx_tbl.df
    # R's si_samp: aggregate(.N) then samp > 0.  Since .N counts rows and is
    # always >= 1 for existing rows, this effectively keeps ALL samp rows
    # regardless of their original value.  Just drop the samp column.
    samp_df = samp_tbl.df
    if "samp" in samp_df.columns:
        samp_df = samp_df.drop("samp")

    if abx_df.height == 0 or samp_df.height == 0:
        proto = samp_tbl if isinstance(samp_tbl, TsTable) else abx_tbl
        new_df = proto.df.head(0).select(proto.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("susp_inf"))
        return _rebuild(proto, new_df)

    assert isinstance(abx_tbl, TsTable) and isinstance(samp_tbl, TsTable)
    id_vars = abx_tbl.id_vars
    abx_idx = abx_tbl.index_var
    samp_idx = samp_tbl.index_var

    # R's do_roll returns y's metadata (met_y).  In the rolling join, the
    # result's time column gets the LOOKUP (i) value, under y's column name.
    # After rbind, the first roll's column name wins as the ts_tbl index.
    # Use samp's index_var as the canonical column name (matches R reference).
    canon_idx = samp_idx

    # Rename abx's index → samp's index name
    if abx_idx != samp_idx:
        abx_df = abx_df.rename({abx_idx: canon_idx})

    # Coerce id_vars to matching dtypes for join_asof (a source may store
    # the same id as int in one table and float in another).
    for iv in id_vars:
        if abx_df[iv].dtype != samp_df[iv].dtype:
            abx_df = abx_df.with_columns(pl.col(iv).cast(pl.Int64))
            samp_df = samp_df.with_columns(pl.col(iv).cast(pl.Int64))

    # Sort both
    abx_sorted = abx_df.sort(id_vars + [canon_idx])
    samp_sorted = samp_df.sort(id_vars + [canon_idx])

    # Roll 1: samp[abx, roll=-abx_win] — for each abx row, find nearest
    # samp FORWARD within abx_win.  Result indexed by abx's time (in
    # canon_idx column).
    samp_with_marker = samp_sorted.with_columns(pl.lit(True).alias("__samp_matched__"))
    join1 = abx_sorted.join_asof(
        samp_with_marker,
        on=canon_idx,
        by=id_vars,
        strategy="forward",
        tolerance=abx_win,
    )
    join1 = join1.filter(pl.col("__samp_matched__").is_not_null()).drop("__samp_matched__")

    # Roll 2: abx[samp, roll=-samp_win] — for each samp row, find nearest
    # abx FORWARD within samp_win.  Result indexed by samp's time.
    abx_with_marker = abx_sorted.with_columns(pl.lit(True).alias("__abx_matched__"))
    join2 = samp_sorted.join_asof(
        abx_with_marker,
        on=canon_idx,
        by=id_vars,
        strategy="forward",
        tolerance=samp_win,
    )
    join2 = join2.filter(pl.col("__abx_matched__").is_not_null()).drop("__abx_matched__")

    # rbind + unique
    combined = pl.concat([join1, join2], how="diagonal_relaxed")
    meta = id_vars + [canon_idx]
    combined = combined.unique(subset=meta, maintain_order=True)
    combined = combined.with_columns(pl.lit(True).alias("susp_inf"))

    return TsTable(
        combined,
        id_vars=id_vars,
        index_var=canon_idx,
        interval=samp_tbl.interval,
        bin_mode=samp_tbl.bin_mode,
        validate=False,
    )


def sep3(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    si_lwr: timedelta = timedelta(hours=48),
    si_upr: timedelta = timedelta(hours=24),
    sofa_thresh: int = 2,
) -> TsTable | IdTable:
    """Sepsis-3: SOFA increase >=2 within suspected infection window.

    Steps:
    1. Filter susp_inf to TRUE rows
    2. Define SI window: [SI_time - si_lwr, SI_time + si_upr]
    3. For each SI window, compute delta_sofa = sofa - cummin(sofa)
    4. If delta_sofa >= sofa_thresh at any point → sep3 = TRUE
    5. Take first occurrence per patient
    """
    from pricu.core.tables import TsTable

    cnc = ["sofa", "susp_inf"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    sofa_tbl = tables["sofa"]
    susp_tbl = tables["susp_inf"]

    if len(sofa_tbl) == 0 or len(susp_tbl) == 0:
        proto = sofa_tbl if isinstance(sofa_tbl, TsTable) else susp_tbl
        new_df = proto.df.head(0).select(proto.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("sep3"))
        return _rebuild(proto, new_df)

    assert isinstance(sofa_tbl, TsTable) and isinstance(susp_tbl, TsTable)

    id_vars = sofa_tbl.id_vars
    sofa_idx = sofa_tbl.index_var
    susp_idx = susp_tbl.index_var

    # Filter susp_inf to TRUE
    susp_df = susp_tbl.df.filter(_is_true(pl.col("susp_inf"))).drop("susp_inf")
    if susp_df.height == 0:
        new_df = sofa_tbl.df.head(0).select(sofa_tbl.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("sep3"))
        return _rebuild(sofa_tbl, new_df)

    # Take first SI per patient (si_window="first" is default)
    if susp_idx != sofa_idx:
        susp_df = susp_df.rename({susp_idx: sofa_idx})
    susp_df = susp_df.sort(id_vars + [sofa_idx]).group_by(id_vars, maintain_order=True).first()

    # Define SI windows
    susp_df = susp_df.with_columns(
        (pl.col(sofa_idx) - pl.duration(microseconds=int(si_lwr.total_seconds() * 1e6))).alias(
            "__si_lwr__"
        ),
        (pl.col(sofa_idx) + pl.duration(microseconds=int(si_upr.total_seconds() * 1e6))).alias(
            "__si_upr__"
        ),
    )

    from pricu.core.ts_utils import _temporary_column_names

    sofa_dtype = sofa_tbl["sofa"].dtype
    small_ints = {pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32}
    vector_dtypes = {pl.Float32, pl.Float64, pl.Int64, *small_ints}
    # Widen small integers and Float32 values before Polars subtraction to match Python.
    score_expr = pl.col("sofa")
    if sofa_dtype == pl.Float32:
        score_expr = score_expr.cast(pl.Float64)
    elif sofa_dtype in small_ints:
        score_expr = score_expr.cast(pl.Int64)
    int64_overflow = False
    if sofa_dtype == pl.Int64:
        values = sofa_tbl["sofa"]
        lo, hi = values.min(), values.max()
        if lo is not None and hi is not None:
            assert isinstance(lo, int) and isinstance(hi, int)
            int64_overflow = hi - lo > 2**63 - 1

    # Both paths skip nulls and NaNs in the cumulative minimum. The row path
    # handles inputs the vectorized join cannot reproduce exactly. These are
    # nanosecond timestamps (its iter_rows() conversion truncates window bounds
    # to microseconds), ID dtypes that differ between inputs, unusual score
    # dtypes, possible Int64 overflow and helper column name clashes.
    use_loop = (
        sofa_tbl[sofa_idx].dtype in (pl.Duration("ns"), pl.Datetime("ns"))
        or susp_tbl[susp_idx].dtype in (pl.Duration("ns"), pl.Datetime("ns"))
        or any(sofa_tbl[c].dtype != susp_tbl[c].dtype for c in id_vars)
        or sofa_dtype not in vector_dtypes
        or int64_overflow
        or sofa_idx in ("__si_lwr__", "__si_upr__")
        or any(c in ("__si_lwr__", "__si_upr__") for c in id_vars)
        or abs(sofa_thresh) > 2**53
    )
    if use_loop:
        # Row-by-row fallback. Its Python row conversion defines the result here.
        result_parts = []
        sofa_df = sofa_tbl.df.sort(id_vars + [sofa_idx])
        for si_row in susp_df.iter_rows(named=True):
            id_filter = [pl.col(c) == si_row[c] for c in id_vars]
            time_filter = pl.col(sofa_idx).ge(si_row["__si_lwr__"]) & pl.col(sofa_idx).le(
                si_row["__si_upr__"]
            )
            sofa_window = sofa_df.filter(pl.all_horizontal(id_filter) & time_filter)
            if sofa_window.height == 0:
                continue
            sofa_vals = sofa_window["sofa"].to_list()
            running_min = float("inf")
            deltas = []
            for v in sofa_vals:
                if v is not None:
                    running_min = min(running_min, v)
                    deltas.append(v - running_min)
                else:
                    deltas.append(None)
            if any(d is not None and d >= sofa_thresh for d in deltas):
                for idx, d in enumerate(deltas):
                    if d is not None and d >= sofa_thresh:
                        row_data = {c: si_row[c] for c in id_vars}
                        row_data[sofa_idx] = sofa_window[sofa_idx][idx]
                        row_data["sep3"] = True
                        result_parts.append(row_data)
                        break

        if not result_parts:
            new_df = sofa_tbl.df.head(0).select(sofa_tbl.meta_vars())
            new_df = new_df.with_columns(pl.lit(True).alias("sep3"))
            return _rebuild(sofa_tbl, new_df)

        result_df = pl.DataFrame(result_parts)
        for col in id_vars:
            result_df = result_df.with_columns(pl.col(col).cast(sofa_tbl[col].dtype))
        result_df = result_df.with_columns(pl.col(sofa_idx).cast(sofa_tbl[sofa_idx].dtype))
        result_df = (
            result_df.sort(id_vars + [sofa_idx]).group_by(id_vars, maintain_order=True).first()
        )
    else:
        # One infection window per patient lets the join visit each SOFA row once.
        delta_col = _temporary_column_names(
            sofa_tbl.df.columns + susp_df.columns, "__delta_sofa__"
        )[0]
        sofa_window = (
            sofa_tbl.df.select(id_vars + [sofa_idx, "sofa"])
            .sort(id_vars + [sofa_idx])
            .join(
                susp_df.select(id_vars + ["__si_lwr__", "__si_upr__"]),
                on=id_vars,
                how="inner",
                maintain_order="left",
            )
            .filter(
                pl.col(sofa_idx).ge(pl.col("__si_lwr__"))
                & pl.col(sofa_idx).le(pl.col("__si_upr__"))
            )
        )
        result_df = (
            sofa_window.with_columns(
                (score_expr - score_expr.cum_min().over(id_vars)).alias(delta_col)
            )
            .filter(pl.col(delta_col).is_not_nan() & (pl.col(delta_col) >= sofa_thresh))
            .group_by(id_vars, maintain_order=True)
            .first()
            .select(id_vars + [sofa_idx])
            .with_columns(pl.lit(True).alias("sep3"))
        )
        if result_df.height == 0:
            new_df = sofa_tbl.df.head(0).select(sofa_tbl.meta_vars())
            new_df = new_df.with_columns(pl.lit(True).alias("sep3"))
            return _rebuild(sofa_tbl, new_df)

    return TsTable(
        result_df,
        id_vars=id_vars,
        index_var=sofa_idx,
        interval=sofa_tbl.interval,
        bin_mode=sofa_tbl.bin_mode,
        validate=False,
    )
