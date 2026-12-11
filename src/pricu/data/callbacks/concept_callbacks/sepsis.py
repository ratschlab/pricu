"""Sepsis concept callbacks: suspected infection, Sepsis-3 and antibiotic continuation."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _rebuild
from pricu.core.tables import TsTable
from pricu.data.callbacks.concept_callbacks._common import _is_true, collect_dots

if TYPE_CHECKING:
    from pricu.core.tables import IdTable

logger = logging.getLogger(__name__)


def _warn_susp_inf_input_empty(name: str, abx_name: str, abx_n: int, samp_n: int) -> None:
    """Warn that *name* is empty because one of its two inputs has no rows.

    Suspected infection needs both an antibiotic and a body-fluid sampling event
    (``si_mode = "and"``). A source without microbiology sampling items (HiRID)
    therefore yields no ``susp_inf`` and no ``sep3``. ricu stops with an error
    there; pricu returns an empty table and says why.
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
    """CRAN ``susp_inf`` (default ``si_mode = "and"``): ``[abx, samp]`` co-occurrence.

    Port of R's ``si_and(si_abx(abx, abx_count_win=24h, abx_min_count=1),
    si_samp(aggregate(samp, list(samp = .N))), abx_win=24h, samp_win=72h)``

    - ``si_abx`` with the default ``abx_min_count = 1`` keeps every ``abx``
      row (no sliding-count filter applies).
    - ``si_samp`` counts ``samp`` rows per ``(id, time)`` and tests ``> 0``,
      which holds for every existing row, so it only de-duplicates ``samp``
      events per bin.
    - ``si_and`` roll-joins both ways: each ``abx`` event to the nearest
      ``samp`` event at or after it within ``abx_win``, each ``samp`` event to
      the nearest ``abx`` event at or after it within ``samp_win``; the matches
      are combined and de-duplicated.

    CRAN's dictionary declares ``[abx, samp]`` as sub-concepts of ``susp_inf``
    (R: ``callback-sep3.R``).
    """
    cnc = ["abx", "samp"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    abx_tbl = tables["abx"]
    samp_tbl = tables["samp"]

    if len(abx_tbl) == 0 or len(samp_tbl) == 0:
        _warn_susp_inf_input_empty("susp_inf", "abx", len(abx_tbl), len(samp_tbl))
        proto = samp_tbl if isinstance(samp_tbl, TsTable) else abx_tbl
        new_df = proto.df.head(0).select(proto.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("susp_inf"))
        return _rebuild(proto, new_df)

    # si_abx (abx_min_count=1, default): no-op on values, keep all rows.
    abx_df = abx_tbl.df.drop("abx") if "abx" in abx_tbl.columns else abx_tbl.df
    # si_samp: aggregate(.N) then samp > 0 — always TRUE for existing rows;
    # equivalent to just dropping the value column (dedup happens later).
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

    # do_roll returns the lookup table's (y's) metadata — use samp's index
    # column name as the canonical index for the combined result.
    canon_idx = samp_idx
    if abx_idx != samp_idx:
        abx_df = abx_df.rename({abx_idx: canon_idx})

    # Coerce id_vars to matching dtypes for join_asof.
    for iv in id_vars:
        if abx_df[iv].dtype != samp_df[iv].dtype:
            abx_df = abx_df.with_columns(pl.col(iv).cast(pl.Int64))
            samp_df = samp_df.with_columns(pl.col(iv).cast(pl.Int64))

    abx_sorted = abx_df.sort(id_vars + [canon_idx])
    samp_sorted = samp_df.sort(id_vars + [canon_idx])

    # Roll 1: for each abx row, nearest samp row forward within abx_win.
    samp_with_marker = samp_sorted.with_columns(pl.lit(True).alias("__samp_matched__"))
    join1 = abx_sorted.join_asof(
        samp_with_marker, on=canon_idx, by=id_vars, strategy="forward", tolerance=abx_win
    )
    join1 = join1.filter(pl.col("__samp_matched__").is_not_null()).drop("__samp_matched__")

    # Roll 2: for each samp row, nearest abx row forward within samp_win.
    abx_with_marker = abx_sorted.with_columns(pl.lit(True).alias("__abx_matched__"))
    join2 = samp_sorted.join_asof(
        abx_with_marker, on=canon_idx, by=id_vars, strategy="forward", tolerance=samp_win
    )
    join2 = join2.filter(pl.col("__abx_matched__").is_not_null()).drop("__abx_matched__")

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
    # Python arithmetic widens small integers and Float32 values. Polars
    # arithmetic retains their dtype unless we widen before subtraction.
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

    # Both paths below skip nulls (and NaNs) in the cumulative minimum. The
    # row-by-row path covers inputs the vectorized join cannot reproduce
    # exactly: nanosecond timestamps (its iter_rows() conversion truncates
    # window bounds to microseconds), ID columns whose dtypes differ between
    # the two inputs, unusual score dtypes, possible Int64 overflow, and name
    # clashes with the helper columns.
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
        # Row-by-row path for uncommon input types. Its Python row conversion
        # defines the behaviour for these cases, so keep it as is.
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
        # There is one infection window per patient. Joining that compact
        # table onto SOFA is one-to-many, so each SOFA row is visited once.
        # Select only fields required for the calculation before joining.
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
