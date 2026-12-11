"""Concept-level callbacks for recursive concepts (rec_cncpt).

These callbacks operate on *loaded sub-concept tables* (the results of calling
``load_concept()`` for each sub-concept), rather than on raw item-level data.

R equivalent: ``R/callback-cncpt.R`` and ``R/callback-circ-fail.R``.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, Literal, overload

import polars as pl

from pricu.core.merge import _drop_sub_cols, _merge_tables, _rebuild
from pricu.core.tables import _UNSET, _Unset

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable, WinTable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility: collect_dots — validate + optionally merge sub-concept tables
# ---------------------------------------------------------------------------


@overload
def collect_dots(
    concept_names: list[str],
    sub_tables: dict[str, IdTable | TsTable],
    *,
    merge: Literal[True],
) -> TsTable | IdTable: ...


@overload
def collect_dots(
    concept_names: list[str],
    sub_tables: dict[str, IdTable | TsTable],
    *,
    merge: Literal[False] = ...,
) -> dict[str, IdTable | TsTable] | TsTable | IdTable: ...


def collect_dots(
    concept_names: list[str],
    sub_tables: dict[str, IdTable | TsTable],
    *,
    merge: bool = False,
) -> dict[str, IdTable | TsTable] | TsTable | IdTable:
    """Validate sub-concept tables and optionally merge them.

    Port of R's ``collect_dots()``.

    Args:
        concept_names: Expected sub-concept names.
        sub_tables: Dict mapping sub-concept name → loaded table.
        merge: If ``True``, full-outer-join all tables on meta_vars.
            If ``False``, return the dict of tables (or single table for
            single-concept case).

    Returns:
        If *merge* is ``True``: A single merged table.
        If *merge* is ``False`` and single concept: the single table.
        If *merge* is ``False`` and multiple: dict of tables.
    """

    # Single concept → return its table directly (R does this)
    if len(concept_names) == 1:
        name = concept_names[0]
        if name not in sub_tables:
            raise ValueError(f"Expected sub-concept '{name}' not found in loaded tables")
        return sub_tables[name]

    # Validate all expected sub-concepts are present
    missing = set(concept_names) - set(sub_tables.keys())
    if missing:
        raise ValueError(f"Missing sub-concepts: {missing}")

    # Order tables to match concept_names order
    ordered = {name: sub_tables[name] for name in concept_names}

    if not merge:
        return ordered

    # Full outer join all tables on meta_vars
    return _merge_tables(list(ordered.values()))


# ---------------------------------------------------------------------------
# Helper: is_true (NA-safe boolean test, like R's is_true)
# ---------------------------------------------------------------------------


def _is_true(expr: pl.Expr) -> pl.Expr:
    """NA-safe True test: returns True only when expr is True, False for NA/False."""
    return expr.fill_null(False)


def _carry_units(
    df: pl.DataFrame,
    *sources: IdTable | TsTable | WinTable | None,
) -> dict[str, str] | None:
    """Collect observed units from *sources*, filtered to columns in *df*.

    Mirrors the units handling in ``_rebuild``/``_reconstruct`` so that a
    direct table construction (which would otherwise drop the ``units``
    metadata) preserves the unit of any source column that survives into *df*.
    """
    merged: dict[str, str] = {}
    for src in sources:
        if src is None:
            continue
        units = src.units
        if units:
            merged.update(units)
    cols = set(df.columns)
    return {k: v for k, v in merged.items() if k in cols} or None


# =========================================================================
# TIER 1: Simple merge + arithmetic callbacks
# =========================================================================


def bmi(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """BMI = weight / (height/100)^2, filtered to [10, 100].

    R: callback-cncpt.R:681-694
    """
    cnc = ["weight", "height"]
    res = collect_dots(cnc, sub_tables, merge=True)

    # Filter bounds [10, 100] and drop nulls
    result = res.with_columns(
        (pl.col("weight") / (pl.col("height") / 100) ** 2).alias("bmi")
    ).filter(pl.col("bmi").is_not_null() & pl.col("bmi").ge(10) & pl.col("bmi").le(100))
    return _drop_sub_cols(result, cnc)


def pf_ratio(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """PF ratio = 100 * po2 / fio2.

    R: callback-cncpt.R:768-774
    """
    cnc = ["po2", "fio2"]
    res = collect_dots(cnc, sub_tables, merge=True)

    result = res.with_columns((100 * pl.col("po2") / pl.col("fio2")).alias("pf_ratio"))
    return _drop_sub_cols(result, cnc)


def rel_urine_rate(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Relative urine rate = urine_rate / weight.

    R: callback-cncpt.R:778-784
    """
    cnc = ["urine_rate", "weight"]
    res = collect_dots(cnc, sub_tables, merge=True)

    result = res.with_columns((pl.col("urine_rate") / pl.col("weight")).alias("rel_urine_rate"))
    return _drop_sub_cols(result, cnc)


def avpu(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """Map GCS → AVPU scale.

    R: callback-cncpt.R:669-677

    R's findInterval(x, c(2,3,9,13,15), left.open=TRUE):
      x ≤ 2 → 0  → pts[1] = NA
      2 < x ≤ 3 → 1 → pts[2] = "U"
      3 < x ≤ 9 → 2 → pts[3] = "P"
      9 < x ≤ 13 → 3 → pts[4] = "V"
      13 < x ≤ 15 → 4 → pts[5] = "A"
      x > 15 → 5 → pts[6] = NA
    """
    res = collect_dots(["gcs"], sub_tables)
    assert not isinstance(res, dict)

    gcs_col = pl.col("gcs")
    avpu_expr = (
        pl.when(gcs_col.le(2) | gcs_col.gt(15) | gcs_col.is_null())
        .then(pl.lit(None, dtype=pl.String))
        .when(gcs_col.le(3))
        .then(pl.lit("U"))
        .when(gcs_col.le(9))
        .then(pl.lit("P"))
        .when(gcs_col.le(13))
        .then(pl.lit("V"))
        .when(gcs_col.le(15))
        .then(pl.lit("A"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("avpu")
    )

    return res.with_columns(avpu_expr).drop("gcs")


def norepi_equiv(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """Norepinephrine equivalent dose.

    R: callback-cncpt.R:749-764
    Converts each drug rate to norepinephrine equivalents, row-binds, aggregates (median).
    Conversion factors: 1/c(1, 1, 150, 0.4, 10)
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

    # R's aggregate() with no args uses the default for the concept type.
    # For norepi_equiv (num_cncpt), the default is median.
    result = _rebuild(proto, concat_df)
    meta = result.meta_vars()
    agg_df = concat_df.group_by(meta, maintain_order=True).agg(pl.col("norepi_equiv").median())
    return _rebuild(proto, agg_df)


# =========================================================================
# TIER 2: Treatment indicator callbacks (boolean OR patterns)
# =========================================================================


def _boolean_or_callback(
    callback_name: str,
    concept_names: list[str],
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Generic boolean-OR indicator: merge sub-concepts, then any() per row.

    Uses three-valued logic, like R's ``any()``: TRUE if any sub-concept is
    TRUE, FALSE if all are FALSE, and missing otherwise (no TRUE and at least
    one missing value), so an unknown row is not reported as a negative.
    """
    res = collect_dots(concept_names, sub_tables, merge=True)

    # Build horizontal any: TRUE if any sub-concept is TRUE
    present_cols = [c for c in concept_names if c in res.columns]
    if not present_cols:
        raise ValueError(f"No sub-concept columns found for {callback_name}")

    # any_horizontal follows Kleene logic, which matches R's any() with NA.
    any_expr = pl.any_horizontal(*[pl.col(c).cast(pl.Boolean) for c in present_cols]).alias(
        callback_name
    )

    result = res.with_columns(any_expr)
    return _drop_sub_cols(result, present_cols)


def cf_treat_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Circulatory failure treatment indicator.

    R: callback-cncpt.R:568-578
    """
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


def anti_coag_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Anticoagulant indicator.

    R: callback-cncpt.R:582-588
    """
    cnc = ["hep_ind", "oth_anti_coag_ind"]
    return _boolean_or_callback("anti_coag_ind", cnc, sub_tables, interval=interval)


def sed_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Sedation indicator.

    R: callback-cncpt.R:592-598
    """
    cnc = ["benzdia_ind", "prop_ind", "oth_sed_ind"]
    return _boolean_or_callback("sed_ind", cnc, sub_tables, interval=interval)


def pain_killer_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Pain killer indicator.

    R: callback-cncpt.R:602-608
    """
    cnc = ["op_pain_ind", "nonop_pain_ind"]
    return _boolean_or_callback("pain_killer_ind", cnc, sub_tables, interval=interval)


def diur_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Diuretic indicator.

    R: callback-cncpt.R:612-618
    """
    cnc = ["loop_diur_ind", "oth_diur_ind"]
    return _boolean_or_callback("diur_ind", cnc, sub_tables, interval=interval)


def blood_prod_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Blood product indicator.

    R: callback-cncpt.R:622-628
    """
    cnc = ["inf_rbc_ind", "ffp_ind", "plat_ind", "inf_alb_ind"]
    return _boolean_or_callback("blood_prod_ind", cnc, sub_tables, interval=interval)


# =========================================================================
# TIER 2.5: Duration-based indicators (expand pattern)
# =========================================================================


def vaso_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Vasopressor indicator: pmax of durations → expand → TRUE.

    R: callback-cncpt.R:548-564

    The duration columns are Float64 (minutes) after concept loading.
    R converts them to difftime, computes pmax, then expand + set TRUE.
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

    # Convert to relative Duration.  The pmax values are absolute end times;
    # subtract index_var so that expand(start + dur) = start + (end - start) = end.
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


# =========================================================================
# TIER 3: Medium complexity callbacks
# =========================================================================


def _vent_window_finalize(
    result_df: pl.DataFrame,
    proto: TsTable,
    final_int: timedelta | None,
) -> WinTable:
    """Post-process vent_window result: change_interval → aggregate(max) → WinTable.

    R flow (callback-cncpt.R:346-350):
        change_interval(res, final_int) → aggregate(res, "max") →
        vent_window = TRUE → as_win_tbl(res, dur_var = "vent_dur")

    The input ``result_df`` has columns [id_vars, index_var, vent_dur] at the
    sub-concept interval (e.g. 1-min).  This helper snaps to *final_int*
    (e.g. 1-hour), aggregates with max(vent_dur), adds a vent_window=TRUE
    column, and returns a WinTable.
    """
    from pricu.core.tables import TsTable, WinTable

    sub_interval = proto.interval

    if result_df.height == 0:
        result_interval = final_int if final_int is not None else sub_interval
        result_df = result_df.with_columns(
            pl.col("vent_dur").cast(pl.Duration("us")),
            pl.lit(True).alias("vent_window"),
        )
        return WinTable(
            result_df,
            id_vars=proto.id_vars,
            index_var=proto.index_var,
            interval=result_interval,
            dur_var="vent_dur",
            bin_mode=proto.bin_mode,
            validate=False,
        )

    # Step 1: wrap as TsTable at sub-concept interval
    ts_result = TsTable(
        result_df,
        id_vars=proto.id_vars,
        index_var=proto.index_var,
        interval=sub_interval,
        bin_mode=proto.bin_mode,
        validate=False,
    )

    # Step 2: change_interval to final_int (e.g. 1-min → 1-hour)
    # R's change_interval applies re_time (floor to grid) to ALL difftime columns
    # including vent_dur (since it's still a ts_tbl, not yet win_tbl where dur_var
    # is excluded from time_vars). We must snap vent_dur the same way.
    if final_int is not None and final_int != sub_interval:
        ts_result = ts_result.change_interval(final_int)
        # Snap vent_dur to final_int grid: floor(dur / interval) * interval
        int_us = int(final_int.total_seconds() * 1_000_000)
        ts_result = TsTable(
            ts_result.df.with_columns(
                (pl.col("vent_dur").dt.total_microseconds() // int_us * int_us)
                .cast(pl.Duration("us"))
                .alias("vent_dur")
            ),
            id_vars=ts_result.id_vars,
            index_var=ts_result.index_var,
            interval=ts_result.interval,
            bin_mode=ts_result.bin_mode,
            validate=False,
        )
    result_interval = final_int if final_int is not None else sub_interval

    # Step 3: aggregate(max) — dedup per (id, time-bin)
    meta = ts_result.id_vars + [ts_result.index_var]
    agg_df = ts_result.df.group_by(meta, maintain_order=True).agg(pl.col("vent_dur").max())

    # Step 4: vent_window = TRUE
    agg_df = agg_df.with_columns(pl.lit(True).alias("vent_window"))

    return WinTable(
        agg_df,
        id_vars=proto.id_vars,
        index_var=proto.index_var,
        interval=result_interval,
        dur_var="vent_dur",
        bin_mode=proto.bin_mode,
        validate=False,
    )


def vent_window(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    match_win: timedelta = timedelta(hours=6),
    min_length: timedelta = timedelta(minutes=30),
) -> TsTable | IdTable:
    """Ventilation window: combines start/end events or uses mech_vent directly.

    R: callback-cncpt.R:280-351

    Three cases:
    1. mech_vent data available → use directly: vent_window = !is.na(mech_vent)
    2. vent_start + vent_end → rolling join to match, filter by min_length
    3. Only vent_start → assign duration = match_win

    After all cases, R does:
        change_interval(res, final_int) → aggregate(res, "max") →
        vent_window = TRUE → as_win_tbl(res, dur_var)
    """
    from pricu.core.tables import TsTable

    cnc = ["vent_start", "vent_end", "mech_vent"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    mech_vent = tables["mech_vent"]
    vent_start = tables["vent_start"]
    vent_end = tables["vent_end"]

    final_int = interval

    # Case 1: mech_vent has data
    if len(mech_vent) > 0:
        from pricu.core.tables import WinTable

        # vent_window = !is.na(mech_vent)
        new_df = mech_vent.df.with_columns(
            pl.col("mech_vent").is_not_null().alias("vent_window")
        ).drop("mech_vent")

        # If mech_vent is a WinTable (e.g. miiv procedureevents with start+end),
        # preserve the WinTable structure so downstream consumers can expand it.
        if isinstance(mech_vent, WinTable):
            dur = mech_vent.dur_var
            # change_interval returns TsTable, so reconstruct WinTable after
            ts = TsTable(
                new_df,
                id_vars=mech_vent.id_vars,
                index_var=mech_vent.index_var,
                interval=mech_vent.interval,
                bin_mode=mech_vent.bin_mode,
                validate=False,
            )
            if final_int is not None and final_int != mech_vent.interval:
                ts = ts.change_interval(final_int)
            return WinTable(
                ts.df,
                id_vars=ts.id_vars,
                index_var=ts.index_var,
                interval=ts.interval,
                dur_var=dur,
                bin_mode=ts.bin_mode,
                validate=False,
            )

        if isinstance(mech_vent, TsTable) and final_int is not None:
            result = TsTable(
                new_df,
                id_vars=mech_vent.id_vars,
                index_var=mech_vent.index_var,
                interval=mech_vent.interval,
                bin_mode=mech_vent.bin_mode,
                validate=False,
            )
            if final_int != mech_vent.interval:
                result = result.change_interval(final_int)
            return result
        return _rebuild(mech_vent, new_df)

    # Case 3: Only vent_start (no vent_end data)
    if len(vent_start) > 0 and len(vent_end) == 0:
        if not isinstance(vent_start, TsTable):
            return _rebuild(
                vent_start,
                vent_start.df.with_columns(pl.lit(True).alias("vent_window")).drop("vent_start"),
            )

        # Filter to rows where vent_start is True
        start_df = vent_start.df.filter(_is_true(pl.col("vent_start")))

        # Add duration = match_win, drop vent_start column
        dur_us = int(match_win.total_seconds() * 1_000_000)
        result_df = start_df.with_columns(
            pl.duration(microseconds=dur_us).alias("vent_dur"),
        ).drop("vent_start")

        return _vent_window_finalize(result_df, vent_start, final_int)

    # Case 2: Both vent_start and vent_end available
    if len(vent_start) > 0 and len(vent_end) > 0 and isinstance(vent_start, TsTable):
        # Filter starts/ends to TRUE values
        start_df = vent_start.df.filter(_is_true(pl.col("vent_start")))
        end_df = vent_end.df.filter(_is_true(pl.col("vent_end")))

        if start_df.height == 0:
            empty_df = start_df.drop("vent_start").with_columns(
                pl.duration(microseconds=0).alias("vent_dur"),
            )
            return _vent_window_finalize(empty_df, vent_start, final_int)

        # Rolling join: for each start, find the nearest end within match_win
        assert isinstance(vent_end, TsTable)
        id_vars = vent_start.id_vars
        idx_var = vent_start.index_var
        end_idx = vent_end.index_var

        # R shifts end times back by 1 minute before the rolling join to
        # prevent same-time start/end matches and to extend the effective
        # match window by 1 minute.  We replicate this by shifting the
        # join key while keeping the original end time for duration calc.
        sub_interval = vent_start.interval
        end_renamed = end_df.with_columns(
            pl.col(end_idx).alias("__orig_end_time__"),
            (pl.col(end_idx) - sub_interval).alias("__end_time__"),
        ).drop([end_idx, "vent_end"])

        # Sort both by id + time
        start_sorted = start_df.sort(id_vars + [idx_var])
        end_sorted = end_renamed.sort(id_vars + ["__end_time__"])

        # For each start, find the closest end >= start within match_win
        start_with_key = start_sorted.with_columns(pl.col(idx_var).alias("__start_time__"))
        joined = start_with_key.join_asof(
            end_sorted,
            left_on=idx_var,
            right_on="__end_time__",
            by=id_vars,
            strategy="forward",
            tolerance=match_win,
        )

        # Calculate duration — matching R's calc_dur(start, end):
        #   if no end matched: start_time + match_win  (absolute time)
        #   if end matched:    original_end_time - start_time (relative duration)
        # R stores this mixed value as the dur_var.  The absolute-time form
        # for unmatched starts means that starts far before admission produce
        # small/negative "durations" that get filtered by min_length.
        # Note: __end_time__ is the shifted key; __orig_end_time__ is the
        # actual end time used for duration calculation.
        match_win_us = int(match_win.total_seconds() * 1_000_000)
        joined = joined.with_columns(
            pl.when(pl.col("__end_time__").is_null())
            .then(pl.col("__start_time__") + pl.duration(microseconds=match_win_us))
            .otherwise(pl.col("__orig_end_time__") - pl.col("__start_time__"))
            .alias("vent_dur")
        )

        # Filter by min_length
        min_length_us = int(min_length.total_seconds() * 1_000_000)
        joined = joined.filter(pl.col("vent_dur") >= pl.duration(microseconds=min_length_us))

        # Clean up: keep only [id_vars, index_var, vent_dur]
        drop_cols = ["vent_start", "__start_time__", "__end_time__", "__orig_end_time__"]
        drop_cols = [c for c in drop_cols if c in joined.columns]
        result_df = joined.drop(drop_cols)

        return _vent_window_finalize(result_df, vent_start, final_int)

    # Fallback: return empty table
    proto = vent_start if isinstance(vent_start, TsTable) else mech_vent
    if isinstance(proto, TsTable):
        result_interval = final_int if final_int is not None else proto.interval
        empty_df = (
            proto.df.head(0)
            .drop([c for c in ["vent_start", "vent_end", "mech_vent"] if c in proto.columns])
            .with_columns(
                pl.lit(True).alias("vent_window"),
            )
        )
        return TsTable(
            empty_df,
            id_vars=proto.id_vars,
            index_var=proto.index_var,
            interval=result_interval,
            bin_mode=proto.bin_mode,
            validate=False,
        )
    return proto.head(0).with_columns(pl.lit(True).alias("vent_window"))


def urine24(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    min_win: timedelta = timedelta(hours=12),
) -> TsTable | IdTable | pl.DataFrame:
    """24-hour urine output: fill_gaps → sliding window sum.

    Each stay gets a grid from its first to its last observation. An empty
    ``TsTable`` input gives an empty ``urine24`` table (Float64) with the input's
    metadata; a non-time-series input is returned with the column renamed.

    R: callback-cncpt.R:446-480
    R's slide() is reimplemented here with Polars window expressions.
    """
    from pricu.core.tables import TsTable
    from pricu.core.ts_utils import _temporary_column_names

    res = collect_dots(["urine"], sub_tables, merge=True)

    if not isinstance(res, TsTable):
        # Non-time-series: just rename
        return res.rename({"urine": "urine24"})

    ival = res.interval
    id_vars = res.id_vars
    idx_var = res.index_var

    if len(res) == 0:
        return TsTable(
            res.df.drop("urine").with_columns(pl.lit(None, dtype=pl.Float64).alias("urine24")),
            id_vars=id_vars,
            index_var=idx_var,
            interval=ival,
            bin_mode=res.bin_mode,
            validate=False,
        )

    # Parameters
    min_steps = int(-(-min_win.total_seconds() // ival.total_seconds()))  # ceiling division
    step_factor = timedelta(hours=24).total_seconds() / ival.total_seconds()

    # Fill gaps per patient: one grid row per (id, min + k * ival) from the first
    # to the last observation of the stay. (ricu 0.6.3 passes collapse()'s
    # duration column to fill_gaps() as the absolute grid end by mistake.)
    ival_us = ival // timedelta(microseconds=1)
    t_us = pl.col(idx_var).dt.total_microseconds()
    (
        lo_col,
        hi_col,
        n_col,
        k_col,
        pos_col,
        block_col,
        head_col,
        tail_col,
        total_col,
        win_len_col,
    ) = _temporary_column_names(
        res.df.columns,
        "__lo__",
        "__hi__",
        "__n__",
        "__k__",
        "__pos__",
        "__blk__",
        "__head__",
        "__tail__",
        "__total__",
        "__win_len__",
    )
    bounds = (
        res.df.group_by(id_vars, maintain_order=True)
        .agg(t_us.min().alias(lo_col), t_us.max().alias(hi_col))
        .with_columns(((pl.col(hi_col) - pl.col(lo_col)) // ival_us + 1).alias(n_col))
    )

    # Left-join the observations onto the grid (observations off the grid are
    # dropped).
    grid = (
        bounds.with_columns(pl.int_ranges(0, pl.col(n_col)).alias(k_col))
        .explode(k_col)
        .select(
            id_vars
            + [(pl.col(lo_col) + pl.col(k_col) * ival_us).cast(pl.Duration("us")).alias(idx_var)]
        )
    )
    filled_df = grid.join(res.df, on=id_vars + [idx_var], how="left").sort(
        id_vars + [idx_var], maintain_order=True
    )

    # Sliding window sum: 24h window
    # R's slide(before=24h, after=0) uses closed interval [t-24h, t],
    # which includes both endpoints: 24h/1h + 1 = 25 steps at 1h interval.
    window_steps = int(timedelta(hours=24).total_seconds() / ival.total_seconds()) + 1

    # Window = the last `window_steps` grid rows of the patient (fewer at the
    # start of a stay). Nulls count towards the window length but not the sum.
    #
    # The window sum is built from sequential partial sums inside blocks of
    # `window_steps` rows (two-block / "van Herk" scheme) rather than with
    # rolling_sum: a window [s, i] is the tail of the block holding s plus the
    # head of the block holding i. Unlike a running add/subtract sum this
    # never subtracts, so a window of all zeros (e.g. anuria) sums to exactly
    # 0.0, and large earlier values cannot leave rounding residue in later
    # windows. For non-negative inputs such as urine, each result matches a
    # plain sequential sum of the window up to floating-point rounding.
    wsteps = window_steps
    pos = pl.int_range(pl.len()).over(id_vars)  # row number within the patient
    block_keys = [*id_vars, block_col]
    urine = pl.col("urine").cast(pl.Float64).fill_null(0.0)
    win_start = pl.col(pos_col) - (wsteps - 1)
    result_df = (
        filled_df.with_columns(pos.alias(pos_col))
        .with_columns((pl.col(pos_col) // wsteps).alias(block_col))
        .with_columns(
            urine.cum_sum().over(block_keys).alias(head_col),
            urine.cum_sum(reverse=True).over(block_keys).alias(tail_col),
        )
        .with_columns(
            # window starts a block (or is cut off by the stay start): head only;
            # otherwise tail of the previous block (row i - wsteps + 1) + head
            pl.when((win_start <= 0) | (win_start % wsteps == 0))
            .then(pl.col(head_col))
            .otherwise(pl.col(tail_col).shift(wsteps - 1) + pl.col(head_col))
            .alias(total_col),
            pl.min_horizontal(pl.col(pos_col) + 1, pl.lit(wsteps)).alias(win_len_col),
        )
        .with_columns(
            pl.when(pl.col(win_len_col) < min_steps)
            .then(None)
            .otherwise(pl.col(total_col) * step_factor / pl.col(win_len_col))
            .cast(pl.Float64)
            .alias("urine24")
        )
        .drop("urine", pos_col, block_col, head_col, tail_col, total_col, win_len_col)
    )

    return TsTable(
        result_df,
        id_vars=id_vars,
        index_var=idx_var,
        interval=ival,
        bin_mode=res.bin_mode,
        validate=False,
    )


# =========================================================================
# TIER 4A: SOFA sub-component callbacks
# =========================================================================


def sofa_coag(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """SOFA coagulation component: 4 - findInterval(plt, [20,50,100,150]).

    R: callback-sofa.R:201-203
    """
    res = collect_dots(["plt"], sub_tables)
    assert not isinstance(res, dict)

    # R: 4L - findInterval(x, c(20, 50, 100, 150))
    # findInterval(x, c(20,50,100,150)) gives 0..4 for bins
    # Score = 4 - index: plt<20→4, 20-49→3, 50-99→2, 100-149→1, >=150→0
    score_expr = (
        pl.when(pl.col("plt").is_null())
        .then(pl.lit(None, dtype=pl.Int32))
        .when(pl.col("plt") < 20)
        .then(pl.lit(4, dtype=pl.Int32))
        .when(pl.col("plt") < 50)
        .then(pl.lit(3, dtype=pl.Int32))
        .when(pl.col("plt") < 100)
        .then(pl.lit(2, dtype=pl.Int32))
        .when(pl.col("plt") < 150)
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("sofa_coag")
    )
    return res.with_columns(score_expr).drop("plt")


def sofa_liver(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """SOFA liver component: findInterval(bili, [1.2, 2, 6, 12]).

    R: callback-sofa.R:207-209
    """
    res = collect_dots(["bili"], sub_tables)
    assert not isinstance(res, dict)

    # findInterval(x, c(1.2,2,6,12)): <1.2→0, 1.2-1.9→1, 2-5.9→2, 6-11.9→3, >=12→4
    score_expr = (
        pl.when(pl.col("bili").is_null())
        .then(pl.lit(None, dtype=pl.Int32))
        .when(pl.col("bili") < 1.2)
        .then(pl.lit(0, dtype=pl.Int32))
        .when(pl.col("bili") < 2)
        .then(pl.lit(1, dtype=pl.Int32))
        .when(pl.col("bili") < 6)
        .then(pl.lit(2, dtype=pl.Int32))
        .when(pl.col("bili") < 12)
        .then(pl.lit(3, dtype=pl.Int32))
        .otherwise(pl.lit(4, dtype=pl.Int32))
        .alias("sofa_liver")
    )
    return res.with_columns(score_expr).drop("bili")


def sofa_cns(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """SOFA CNS component: 4 - findInterval(gcs, [6, 10, 13, 15]).

    R: callback-sofa.R:248-250
    """
    res = collect_dots(["gcs"], sub_tables)
    assert not isinstance(res, dict)

    # 4 - findInterval(x, c(6,10,13,15)):
    # <6→4, 6-9→3, 10-12→2, 13-14→1, >=15→0
    score_expr = (
        pl.when(pl.col("gcs").is_null())
        .then(pl.lit(None, dtype=pl.Int32))
        .when(pl.col("gcs") < 6)
        .then(pl.lit(4, dtype=pl.Int32))
        .when(pl.col("gcs") < 10)
        .then(pl.lit(3, dtype=pl.Int32))
        .when(pl.col("gcs") < 13)
        .then(pl.lit(2, dtype=pl.Int32))
        .when(pl.col("gcs") < 15)
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("sofa_cns")
    )
    return res.with_columns(score_expr).drop("gcs")


def sofa_renal(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """SOFA renal component: worst of creatinine and urine thresholds.

    R: callback-sofa.R:254-275
    Score:
      crea>=5 | urine24<200 → 4
      (crea>=3.5 & crea<5) | urine24<500 → 3
      crea>=2 & crea<3.5 → 2
      crea>=1.2 & crea<2 → 1
      else → 0
    """
    cnc = ["crea", "urine24"]
    res = collect_dots(cnc, sub_tables, merge=True)

    # Add urine24 as null if the source has no urine data
    if "urine24" not in res.columns:
        res = type(res)(
            res.df.with_columns(pl.lit(None, dtype=pl.Float64).alias("urine24")),
            id_vars=res.id_vars,
            **(
                {"index_var": res.index_var, "interval": res.interval}
                if hasattr(res, "index_var")
                else {}
            ),
        )

    score_expr = (
        pl.when(_is_true(pl.col("crea").ge(5)) | _is_true(pl.col("urine24").lt(200)))
        .then(pl.lit(4, dtype=pl.Int32))
        .when(
            (_is_true(pl.col("crea").ge(3.5)) & _is_true(pl.col("crea").lt(5)))
            | _is_true(pl.col("urine24").lt(500))
        )
        .then(pl.lit(3, dtype=pl.Int32))
        .when(_is_true(pl.col("crea").ge(2)) & _is_true(pl.col("crea").lt(3.5)))
        .then(pl.lit(2, dtype=pl.Int32))
        .when(_is_true(pl.col("crea").ge(1.2)) & _is_true(pl.col("crea").lt(2)))
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("sofa_renal")
    )
    result = res.with_columns(score_expr)
    return _drop_sub_cols(result, cnc)


# =========================================================================
# TIER 4B: GCS callback
# =========================================================================


def gcs(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    valid_win: timedelta = timedelta(hours=6),
    sed_impute: str = "max",
    set_na_max: bool = True,
) -> TsTable | IdTable:
    """Glasgow Coma Scale: LOCF imputation + sedation handling.

    R: callback-cncpt.R:363-436

    Steps:
    1. Merge egcs/vgcs/mgcs/tgcs, separate out ett_gcs (sedation indicator)
    2. slide(locf, before=valid_win) on all 4 component columns
    3. Sedation: where sedated, set tgcs=15 (default sed_impute="max")
    4. Fill null components with max values (egcs=4, vgcs=5, mgcs=6)
    5. tgcs = egcs + vgcs + mgcs where tgcs is null
    6. Fill remaining null tgcs with 15

    Components without a time column raise a ValueError, as ricu has no
    definition for them; empty components give an empty score.
    """
    from pricu.core.tables import TsTable, WinTable, _snap_duration_expr
    from pricu.core.ts_utils import _temporary_column_names, align_join_keys, check_join_keys
    from pricu.core.ts_utils import locf as _locf
    from pricu.core.ts_utils import slide as _slide

    cnc = ["egcs", "vgcs", "mgcs", "tgcs", "ett_gcs"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    # Separate sedation indicator
    sed = tables["ett_gcs"]

    # Merge the 4 component tables
    comp_tables = [tables[c] for c in cnc[:4]]
    res = _merge_tables(comp_tables)
    # Name of the sedation flag inside the result; collision-free against the
    # score and the sedation columns, so that even a table with a column called
    # ett_gcs keeps its own columns.
    sed_other = [c for c in sed.df.columns if c != "ett_gcs"]
    sed_flag = _temporary_column_names([*res.df.columns, *sed_other], "ett_gcs")[0]

    # Like ricu, the score is defined for time series only: ricu's gcs asserts
    # on the interval of its inputs, which tables without a time column lack.
    # Empty inputs still give an empty score so that sources without any
    # GCS items load.
    if not isinstance(res, TsTable) and len(res) > 0:
        raise ValueError(
            "gcs needs time-series components (tables with a time column); "
            "got tables without a time column"
        )

    # A non-empty sedation table must be joinable to the scores whatever its
    # values or the score shape are, so check its keys before any
    # value-dependent branch (a score table without a time column cannot take
    # a time series).  An empty table has nothing to join and is ignored.
    if sed_impute != "none" and len(sed) > 0 and "ett_gcs" in sed.columns:
        check_join_keys(
            sed.id_vars,
            getattr(sed, "index_var", None),
            res.id_vars,
            getattr(res, "index_var", None),
        )

    if not isinstance(res, TsTable):
        # Empty components without a time column: an empty score.
        new_df = res.df
        if "tgcs" not in new_df.columns:
            new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("tgcs"))
        new_df = new_df.rename({"tgcs": "gcs"})
        drop = [c for c in ["egcs", "vgcs", "mgcs", "ett_gcs"] if c in new_df.columns]
        return _rebuild(res, new_df.drop(drop))

    if len(res) == 0:
        new_df = res.df.select(res.meta_vars())
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("gcs"))
        return _rebuild(res, new_df)

    # slide(locf, before=valid_win) on the 4 components
    comp_cols = [c for c in ["egcs", "vgcs", "mgcs", "tgcs"] if c in res.columns]
    agg_map = dict.fromkeys(comp_cols, _locf)
    res = _slide(res, agg_map, before=valid_win)

    # Sedation handling
    if sed_impute != "none":
        # Filter sed to TRUE rows
        sed_col = "ett_gcs"
        if len(sed) > 0 and sed_col in sed.columns:
            sed_true = sed.df.filter(_is_true(pl.col(sed_col)))

            # Expand if WinTable
            if isinstance(sed, WinTable):
                # ett_gcs derives from mech_vent, a win_tbl that R loads on a
                # 1-minute grid (as_win_tbl(interval=mins(1L))), so its window
                # starts need not align with the score interval.  R's
                # load_concepts loads every rec sub-concept at the *target*
                # interval, and change_interval snaps each window start down
                # to that grid before the gcs callback expands it.  We do the
                # same; otherwise expand() steps off-grid (e.g. from a 20-min
                # start), the sedation flag never lands on the hourly score
                # grid, tgcs is not imputed and sofa_cns comes out too high.
                grid_interval = interval or res.interval
                if grid_interval is not None and sed.interval != grid_interval:
                    sed = WinTable(
                        sed.df.with_columns(
                            _snap_duration_expr(
                                sed.index_var,
                                int(grid_interval.total_seconds() * 1_000_000),
                                sed.bin_mode,
                            )
                        ),
                        id_vars=sed.id_vars,
                        index_var=sed.index_var,
                        dur_var=sed.dur_var,
                        interval=grid_interval,
                        bin_mode=sed.bin_mode,
                        units=sed.units,
                        validate=False,
                    )
                sed_expanded = sed.expand()
                meta = sed_expanded.meta_vars()
                sed_true = sed_expanded.df.group_by(meta, maintain_order=True).agg(
                    pl.col(sed_col).any()
                )
                sed_true = sed_true.filter(_is_true(pl.col(sed_col)))

            if sed_true.height > 0:
                # Merge sedation info into result.  The sedation time column
                # may be named differently from the score's, so align it
                # explicitly; the keys are deduplicated so the join cannot
                # multiply score rows.
                sed_keys, join_on = align_join_keys(
                    sed_true.rename({sed_col: sed_flag}),
                    sed.id_vars,
                    getattr(sed, "index_var", None),
                    res.id_vars,
                    res.index_var,
                    [sed_flag],
                )
                sed_keys = sed_keys.unique(subset=join_on)
                res = _rebuild(res, res.df.join(sed_keys, on=join_on, how="left"))

    # Apply sedation imputation
    if sed_impute == "max" and sed_flag in res.columns:
        # Where sedated, set tgcs = 15
        if "tgcs" in res.columns:
            res = _rebuild(
                res,
                res.df.with_columns(
                    pl.when(_is_true(pl.col(sed_flag)))
                    .then(pl.lit(15.0))
                    .otherwise(pl.col("tgcs"))
                    .alias("tgcs")
                ),
            )
    elif sed_impute == "verb" and sed_flag in res.columns:
        # Set vgcs=5, tgcs=NA where sedated
        if "vgcs" in res.columns and "tgcs" in res.columns:
            res = _rebuild(
                res,
                res.df.with_columns(
                    pl.when(_is_true(pl.col(sed_flag)))
                    .then(pl.lit(5.0))
                    .otherwise(pl.col("vgcs"))
                    .alias("vgcs"),
                    pl.when(_is_true(pl.col(sed_flag)))
                    .then(pl.lit(None, dtype=pl.Float64))
                    .otherwise(pl.col("tgcs"))
                    .alias("tgcs"),
                ),
            )

    # set_na_max: fill null components with max values
    if set_na_max:
        fill_map = {"egcs": 4.0, "vgcs": 5.0, "mgcs": 6.0}
        fill_exprs = []
        for col, max_val in fill_map.items():
            if col in res.columns:
                fill_exprs.append(pl.col(col).fill_null(max_val).alias(col))
        if fill_exprs:
            res = res.with_columns(fill_exprs)

    # tgcs = egcs + vgcs + mgcs where tgcs is null
    comp_present = [c for c in ["egcs", "vgcs", "mgcs"] if c in res.columns]
    if "tgcs" in res.columns and comp_present:
        sum_expr = pl.sum_horizontal(*[pl.col(c) for c in comp_present])
        res = _rebuild(
            res,
            res.df.with_columns(
                pl.when(pl.col("tgcs").is_null())
                .then(sum_expr)
                .otherwise(pl.col("tgcs"))
                .alias("tgcs")
            ),
        )

    # set_na_max for tgcs
    if set_na_max and "tgcs" in res.columns:
        res = res.with_columns(pl.col("tgcs").fill_null(15.0))

    # Rename tgcs → gcs, drop component columns
    new_df = res.df
    if "tgcs" in new_df.columns:
        new_df = new_df.rename({"tgcs": "gcs"})
    drop_cols = [c for c in ["egcs", "vgcs", "mgcs", sed_flag] if c in new_df.columns]
    if drop_cols:
        new_df = new_df.drop(drop_cols)

    return _rebuild(res, new_df)


# =========================================================================
# TIER 4C: Clinical score callbacks (sirs, qsofa, news, mews)
# =========================================================================


def sirs_score(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    win_length: timedelta = timedelta(hours=24),
) -> TsTable | IdTable:
    """SIRS score: temp, hr, resp/pco2, wbc/bnd → 4 binary criteria.

    R: callback-scores.R:17-51
    """
    cnc = ["temp", "hr", "resp", "wbc", "pco2", "bnd"]

    def score_fns() -> list:
        # temp: <36 | >38 → 1, else 0
        tmpe = (
            pl.when(pl.col("temp").is_null())
            .then(pl.lit(None, dtype=pl.Int32))
            .when(pl.col("temp").lt(36) | pl.col("temp").gt(38))
            .then(pl.lit(1, dtype=pl.Int32))
            .otherwise(pl.lit(0, dtype=pl.Int32))
            .alias("temp")
        )
        # hr: >90 → 1
        hrat = (
            pl.when(pl.col("hr").is_null())
            .then(pl.lit(None, dtype=pl.Int32))
            .when(pl.col("hr").gt(90))
            .then(pl.lit(1, dtype=pl.Int32))
            .otherwise(pl.lit(0, dtype=pl.Int32))
            .alias("hr")
        )
        # resp>20 | pco2<32 → 1
        rspi = (
            pl.when(pl.col("resp").is_null() & pl.col("pco2").is_null())
            .then(pl.lit(None, dtype=pl.Int32))
            .when(_is_true(pl.col("resp").gt(20)) | _is_true(pl.col("pco2").lt(32)))
            .then(pl.lit(1, dtype=pl.Int32))
            .otherwise(pl.lit(0, dtype=pl.Int32))
            .alias("resp")
        )
        # wbc<4 | wbc>12 | bnd>10 → 1
        wbcn = (
            pl.when(pl.col("wbc").is_null() & pl.col("bnd").is_null())
            .then(pl.lit(None, dtype=pl.Int32))
            .when(
                _is_true(pl.col("wbc").lt(4))
                | _is_true(pl.col("wbc").gt(12))
                | _is_true(pl.col("bnd").gt(10))
            )
            .then(pl.lit(1, dtype=pl.Int32))
            .otherwise(pl.lit(0, dtype=pl.Int32))
            .alias("wbc")
        )
        return [tmpe, hrat, rspi, wbcn]

    from pricu.core.ts_utils import locf as _locf
    from pricu.core.ts_utils import slide as _slide

    res = collect_dots(cnc, sub_tables, merge=True)

    if not hasattr(res, "index_var") or len(res) == 0:
        new_df = res.df.select([c for c in res.columns if c not in cnc])
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("sirs"))
        return _rebuild(res, new_df)

    # slide(locf) on all 6 concept columns
    cols = [c for c in cnc if c in res.columns]
    agg_map = dict.fromkeys(cols, _locf)
    res = _slide(res, agg_map, before=win_length)

    # Apply scoring (replaces temp/hr/resp/wbc columns, drops pco2/bnd)
    new_df = res.df
    for expr in score_fns():
        new_df = new_df.with_columns(expr)
    # Drop pco2 and bnd (they were only used for scoring)
    new_df = new_df.drop([c for c in ["pco2", "bnd"] if c in new_df.columns])

    # Sum the 4 scored components
    scored = [c for c in ["temp", "hr", "resp", "wbc"] if c in new_df.columns]
    new_df = new_df.with_columns(
        pl.sum_horizontal(*[pl.col(c).cast(pl.Float64).fill_null(0) for c in scored]).alias("sirs")
    )
    new_df = new_df.drop(scored)

    return _rebuild(res, new_df)


def qsofa_score(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    win_length: timedelta = timedelta(hours=24),
) -> TsTable | IdTable:
    """qSOFA score: gcs<=13, sbp<=100, resp>=22 → 3 binary criteria.

    R: callback-scores.R:55-84
    """
    from pricu.core.ts_utils import locf as _locf
    from pricu.core.ts_utils import slide as _slide

    cnc = ["gcs", "sbp", "resp"]
    res = collect_dots(cnc, sub_tables, merge=True)

    if not hasattr(res, "index_var") or len(res) == 0:
        new_df = res.df.select([c for c in res.columns if c not in cnc])
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("qsofa"))
        return _rebuild(res, new_df)

    cols = [c for c in cnc if c in res.columns]
    agg_map = dict.fromkeys(cols, _locf)
    res = _slide(res, agg_map, before=win_length)

    # Score: gcs<=13→1, sbp<=100→1, resp>=22→1
    new_df = res.df.with_columns(
        pl.when(pl.col("gcs").is_null())
        .then(pl.lit(None, dtype=pl.Int32))
        .when(_is_true(pl.col("gcs").le(13)))
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("gcs"),
        pl.when(pl.col("sbp").is_null())
        .then(pl.lit(None, dtype=pl.Int32))
        .when(_is_true(pl.col("sbp").le(100)))
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("sbp"),
        pl.when(pl.col("resp").is_null())
        .then(pl.lit(None, dtype=pl.Int32))
        .when(_is_true(pl.col("resp").ge(22)))
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("resp"),
    )

    new_df = new_df.with_columns(
        pl.sum_horizontal(*[pl.col(c).cast(pl.Float64).fill_null(0) for c in cnc]).alias("qsofa")
    )
    new_df = new_df.drop(cnc)

    return _rebuild(res, new_df)


def qsofa_score4(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """qSOFA with 4h window.

    R: callback-scores.R:94-98
    """
    res = qsofa_score(sub_tables, interval=interval, win_length=timedelta(hours=4))
    # Rename qsofa → qsofa4
    new_df = res.df.rename({"qsofa": "qsofa4"})
    return _rebuild(res, new_df)


def news_score(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    win_length: timedelta = timedelta(hours=24),
) -> TsTable | IdTable:
    """NEWS score: 7 vital signs scored via map_vals.

    R: callback-scores.R:102-139
    """
    from pricu.core.ts_utils import locf as _locf
    from pricu.core.ts_utils import map_vals as _map_vals
    from pricu.core.ts_utils import slide as _slide

    cnc = ["hr", "avpu", "supp_o2", "o2sat", "temp", "sbp", "resp"]
    res = collect_dots(cnc, sub_tables, merge=True)

    # Fill NA supp_o2 with FALSE (R: res[is.na(supp_o2), supp_o2 := FALSE])
    if "supp_o2" in res.columns:
        res = res.with_columns(pl.col("supp_o2").fill_null(False))

    if not hasattr(res, "index_var") or len(res) == 0:
        new_df = res.df.select([c for c in res.columns if c not in cnc])
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("news"))
        return _rebuild(res, new_df)

    # slide(locf)
    cols = [c for c in cnc if c in res.columns]
    agg_map = dict.fromkeys(cols, _locf)
    res = _slide(res, agg_map, before=win_length)

    # Scoring functions (from R)
    resp_fn = _map_vals([3, 1, 0, 2, 3], [8, 11, 20, 24])
    o2_sat_fn = _map_vals([3, 2, 1, 0], [91, 93, 95])
    temp_fn = _map_vals([3, 1, 0, 1, 2], [35, 36, 38, 39])
    sys_bp_fn = _map_vals([3, 2, 1, 0, 3], [90, 100, 110, 219])
    heart_fn = _map_vals([3, 1, 0, 1, 2, 3], [40, 50, 90, 110, 130])

    new_df = res.df

    # Apply map_vals scoring for numeric columns
    for col_name, fn in [
        ("hr", heart_fn),
        ("o2sat", o2_sat_fn),
        ("temp", temp_fn),
        ("sbp", sys_bp_fn),
        ("resp", resp_fn),
    ]:
        if col_name in new_df.columns:
            scored = fn(new_df[col_name])
            new_df = new_df.with_columns(scored.alias(col_name))

    # supp_o2: TRUE → 2, FALSE → 0
    if "supp_o2" in new_df.columns:
        new_df = new_df.with_columns(
            pl.when(_is_true(pl.col("supp_o2")))
            .then(pl.lit(2, dtype=pl.Int32))
            .otherwise(pl.lit(0, dtype=pl.Int32))
            .alias("supp_o2")
        )

    # avpu: "A" → 0, else → 3
    if "avpu" in new_df.columns:
        new_df = new_df.with_columns(
            pl.when(pl.col("avpu").is_null())
            .then(pl.lit(None, dtype=pl.Int32))
            .when(pl.col("avpu") == "A")
            .then(pl.lit(0, dtype=pl.Int32))
            .otherwise(pl.lit(3, dtype=pl.Int32))
            .alias("avpu")
        )

    # Sum
    scored_cols = [c for c in cnc if c in new_df.columns]
    new_df = new_df.with_columns(
        pl.sum_horizontal(*[pl.col(c).cast(pl.Float64).fill_null(0) for c in scored_cols]).alias(
            "news"
        )
    )
    new_df = new_df.drop(scored_cols)

    return _rebuild(res, new_df)


def mews_score(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    win_length: timedelta = timedelta(hours=24),
) -> TsTable | IdTable:
    """MEWS score: 5 vital signs scored via map_vals.

    R: callback-scores.R:144-178
    """
    from pricu.core.ts_utils import locf as _locf
    from pricu.core.ts_utils import map_vals as _map_vals
    from pricu.core.ts_utils import slide as _slide

    cnc = ["hr", "avpu", "temp", "sbp", "resp"]
    res = collect_dots(cnc, sub_tables, merge=True)

    if not hasattr(res, "index_var") or len(res) == 0:
        new_df = res.df.select([c for c in res.columns if c not in cnc])
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("mews"))
        return _rebuild(res, new_df)

    cols = [c for c in cnc if c in res.columns]
    agg_map = dict.fromkeys(cols, _locf)
    res = _slide(res, agg_map, before=win_length)

    # Scoring (from R)
    sys_bp_fn = _map_vals([3, 2, 1, 0, 2], [70, 80, 100, 199])
    heart_fn = _map_vals([2, 1, 0, 1, 2, 3], [40, 50, 100, 110, 129])
    resp_fn = _map_vals([2, 0, 1, 2, 3], [9, 14, 20, 29])
    temp_fn = _map_vals([2, 0, 2], [35, 38.4])

    new_df = res.df

    for col_name, fn in [
        ("hr", heart_fn),
        ("temp", temp_fn),
        ("sbp", sys_bp_fn),
        ("resp", resp_fn),
    ]:
        if col_name in new_df.columns:
            scored = fn(new_df[col_name])
            new_df = new_df.with_columns(scored.alias(col_name))

    # avpu: A→0, V→1, P→2, U→3 (R: setNames(c(0,1,2,3), c("A","V","P","U"))[x])
    if "avpu" in new_df.columns:
        new_df = new_df.with_columns(
            pl.when(pl.col("avpu").is_null())
            .then(pl.lit(None, dtype=pl.Int32))
            .when(pl.col("avpu") == "A")
            .then(pl.lit(0, dtype=pl.Int32))
            .when(pl.col("avpu") == "V")
            .then(pl.lit(1, dtype=pl.Int32))
            .when(pl.col("avpu") == "P")
            .then(pl.lit(2, dtype=pl.Int32))
            .when(pl.col("avpu") == "U")
            .then(pl.lit(3, dtype=pl.Int32))
            .otherwise(pl.lit(None, dtype=pl.Int32))
            .alias("avpu")
        )

    scored_cols = [c for c in cnc if c in new_df.columns]
    new_df = new_df.with_columns(
        pl.sum_horizontal(*[pl.col(c).cast(pl.Float64).fill_null(0) for c in scored_cols]).alias(
            "mews"
        )
    )
    new_df = new_df.drop(scored_cols)

    return _rebuild(res, new_df)


# =========================================================================
# TIER 4D: SOFA composite
# =========================================================================


def sofa_score(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    win_length: timedelta = timedelta(hours=24),
    max_grid_span: timedelta | None | _Unset = _UNSET,
) -> TsTable | IdTable | pl.DataFrame:
    """SOFA composite score: merge 6 components → fill_gaps → slide(max) → sum.

    R: callback-sofa.R:79-130

    ``max_grid_span`` overrides the per-patient :meth:`TsTable.fill_gaps` span
    cap (threaded from ``extract_ts``/``load_concepts``); pass ``None`` to build
    the full ``[min, max]`` grid like R's uncapped ``fill_gaps``.
    """
    from pricu.core.ts_utils import max_or_na as _max_or_na
    from pricu.core.ts_utils import slide as _slide

    cnc = ["sofa_resp", "sofa_coag", "sofa_liver", "sofa_cardio", "sofa_cns", "sofa_renal"]
    res = collect_dots(cnc, sub_tables, merge=True)

    if not hasattr(res, "index_var") or len(res) == 0:
        new_df = res.df.select([c for c in res.columns if c not in cnc])
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("sofa"))
        return _rebuild(res, new_df)

    # fill_gaps (respects caller's max_grid_span override when provided)
    res = res.fill_gaps(max_grid_span)

    # slide(max_or_na, before=win_length) on each component
    cols = [c for c in cnc if c in res.columns]
    agg_map = dict.fromkeys(cols, _max_or_na)
    res = _slide(res, agg_map, before=win_length)

    # rowSums(na.rm=TRUE) — treat NA as 0
    return res.with_columns(
        pl.sum_horizontal(*[pl.col(c).cast(pl.Float64).fill_null(0) for c in cols]).alias("sofa")
    ).drop(cols)


def sofa_score4(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    max_grid_span: timedelta | None | _Unset = _UNSET,
) -> TsTable | IdTable | pl.DataFrame:
    """SOFA with 4h window.

    R: callback-sofa.R:140-144
    """
    res = sofa_score(
        sub_tables,
        interval=interval,
        win_length=timedelta(hours=4),
        max_grid_span=max_grid_span,
    )
    return res.rename({"sofa": "sofa4"})


# =========================================================================
# TIER 4E: vaso60 + pafi/safi
# =========================================================================


def vaso60(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    max_gap: timedelta = timedelta(minutes=5),
) -> TsTable | IdTable:
    """Vasopressor administration filtered to >=1h windows.

    R: callback-cncpt.R:488-544

    1. Separate _rate and _dur sub-concepts
    2. dur → compute end time → merge_ranges(max_gap) → filter ≥1h
    3. Non-equi join: rate rows within merged duration windows
    4. Aggregate(max) + change_interval
    """
    from pricu.core.tables import TsTable
    from pricu.core.ts_utils import merge_ranges as _merge_ranges

    # R collects with pattern matching: rate = "_rate$", dur = "_dur$"
    # We need to find rate and dur sub-concepts from the sub_tables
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
        # An empty result still carries the caller's interval (as the non-empty
        # path does after change_interval). _rebuild(rate_tbl, ...) would keep the
        # sub-concept interval (e.g. the 1 min of *60 concepts), and extract_ts
        # would then build a 1 min grid instead of the requested one.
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

    # Compute end time = index + dur.  dur_col may be Duration (add directly)
    # or Float64 in minutes (concept pipeline converts Duration→Float64 as
    # total_microseconds / 60_000_000, i.e. minutes).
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

    # Step 3: Non-equi join — rate rows where rate.time >= dur.start AND rate.time <= dur.end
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


def _match_fio2(
    tables: dict[str, IdTable | TsTable],
    match_win: timedelta,
    fix_na_fio2: bool,
    o2_var: str,
    fio2_var: str = "fio2",
) -> TsTable | IdTable:
    """Match O2 measurement to FiO2 via bidirectional rolling join.

    R: callback-cncpt.R:232-272 (match_fio2 with mode="match_vals")
    """
    from pricu.core.tables import TsTable

    o2_tbl = tables[o2_var]
    fio2_tbl = tables[fio2_var]

    if not isinstance(o2_tbl, TsTable) or not isinstance(fio2_tbl, TsTable):
        res = _merge_tables([o2_tbl, fio2_tbl])
        if fix_na_fio2 and fio2_var in res.columns:
            res = res.with_columns(pl.col(fio2_var).fill_null(21.0))
        return res

    id_vars = o2_tbl.id_vars
    idx_var = o2_tbl.index_var
    fio2_idx = fio2_tbl.index_var

    # Align index names
    fio2_df = fio2_tbl.df
    if fio2_idx != idx_var:
        fio2_df = fio2_df.rename({fio2_idx: idx_var})

    # R's match_vals mode: bidirectional rolling join
    # Part 1: o2[fio2, roll=match_win] — for each fio2 row, find nearest o2
    # Part 2: fio2[o2, roll=match_win] — for each o2 row, find nearest fio2
    # Then rbind + unique

    o2_sorted = o2_tbl.df.sort(id_vars + [idx_var])
    fio2_sorted = fio2_df.sort(id_vars + [idx_var])

    # Join 1: o2 rows matched to nearest fio2 (backward)
    join1 = o2_sorted.join_asof(
        fio2_sorted,
        on=idx_var,
        by=id_vars,
        strategy="backward",
        tolerance=match_win,
    )

    # Join 2: fio2 rows matched to nearest o2 (backward)
    join2 = fio2_sorted.join_asof(
        o2_sorted,
        on=idx_var,
        by=id_vars,
        strategy="backward",
        tolerance=match_win,
    )

    # rbind + unique
    combined = pl.concat([join1, join2], how="diagonal_relaxed")
    meta = id_vars + [idx_var]
    combined = combined.unique(subset=meta, maintain_order=True)

    # Fix NA fio2
    if fix_na_fio2 and fio2_var in combined.columns:
        combined = combined.with_columns(pl.col(fio2_var).fill_null(21.0))

    return TsTable(
        combined,
        id_vars=id_vars,
        index_var=idx_var,
        interval=o2_tbl.interval,
        bin_mode=o2_tbl.bin_mode,
        units=_carry_units(combined, o2_tbl, fio2_tbl),
        validate=False,
    )


def pafi(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    match_win: timedelta = timedelta(hours=2),
    fix_na_fio2: bool = True,
) -> TsTable | IdTable:
    """PaO2/FiO2 ratio with FiO2 matching.

    R: callback-cncpt.R:192-209
    """
    cnc = ["po2", "fio2"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    res = _match_fio2(tables, match_win, fix_na_fio2, "po2", "fio2")

    # Filter to rows where both po2 and fio2 are non-null and fio2 != 0
    new_df = res.df.filter(
        pl.col("po2").is_not_null() & pl.col("fio2").is_not_null() & pl.col("fio2").ne(0)
    )
    new_df = new_df.with_columns((100 * pl.col("po2") / pl.col("fio2")).alias("pafi"))
    new_df = new_df.drop(cnc)

    return _rebuild(res, new_df)


def safi(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    match_win: timedelta = timedelta(hours=2),
    fix_na_fio2: bool = True,
) -> TsTable | IdTable:
    """SpO2/FiO2 ratio with FiO2 matching.

    R: callback-cncpt.R:213-230
    """
    cnc = ["o2sat", "fio2"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    res = _match_fio2(tables, match_win, fix_na_fio2, "o2sat", "fio2")

    new_df = res.df.filter(
        pl.col("o2sat").is_not_null() & pl.col("fio2").is_not_null() & pl.col("fio2").ne(0)
    )
    new_df = new_df.with_columns((100 * pl.col("o2sat") / pl.col("fio2")).alias("safi"))
    new_df = new_df.drop(cnc)

    return _rebuild(res, new_df)


# =========================================================================
# TIER 4F: Sepsis + Circulatory failure
# =========================================================================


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


def sep3(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    si_lwr: timedelta = timedelta(hours=48),
    si_upr: timedelta = timedelta(hours=24),
    sofa_thresh: int = 2,
) -> TsTable | IdTable:
    """Sepsis-3: SOFA increase >=2 within suspected infection window.

    R: callback-sep3.R:128-190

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


# =========================================================================
# Concept callback registry
# =========================================================================

# Map callback name → function.
# This is separate from _NAMESPACE (item-level callbacks).
CONCEPT_CALLBACKS: dict[str, object] = {
    # Tier 1: Simple merge + arithmetic
    "bmi": bmi,
    "pf_ratio": pf_ratio,
    "rel_urine_rate": rel_urine_rate,
    "avpu": avpu,
    "norepi_equiv": norepi_equiv,
    # Tier 2: Treatment indicators
    "cf_treat_ind": cf_treat_ind,
    "anti_coag_ind": anti_coag_ind,
    "sed_ind": sed_ind,
    "pain_killer_ind": pain_killer_ind,
    "diur_ind": diur_ind,
    "blood_prod_ind": blood_prod_ind,
    # Tier 2.5: Duration-based indicators
    "vaso_ind": vaso_ind,
    # Tier 3: Medium complexity
    "vent_window": vent_window,
    "urine24": urine24,
    # Tier 4A: SOFA sub-components
    "sofa_coag": sofa_coag,
    "sofa_liver": sofa_liver,
    "sofa_cns": sofa_cns,
    "sofa_renal": sofa_renal,
    # Tier 4B: GCS
    "gcs": gcs,
    # Tier 4C: Clinical scores
    "sirs_score": sirs_score,
    "qsofa_score": qsofa_score,
    "qsofa_score4": qsofa_score4,
    "news_score": news_score,
    "mews_score": mews_score,
    # Tier 4D: SOFA composite
    "sofa_score": sofa_score,
    "sofa_score4": sofa_score4,
    # Tier 4E: vaso60 + pafi/safi
    "vaso60": vaso60,
    "pafi": pafi,
    "safi": safi,
    # Tier 4F: Sepsis + circulatory failure
    "sep3": sep3,
}


# ---------------------------------------------------------------------------
# CRAN ricu 0.6.3 vocabulary overrides
# ---------------------------------------------------------------------------
# The callbacks of five derived concepts (susp_inf, sofa_cardio, vent_ind,
# supp_o2, sofa_resp) follow ricu 0.6.3's concept vocabulary and live in
# concept_callbacks_cran.py. Imported last (after CONCEPT_CALLBACKS is fully
# built) so that module can reuse this module's helpers (collect_dots,
# _is_true, vent_window) without a real circular dependency.
from pricu.data.callbacks.concept_callbacks_cran import CRAN_OVERRIDES  # noqa: E402

CONCEPT_CALLBACKS.update(CRAN_OVERRIDES)
