"""Respiratory concept callbacks: oxygenation ratios, ventilation and oxygen support."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _drop_sub_cols, _merge_tables, _rebuild
from pricu.core.tables import TsTable
from pricu.data.callbacks.concept_callbacks._common import (
    _carry_units,
    _expand_any,
    _is_true,
    collect_dots,
)

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, WinTable


def pf_ratio(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """PF ratio = 100 * po2 / fio2."""
    cnc = ["po2", "fio2"]
    res = collect_dots(cnc, sub_tables, merge=True)

    result = res.with_columns((100 * pl.col("po2") / pl.col("fio2")).alias("pf_ratio"))
    return _drop_sub_cols(result, cnc)


def vent_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    match_win: timedelta = timedelta(hours=6),
    min_length: timedelta = timedelta(minutes=30),
) -> TsTable | IdTable:
    """CRAN ``vent_ind``: ventilation window from start/end/mech_vent events.

    R (ricu 0.6.3)::

        cnc <- c("vent_start", "vent_end", "mech_vent")
        if (has_rows(mech_vent)) {
          vent_ind <- !is.na(mech_vent)              # win_tbl if mech_vent has a dur
        } else {
          # subset vent_start/vent_end to TRUE, roll-join vent_end -> vent_start
          # (roll = -match_win, join key shifted back 1 min), dur = calc_dur,
          # keep dur >= min_length, aggregate(max), vent_ind = TRUE,
          # as_win_tbl(dur_var = "vent_dur")
        }

    ``vent_window`` implements the same algorithm (same roll-join,
    ``min_length`` and ``mech_vent`` branches; R: ``callback-cncpt.R``) and only
    names its output column ``vent_window``. Reuse it and rename the column.
    The CRAN dictionary declares ``[vent_start, vent_end, mech_vent]`` as
    sub-concepts of ``vent_ind``.
    """
    result = vent_window(sub_tables, interval=interval, match_win=match_win, min_length=min_length)
    if "vent_window" in result.columns:
        new_df = result.df.rename({"vent_window": "vent_ind"})
        result = _rebuild(result, new_df)
    return result


def supp_o2(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """CRAN ``supp_o2``: supplemental O2 indicator from ``vent_ind`` + ``fio2``.

    R::

        res <- merge(fio2, expand(vent_ind, aggregate = "any"), all = TRUE)
        res$supp_o2 <- is_true(vent_ind | fio2 > 21)

    CRAN's dictionary declares ``[vent_ind, fio2]`` as sub-concepts of
    ``supp_o2`` (R: ``callback-cncpt.R``).
    """
    cnc = ["vent_ind", "fio2"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    vent_tbl = tables["vent_ind"]
    fio2_tbl = tables["fio2"]

    vent_any = _expand_any(vent_tbl, "vent_ind")

    merged = _merge_tables([fio2_tbl, vent_any])
    new_df = merged.df
    if "vent_ind" not in new_df.columns:
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Boolean).alias("vent_ind"))
    if "fio2" not in new_df.columns:
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("fio2"))

    supp_expr = _is_true(_is_true(pl.col("vent_ind")) | _is_true(pl.col("fio2").gt(21))).alias(
        "supp_o2"
    )
    new_df = new_df.with_columns(supp_expr)

    result = _rebuild(merged, new_df)
    return _drop_sub_cols(result, cnc)


def _vent_window_finalize(
    result_df: pl.DataFrame,
    proto: TsTable,
    final_int: timedelta | None,
) -> WinTable:
    """Post-process vent_window result: change_interval → aggregate(max) → WinTable.

    R flow:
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


def _match_fio2(
    tables: dict[str, IdTable | TsTable],
    match_win: timedelta,
    fix_na_fio2: bool,
    o2_var: str,
    fio2_var: str = "fio2",
) -> TsTable | IdTable:
    """Match O2 measurement to FiO2 via bidirectional rolling join.

    R: match_fio2 with mode="match_vals"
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
    """PaO2/FiO2 ratio with FiO2 matching."""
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
    """SpO2/FiO2 ratio with FiO2 matching."""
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
