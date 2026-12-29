"""Respiratory concept callbacks: oxygenation ratios, ventilation and oxygen support."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _align_key_dtypes, _drop_sub_cols, _merge_tables, _rebuild
from pricu.data.callbacks.concept_callbacks._common import _carry_units, _is_true, collect_dots

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable, WinTable


def o2sat_lab_first(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """O2 saturation = coalesce(sao2, spo2), filtered to [50, 100]."""
    cnc = ["sao2", "spo2"]
    res = collect_dots(cnc, sub_tables, merge=True)

    # Filter bounds [50, 100]
    result = res.with_columns(pl.coalesce(pl.col("sao2"), pl.col("spo2")).alias("o2sat")).filter(
        pl.col("o2sat").is_null() | (pl.col("o2sat").ge(50) & pl.col("o2sat").le(100))
    )
    return _drop_sub_cols(result, cnc)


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
) -> TsTable | IdTable:
    """Ventilation indicator with complex per-column conditions.

    TRUE if any of:
      - airway is not NA
      - tv > 0
      - peep > 0
      - peak > 0
      - fio2 >= 22
      - etco2 > 0
      - ps > 0
      - plateau > 0
    """
    cnc = ["airway", "tv", "peep", "peak", "fio2", "etco2", "ps", "plateau"]
    res = collect_dots(cnc, sub_tables, merge=True)

    present = [c for c in cnc if c in res.columns]

    # Build condition expressions for each sub-concept
    conditions = []
    for c in present:
        if c == "airway":
            conditions.append(pl.col(c).is_not_null())
        elif c == "fio2":
            conditions.append(_is_true(pl.col(c).ge(22)))
        else:
            conditions.append(_is_true(pl.col(c).gt(0)))

    if conditions:
        vent_expr = pl.any_horizontal(*conditions).alias("vent_ind")
    else:
        vent_expr = pl.lit(False).alias("vent_ind")

    result = res.with_columns(vent_expr)
    return _drop_sub_cols(result, present)


def supp_o2(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Supplemental O2 indicator: expand(vent_window) OR fio2 > 21."""
    from pricu.core.tables import TsTable, WinTable

    cnc = ["vent_window", "fio2"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    vent_tbl = tables["vent_window"]
    fio2_tbl = tables["fio2"]

    # Expand vent_window if it's a WinTable
    if isinstance(vent_tbl, WinTable):
        vent_expanded = vent_tbl.expand()
        # Aggregate to any (True if any row is True)
        meta = vent_expanded.meta_vars()
        vent_df = vent_expanded.df.group_by(meta, maintain_order=True).agg(
            pl.col("vent_window").any()
        )
    else:
        vent_df = vent_tbl.df
        meta = vent_tbl.meta_vars()

    # Align index_var names: expanded vent_window may have a different time
    # column name (e.g. respcarestatusoffset) than fio2 (respchartoffset).
    # Rename to match fio2's index_var for a proper time-based join.
    fio2_meta = fio2_tbl.meta_vars()
    if isinstance(fio2_tbl, TsTable) and hasattr(vent_tbl, "index_var"):
        vent_idx = vent_tbl.index_var
        fio2_idx = fio2_tbl.index_var
        if vent_idx != fio2_idx and vent_idx in vent_df.columns:
            vent_df = vent_df.rename({vent_idx: fio2_idx})
            meta = [fio2_idx if c == vent_idx else c for c in meta]

    # Full outer join with fio2
    join_on = sorted(set(meta) & set(fio2_meta))
    merged_df = vent_df.join(fio2_tbl.df, on=join_on, how="full", coalesce=True)

    # supp_o2 = is_true(vent_window | fio2 > 21)
    supp_expr = _is_true(_is_true(pl.col("vent_window")) | _is_true(pl.col("fio2").gt(21))).alias(
        "supp_o2"
    )
    merged_df = merged_df.with_columns(supp_expr)
    # Keep only id_vars + index_var + supp_o2 (drop any extra columns from
    # vent_window WinTable like dur_var, starttime, respcarestatusoffset)
    ref_tbl = fio2_tbl if isinstance(fio2_tbl, TsTable) else vent_tbl
    keep = list(ref_tbl.meta_vars()) + ["supp_o2"]
    merged_df = merged_df.select([c for c in keep if c in merged_df.columns])

    if isinstance(fio2_tbl, TsTable):
        return TsTable(
            merged_df,
            id_vars=fio2_tbl.id_vars,
            index_var=fio2_tbl.index_var,
            interval=fio2_tbl.interval,
            bin_mode=fio2_tbl.bin_mode,
            validate=False,
        )
    return _rebuild(fio2_tbl, merged_df)


def _vent_window_finalize(
    result_df: pl.DataFrame,
    proto: TsTable,
    final_int: timedelta | None,
) -> WinTable:
    """Build a ``WinTable`` from ventilation durations at the sub-concept interval.

    ``result_df`` contains ``id_vars``, ``index_var`` and ``vent_dur``. Snap
    to ``final_int``, take the maximum ``vent_dur`` per time bin, and set
    ``vent_window`` to true, as in R's ``callback-cncpt.R``.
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

    # Step 2: change_interval to final_int. R floors every difftime column of a
    # ts_tbl to the new grid, vent_dur included. The table becomes a win_tbl only
    # later, so snap vent_dur the same way.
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
    """Build ventilation windows from ``mech_vent`` or from start and end events.

    When ``mech_vent`` has rows, flag its non-null entries directly. Otherwise,
    match ``vent_start`` to ``vent_end`` with a rolling join and filter by
    ``min_length``. With starts alone, use ``match_win`` as the duration.

    The start and end cases then move to the requested interval and keep the
    maximum duration per bin, as in R's ``callback-cncpt.R``.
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

        # Preserve mech_vent's WinTable so callers can expand its windows.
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

        # Shift the end join key back one minute, as in R, to exclude same-time
        # matches and extend the match window by one minute. Compute duration
        # from the original end time.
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

        # Duration as in R's calc_dur(start, end). A matched start gets the original
        # end minus the start. An unmatched start gets start_time + match_win, an
        # absolute time that R stores as the duration all the same. Starts long
        # before admission thus get small or negative durations that min_length drops.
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

    # R's match_vals matches each measurement to the other series within
    # match_win, then combines and deduplicates the two sets of pairs.

    o2_df, fio2_df = _align_key_dtypes(o2_tbl.df, fio2_df, id_vars)
    o2_sorted = o2_df.sort(id_vars + [idx_var])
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
