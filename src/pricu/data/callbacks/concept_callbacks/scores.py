"""Clinical score concept callbacks: GCS, AVPU, SIRS, qSOFA, NEWS and MEWS."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _merge_tables, _rebuild
from pricu.data.callbacks.concept_callbacks._common import _is_true, collect_dots

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable


def gcs(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    valid_win: timedelta = timedelta(hours=6),
    sed_impute: str = "max",
    set_na_max: bool = True,
) -> TsTable | IdTable:
    """Glasgow Coma Scale: LOCF imputation + sedation handling.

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


def avpu(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """Map GCS → AVPU scale.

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


def sirs_score(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    win_length: timedelta = timedelta(hours=24),
) -> TsTable | IdTable:
    """SIRS score: temp, hr, resp/pco2, wbc/bnd → 4 binary criteria."""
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
    """qSOFA score: gcs<=13, sbp<=100, resp>=22 → 3 binary criteria."""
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
    """qSOFA with 4h window."""
    res = qsofa_score(sub_tables, interval=interval, win_length=timedelta(hours=4))
    new_df = res.df.rename({"qsofa": "qsofa4"})
    return _rebuild(res, new_df)


def news_score(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    win_length: timedelta = timedelta(hours=24),
) -> TsTable | IdTable:
    """NEWS score: 7 vital signs scored via map_vals."""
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
    """MEWS score: 5 vital signs scored via map_vals."""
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
