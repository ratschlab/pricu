"""SOFA concept callbacks: sub-component scores and the composite score."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _align_key_dtypes, _drop_sub_cols, _rebuild
from pricu.core.tables import _UNSET, _Unset
from pricu.data.callbacks.concept_callbacks._common import _is_true, collect_dots

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable

# Weight in kg that sofa_cardio assumes for a stay without one: by sex, for another or unknown
# sex, and for a newborn. A newborn is younger than NEWBORN_BEFORE, in years.
ASSUMED_WEIGHT = {"Female": 70.0, "Male": 80.0}
ASSUMED_WEIGHT_UNKNOWN_SEX = 75.0
ASSUMED_WEIGHT_NEWBORN = 3.0
NEWBORN_BEFORE = 1 / 12


def _of_stay(df: pl.DataFrame, id_vars: list[str], table: IdTable | TsTable, col: str) -> pl.Series:
    """Value of the static *table* for the stay of each row of *df*."""
    by_stay = table.df.select(
        *(pl.col(c).alias(i) for c, i in zip(table.id_vars, id_vars, strict=True)), col
    )
    rows, by_stay = _align_key_dtypes(df.select(id_vars), by_stay, id_vars)
    rows = rows.join(by_stay, on=id_vars, how="left", validate="m:1", maintain_order="left")
    return rows[col]


def _is_newborn(df: pl.DataFrame, id_vars: list[str], age: IdTable | TsTable) -> pl.Series:
    """Whether the stay of each row of *df* is one of a newborn, False without an *age*.

    An age of 0 does not tell: it can be one in whole years, or at the birth itself where
    the time of a patient starts there.
    """
    years = _of_stay(df, id_vars, age, "_age").cast(pl.Float64)
    return years.is_between(0, NEWBORN_BEFORE, closed="none").fill_null(False)


def _assumed_weight(
    df: pl.DataFrame, id_vars: list[str], sex: IdTable | TsTable, age: IdTable | TsTable
) -> pl.Series:
    """Weight to assume for the stay of each row of *df*, by its *sex*, or for a newborn."""
    by_sex = (
        _of_stay(df, id_vars, sex, "sex")
        .cast(pl.String)
        .replace_strict(ASSUMED_WEIGHT, default=ASSUMED_WEIGHT_UNKNOWN_SEX, return_dtype=pl.Float64)
        .fill_null(ASSUMED_WEIGHT_UNKNOWN_SEX)
    )
    return by_sex.set(_is_newborn(df, id_vars, age), ASSUMED_WEIGHT_NEWBORN)


def sofa_coag(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable | pl.DataFrame:
    """SOFA coagulation component: 4 - findInterval(plt, [20,50,100,150])."""
    res = collect_dots(["plt"], sub_tables)
    assert not isinstance(res, dict)

    # R: 4L - findInterval(x, c(20, 50, 100, 150))
    # Reverse the interval index so lower platelet counts score higher.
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
    """SOFA liver component: findInterval(bili, [1.2, 2, 6, 12])."""
    res = collect_dots(["bili"], sub_tables)
    assert not isinstance(res, dict)

    # R: findInterval(x, c(1.2, 2, 6, 12))
    # Each threshold is the inclusive lower bound of the next score.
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
    """SOFA CNS component: 4 - findInterval(gcs, [6, 10, 13, 15])."""
    res = collect_dots(["gcs"], sub_tables)
    assert not isinstance(res, dict)

    # R: 4 - findInterval(x, c(6, 10, 13, 15))
    # Reverse the interval index so a lower GCS gives a higher component score.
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


def sofa_resp(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """CRAN ``sofa_resp``: SOFA respiratory score from ``pafi`` + ``vent_ind``.

    R::

        dat <- merge(pafi, expand(vent_ind, aggregate = "any"), all = TRUE)
        dat[is_true(pafi < 200) & !is_true(vent_ind), pafi := 200]
        dat$sofa_resp <- score_calc(pafi)   # <100:4 <200:3 <300:2 <400:1 else 0

    CRAN's dictionary declares ``[pafi, vent_ind]`` as sub-concepts of
    ``sofa_resp`` (R: ``callback-sofa.R``), so ``pafi`` is used as is. pricu's
    ``vent_ind`` has one row per time step, so there are no windows to expand.
    """
    cnc = ["pafi", "vent_ind"]
    merged = collect_dots(cnc, sub_tables, merge=True)
    new_df = merged.df
    if "pafi" not in new_df.columns:
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("pafi"))
    if "vent_ind" not in new_df.columns:
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Boolean).alias("vent_ind"))

    # R: dat[is_true(pafi<200) & !is_true(vent_ind), pafi := 200]
    # Without a positive ventilation indicator, this caps the respiratory score at 2.
    new_df = new_df.with_columns(
        pl.when(_is_true(pl.col("pafi").lt(200)) & ~_is_true(pl.col("vent_ind")))
        .then(pl.lit(200.0))
        .otherwise(pl.col("pafi"))
        .alias("pafi")
    )

    score_expr = (
        pl.when(_is_true(pl.col("pafi").lt(100)))
        .then(pl.lit(4, dtype=pl.Int32))
        .when(_is_true(pl.col("pafi").lt(200)))
        .then(pl.lit(3, dtype=pl.Int32))
        .when(_is_true(pl.col("pafi").lt(300)))
        .then(pl.lit(2, dtype=pl.Int32))
        .when(_is_true(pl.col("pafi").lt(400)))
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("sofa_resp")
    )
    new_df = new_df.with_columns(score_expr)

    result = _rebuild(merged, new_df)
    return _drop_sub_cols(result, cnc)


def sofa_cardio(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """CRAN ``sofa_cardio``: SOFA cardiovascular score from gated ``*60`` rates.

    R::

        cnc <- c("map", "dopa60", "norepi60", "dobu60", "epi60")
        score_calc(map, dopa, norepi, dobu, epi):
          4 if dopa>15 | epi>0.1 | norepi>0.1
          3 if dopa>5 | (0<epi<=0.1) | (0<norepi<=0.1)
          2 if (0<dopa<=5) | dobu>0
          1 if map<70
          else 0

    The ``_*60`` sub-concepts replace CRAN's ``*60`` (``vaso60`` callback: rates
    given for at least one hour). In stays with a weight they are the same. Without
    one, their rates per kg use an assumed weight (``with_assumed_weight``).
    """
    cnc = ["map", "_dopa60", "_norepi60", "_dobu60", "_epi60"]
    res = collect_dots(cnc, sub_tables, merge=True)

    score_expr = (
        pl.when(
            _is_true(pl.col("_dopa60").gt(15))
            | _is_true(pl.col("_epi60").gt(0.1))
            | _is_true(pl.col("_norepi60").gt(0.1))
        )
        .then(pl.lit(4, dtype=pl.Int32))
        .when(
            _is_true(pl.col("_dopa60").gt(5))
            | (_is_true(pl.col("_epi60").gt(0)) & _is_true(pl.col("_epi60").le(0.1)))
            | (_is_true(pl.col("_norepi60").gt(0)) & _is_true(pl.col("_norepi60").le(0.1)))
        )
        .then(pl.lit(3, dtype=pl.Int32))
        .when(
            (_is_true(pl.col("_dopa60").gt(0)) & _is_true(pl.col("_dopa60").le(5)))
            | _is_true(pl.col("_dobu60").gt(0))
        )
        .then(pl.lit(2, dtype=pl.Int32))
        .when(_is_true(pl.col("map").lt(70)))
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("sofa_cardio")
    )
    result = _rebuild(res, res.df.with_columns(score_expr))
    return _drop_sub_cols(result, cnc)


def sofa_renal(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """SOFA renal component: worst of creatinine and urine thresholds.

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


def sofa_score(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    win_length: timedelta = timedelta(hours=24),
    max_grid_span: timedelta | None | _Unset = _UNSET,
) -> TsTable | IdTable | pl.DataFrame:
    """SOFA composite score: merge 6 components → fill_gaps → slide(max) → sum.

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
    """SOFA with 4h window."""
    res = sofa_score(
        sub_tables,
        interval=interval,
        win_length=timedelta(hours=4),
        max_grid_span=max_grid_span,
    )
    return res.rename({"sofa": "sofa4"})
