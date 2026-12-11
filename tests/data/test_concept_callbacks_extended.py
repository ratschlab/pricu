"""Synthetic unit tests for concept-level callbacks.

Covers ``pf_ratio``, the input shapes of ``gcs``, the empty-input branches of the
score callbacks and the fallbacks of ``vaso60``, ``norepi_equiv`` and ``vaso_ind``.

All inputs are small hand-built tables; the expected values follow from the
formulas in the callback docstrings.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import polars as pl
import pytest

from pricu.core.tables import IdTable, TsTable
from pricu.data.callbacks import concept_callbacks as cc

H = timedelta(hours=1)
ID = "stay_id"
T = "charttime"

SubTables = dict[str, IdTable | TsTable]


def _ts(
    name: str,
    rows: list[tuple[int, float, Any]],
    dtype: Any = pl.Float64,
    *,
    interval: timedelta = H,
    idx: str = T,
    id_dtype: Any = pl.Int64,
) -> TsTable:
    """Time series table from ``(id, hours, value)`` rows."""
    df = pl.DataFrame(
        {
            ID: [r[0] for r in rows],
            idx: [timedelta(hours=r[1]) for r in rows],
            name: [r[2] for r in rows],
        },
        schema={ID: id_dtype, idx: pl.Duration("us"), name: dtype},
    )
    return TsTable(df, id_vars=[ID], index_var=idx, interval=interval)


def _id(name: str, rows: list[tuple[int, Any]], dtype: Any = pl.Float64) -> IdTable:
    df = pl.DataFrame(
        {ID: [r[0] for r in rows], name: [r[1] for r in rows]},
        schema={ID: pl.Int64, name: dtype},
    )
    return IdTable(df, id_vars=[ID])


def _rows(tbl: IdTable | TsTable, col: str) -> list[tuple[int, float, Any]]:
    """Sorted ``(id, hours, value)`` triples of a time series result."""
    idx = tbl.index_var  # type: ignore[union-attr]
    df = tbl.df.sort([ID, idx])
    return [
        (i, t.total_seconds() / 3600, v)
        for i, t, v in zip(df[ID].to_list(), df[idx].to_list(), df[col].to_list(), strict=True)
    ]


# ── Tier 1: merge + arithmetic ───────────────────────────────────────────


class TestPfRatio:
    def test_ratio_and_sub_columns_dropped(self) -> None:
        sub: SubTables = {
            "po2": _ts("po2", [(1, 0, 80.0), (1, 1, 60.0)]),
            "fio2": _ts("fio2", [(1, 0, 40.0)]),
        }
        out = cc.pf_ratio(sub)
        assert set(out.columns) == {ID, T, "pf_ratio"}
        assert _rows(out, "pf_ratio") == [(1, 0.0, pytest.approx(200.0)), (1, 1.0, None)]


class TestRelUrineRate:
    def test_divides_by_weight(self) -> None:
        sub: SubTables = {
            "urine_rate": _ts("urine_rate", [(1, 0, 100.0), (2, 0, 30.0)]),
            "weight": _ts("weight", [(1, 0, 50.0), (2, 0, 60.0)]),
        }
        out = cc.rel_urine_rate(sub)
        assert set(out.columns) == {ID, T, "rel_urine_rate"}
        assert _rows(out, "rel_urine_rate") == [
            (1, 0.0, pytest.approx(2.0)),
            (2, 0.0, pytest.approx(0.5)),
        ]


# ── Tier 2: boolean-OR indicators ────────────────────────────────────────


def _bool_tables(names: list[str], filled: dict[str, list[tuple[int, float, Any]]]) -> SubTables:
    return {n: _ts(n, filled.get(n, []), pl.Boolean) for n in names}


class TestBooleanIndicators:
    def test_sed_ind_any_of_present_columns(self) -> None:
        sub = _bool_tables(
            ["benzdia_ind", "prop_ind", "oth_sed_ind"],
            {
                "benzdia_ind": [(1, 0, True), (1, 1, False)],
                "prop_ind": [(1, 0, False), (1, 1, False)],
                "oth_sed_ind": [(1, 1, False)],
            },
        )
        out = cc.sed_ind(sub)
        assert set(out.columns) == {ID, T, "sed_ind"}
        # hour 0: one TRUE is enough; hour 1: all three FALSE
        assert _rows(out, "sed_ind") == [(1, 0.0, True), (1, 1.0, False)]

    def test_diur_ind_three_valued(self) -> None:
        sub = _bool_tables(
            ["loop_diur_ind", "oth_diur_ind"],
            {
                "loop_diur_ind": [(1, 0, True), (1, 1, False)],
                "oth_diur_ind": [(1, 2, False)],
            },
        )
        out = cc.diur_ind(sub)
        # TRUE wins over missing; FALSE with a missing partner stays missing
        assert _rows(out, "diur_ind") == [(1, 0.0, True), (1, 1.0, None), (1, 2.0, None)]

    def test_blood_prod_ind(self) -> None:
        names = ["inf_rbc_ind", "ffp_ind", "plat_ind", "inf_alb_ind"]
        sub = _bool_tables(names, {"ffp_ind": [(3, 1, True)], "plat_ind": [(3, 2, False)]})
        out = cc.blood_prod_ind(sub)
        assert _rows(out, "blood_prod_ind") == [(3, 1.0, True), (3, 2.0, None)]

    def test_cf_treat_ind(self) -> None:
        names = [
            "adh_ind",
            "dobu_ind",
            "dopa_ind",
            "epi_ind",
            "levo_ind",
            "milrin_ind",
            "norepi_ind",
            "teophyllin_ind",
        ]
        sub = _bool_tables(names, {"norepi_ind": [(1, 0, True)], "adh_ind": [(2, 0, True)]})
        out = cc.cf_treat_ind(sub)
        assert set(out.columns) == {ID, T, "cf_treat_ind"}
        assert _rows(out, "cf_treat_ind") == [(1, 0.0, True), (2, 0.0, True)]

    def test_missing_sub_concept_raises(self) -> None:
        sub = _bool_tables(["loop_diur_ind"], {})
        with pytest.raises(ValueError, match="Missing sub-concepts"):
            cc.diur_ind(sub)


# ── Empty-input branches of the score callbacks ──────────────────────────


@pytest.mark.parametrize(
    ("fn", "names", "out_col"),
    [
        (cc.sirs_score, ["temp", "hr", "resp", "wbc", "pco2", "bnd"], "sirs"),
        (cc.qsofa_score, ["gcs", "sbp", "resp"], "qsofa"),
        (cc.news_score, ["hr", "avpu", "supp_o2", "o2sat", "temp", "sbp", "resp"], "news"),
        (cc.mews_score, ["hr", "avpu", "temp", "sbp", "resp"], "mews"),
        (
            cc.sofa_score,
            ["sofa_resp", "sofa_coag", "sofa_liver", "sofa_cardio", "sofa_cns", "sofa_renal"],
            "sofa",
        ),
    ],
)
def test_score_on_empty_inputs_is_empty_with_null_score(
    fn: Any, names: list[str], out_col: str
) -> None:
    dtypes = {"avpu": pl.String, "supp_o2": pl.Boolean}
    sub: SubTables = {n: _ts(n, [], dtypes.get(n, pl.Float64)) for n in names}
    out = fn(sub)
    assert len(out) == 0
    assert out_col in out.columns
    assert out.df[out_col].dtype == pl.Float64
    assert not set(names) & set(out.columns)


class TestGcsShapes:
    def test_all_empty_gives_empty_gcs(self) -> None:
        sub: SubTables = {n: _ts(n, []) for n in ["egcs", "vgcs", "mgcs", "tgcs"]}
        sub["ett_gcs"] = _ts("ett_gcs", [], pl.Boolean)
        out = cc.gcs(sub)
        assert len(out) == 0
        assert "gcs" in out.columns
        assert not {"egcs", "vgcs", "mgcs", "tgcs"} & set(out.columns)

    @pytest.mark.parametrize("tgcs", [[(1, 13.0), (2, 9.0)], []])
    def test_id_tables_raise_like_ricu(self, tgcs: list[tuple[int, float]]) -> None:
        # ricu's gcs stops at its interval check for tables without a time
        # column, so pricu raises too, with or without a recorded total
        sub: SubTables = {
            "egcs": _id("egcs", [(1, 4.0)]),
            "vgcs": _id("vgcs", [(1, 5.0)]),
            "mgcs": _id("mgcs", [(1, 6.0)]),
            "tgcs": _id("tgcs", tgcs),
            "ett_gcs": _id("ett_gcs", [], pl.Boolean),
        }
        with pytest.raises(ValueError, match="time column"):
            cc.gcs(sub, sed_impute="none")


# ── vaso60 fallbacks ─────────────────────────────────────────────────────


class TestVaso60Fallbacks:
    def test_no_duration_sub_concept(self) -> None:
        sub: SubTables = {"norepi_rate": _ts("norepi_rate", [(1, 0, 0.1)])}
        out = cc.vaso60(sub)
        assert len(out) == 0
        assert set(out.columns) == {ID, T, "norepi60"}

    def test_no_rate_sub_concept(self) -> None:
        sub: SubTables = {"norepi_dur": _ts("norepi_dur", [(1, 0, 60.0)])}
        out = cc.vaso60(sub)
        assert len(out) == 0
        assert set(out.columns) == {ID, T, "vaso60"}

    def test_empty_rate_without_interval_keeps_sub_interval(self) -> None:
        sub: SubTables = {
            "dopa_rate": _ts("dopa_rate", [], interval=timedelta(minutes=1)),
            "dopa_dur": _ts("dopa_dur", [(1, 0, 60.0)], interval=timedelta(minutes=1)),
        }
        out = cc.vaso60(sub)
        assert isinstance(out, TsTable)
        assert len(out) == 0
        assert "dopa60" in out.columns
        assert out.interval == timedelta(minutes=1)

    def test_id_table_inputs_give_empty_result(self) -> None:
        sub: SubTables = {
            "dopa_rate": _id("dopa_rate", [(1, 5.0)]),
            "dopa_dur": _id("dopa_dur", [(1, 60.0)]),
        }
        out = cc.vaso60(sub)
        assert len(out) == 0


class TestSmallFallbacks:
    def test_single_missing_sub_concept_raises(self) -> None:
        with pytest.raises(ValueError, match="'gcs' not found"):
            cc.avpu({})

    def test_norepi_equiv_all_empty(self) -> None:
        names = ["epi_rate", "norepi_rate", "dopa_rate", "adh_rate", "phn_rate"]
        out = cc.norepi_equiv({n: _ts(n, []) for n in names})
        assert len(out) == 0
        assert set(out.columns) == {ID, T, "norepi_equiv"}

    def test_vaso_ind_all_null_durations(self) -> None:
        names = ["dopa_dur", "norepi_dur", "dobu_dur", "epi_dur"]
        sub: SubTables = {n: _ts(n, []) for n in names}
        sub["epi_dur"] = _ts("epi_dur", [(1, 0, None)])
        out = cc.vaso_ind(sub)
        assert isinstance(out, TsTable)
        assert len(out) == 0
        assert set(out.columns) == {ID, T, "vaso_ind"}

    def test_vaso60_without_interval_keeps_rate_interval(self) -> None:
        m = timedelta(minutes=1)
        sub: SubTables = {
            "epi_rate": _ts("epi_rate", [(1, 10 / 60, 0.1), (1, 40 / 60, 0.2)], interval=m),
            # a different interval on the duration side: the rate's one is kept
            "epi_dur": _ts("epi_dur", [(1, 0, 90.0)], interval=H),
        }
        out = cc.vaso60(sub)
        assert isinstance(out, TsTable)
        assert out.interval == m
        assert set(out.columns) == {ID, T, "epi60"}
        df = out.df.sort(ID, out.index_var)
        assert df[out.index_var].to_list() == [10 * m, 40 * m]
        assert df["epi60"].to_list() == [pytest.approx(0.1), pytest.approx(0.2)]
