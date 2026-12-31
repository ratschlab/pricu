"""Synthetic unit tests for concept-level callbacks.

Covers the arithmetic and indicator callbacks (``map_imputation``, ``pf_ratio``,
``rel_urine_rate``, ``o2sat_lab_first``, the boolean-OR indicators, ``vent_ind``),
``miiv_year_correction_callback``, the input shapes of ``gcs``, the empty-input
branches of the score callbacks and the fallbacks of ``vaso60``, ``norepi_equiv`` and
``vaso_ind``.

Expected results follow the formulas in the callback docstrings.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu.core.tables import IdTable, TsTable
from pricu.data.callbacks import concept_callbacks as cc
from pricu.data.callbacks.concept_callbacks._common import _is_true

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
    idx = tbl.index_var
    df = tbl.df.sort([ID, idx])
    return [
        (i, t.total_seconds() / 3600, v)
        for i, t, v in zip(df[ID].to_list(), df[idx].to_list(), df[col].to_list(), strict=True)
    ]


# Merge and arithmetic


class TestMapImputation:
    def test_prefers_measured_map_else_formula(self) -> None:
        sub: SubTables = {
            "sbp": _ts("sbp", [(1, 0, 150.0), (1, 1, 120.0)]),
            "dbp": _ts("dbp", [(1, 0, 90.0), (1, 1, 75.0)]),
            "map_raw": _ts("map_raw", [(1, 0, 70.0)]),
        }
        out = cc.map_imputation(sub)
        assert set(out.columns) == {ID, T, "map"}
        # hour 0: measured value wins; hour 1: (120 + 2 * 75) / 3
        assert _rows(out, "map") == [(1, 0.0, 70.0), (1, 1.0, pytest.approx(90.0))]

    def test_no_row_without_a_value(self) -> None:
        sub: SubTables = {
            "sbp": _ts("sbp", [(1, 0, 150.0), (1, 1, 120.0)]),
            "dbp": _ts("dbp", [(1, 1, 60.0), (1, 2, 70.0)]),
            "map_raw": _ts("map_raw", [(1, 3, 75.0)]),
        }
        assert _rows(cc.map_imputation(sub), "map") == [(1, 1.0, 80.0), (1, 3.0, 75.0)]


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


class TestO2satLabFirst:
    def test_lab_value_first_and_range_filter(self) -> None:
        sub: SubTables = {
            "sao2": _ts("sao2", [(1, 0, 95.0)]),
            "spo2": _ts("spo2", [(1, 0, 90.0), (1, 1, 40.0), (1, 2, 98.0)]),
        }
        out = cc.o2sat_lab_first(sub)
        assert set(out.columns) == {ID, T, "o2sat"}
        # hour 0 takes the lab value; hour 1 is outside [50, 100] and dropped
        assert _rows(out, "o2sat") == [(1, 0.0, 95.0), (1, 2.0, 98.0)]


# Boolean OR indicators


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
        # Any TRUE makes the result TRUE. All FALSE yields FALSE.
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
        # TRUE wins over missing. FALSE with a missing partner yields missing.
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


class TestBaseVentInd:
    NAMES = ["airway", "tv", "peep", "peak", "fio2", "etco2", "ps", "plateau"]

    def test_per_column_conditions(self) -> None:
        sub: SubTables = {n: _ts(n, []) for n in self.NAMES}
        sub["airway"] = _ts("airway", [(1, 0, "ETT")], pl.String)
        sub["fio2"] = _ts("fio2", [(1, 1, 21.0), (1, 2, 30.0)])
        sub["peep"] = _ts("peep", [(1, 3, 0.0), (1, 4, 5.0)])
        out = cc.vent_ind(sub)
        assert set(out.columns) == {ID, T, "vent_ind"}
        # airway present -> TRUE; fio2 21 -> FALSE, 30 -> TRUE; peep 0 -> FALSE, 5 -> TRUE
        assert _rows(out, "vent_ind") == [
            (1, 0.0, True),
            (1, 1.0, False),
            (1, 2.0, True),
            (1, 3.0, False),
            (1, 4.0, True),
        ]


# ── miiv_year_correction_callback ────────────────────────────────────────


class TestMiivYearCorrection:
    @pytest.mark.parametrize(
        ("value", "dtype"),
        [
            (date(2150, 6, 1), pl.Date),
            (datetime(2150, 6, 1, 12), pl.Datetime("us")),
            (2150, pl.Int64),
            ("2150", pl.String),
        ],
    )
    def test_shift_by_year_difference(self, value: Any, dtype: Any) -> None:
        cb = cc.miiv_year_correction_callback("_age", "age")
        sub: SubTables = {
            "_admityear": _id("_admityear", [(1, value)], dtype),
            "_anchoryear": _id("_anchoryear", [(1, 2148)], pl.Int64),
            "_age": _id("_age", [(1, 60)], pl.Int64),
        }
        out = cb(sub)
        assert isinstance(out, IdTable)
        assert set(out.columns) == {ID, "age"}
        assert out.df["age"].to_list() == [62]

    def test_missing_anchor_means_no_shift(self) -> None:
        cb = cc.miiv_year_correction_callback("_age", "age")
        sub: SubTables = {
            "_admityear": _id("_admityear", [(1, 2150), (2, 2150)], pl.Int64),
            "_anchoryear": _id("_anchoryear", [(1, 2149)], pl.Int64),
            "_age": _id("_age", [(1, 40), (2, 50)], pl.Int64),
        }
        out = cb(sub)
        assert dict(zip(out.df[ID].to_list(), out.df["age"].to_list(), strict=True)) == {
            1: 41,
            2: 50,
        }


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
        # Match ricu's gcs interval check by requiring a time column even with a total score.
        sub: SubTables = {
            "egcs": _id("egcs", [(1, 4.0)]),
            "vgcs": _id("vgcs", [(1, 5.0)]),
            "mgcs": _id("mgcs", [(1, 6.0)]),
            "tgcs": _id("tgcs", tgcs),
            "ett_gcs": _id("ett_gcs", [], pl.Boolean),
        }
        with pytest.raises(ValueError, match="time column"):
            cc.gcs(sub, sed_impute="none")


# ── vaso_ind: hours in which one of the drugs runs ───────────────────────


class TestVasoInd:
    @staticmethod
    def _hours(**durations: list[tuple[int, float, Any]]) -> list[tuple[int, float, Any]]:
        names = ["dopa_dur", "norepi_dur", "dobu_dur", "epi_dur"]
        out = cc.vaso_ind({n: _ts(n, durations.get(n, [])) for n in names})
        assert isinstance(out, TsTable)
        assert set(out.columns) == {ID, T, "vaso_ind"}
        assert out.df.schema["vaso_ind"] == pl.Boolean
        return _rows(out, "vaso_ind")

    def test_late_start_runs_for_its_duration(self) -> None:
        assert self._hours(norepi_dur=[(1, 30, 120.0)]) == [(1, h, True) for h in (30, 31, 32)]

    def test_last_step_is_the_one_of_the_end(self) -> None:
        assert self._hours(norepi_dur=[(1, 5, 59.0)]) == [(1, 5, True)]
        assert self._hours(norepi_dur=[(1, 5, 60.0)]) == [(1, 5, True), (1, 6, True)]

    def test_same_start_takes_the_longest(self) -> None:
        got = self._hours(norepi_dur=[(1, 10, 60.0)], epi_dur=[(1, 10, 180.0)])
        assert got == [(1, h, True) for h in (10, 11, 12, 13)]

    def test_overlapping_drugs_give_one_row_per_hour(self) -> None:
        got = self._hours(norepi_dur=[(1, 10, 180.0)], dobu_dur=[(1, 12, 180.0)])
        assert got == [(1, h, True) for h in range(10, 16)]

    def test_several_administrations_and_stays(self) -> None:
        got = self._hours(
            norepi_dur=[(1, 2, 60.0), (1, 20, 0.0), (2, 4, 60.0)], dopa_dur=[(1, 40, 60.0)]
        )
        assert got == [(1, h, True) for h in (2, 3, 20, 40, 41)] + [(2, 4, True), (2, 5, True)]

    def test_end_before_time_zero_stays_there(self) -> None:
        assert self._hours(epi_dur=[(1, -5, 120.0)]) == [(1, h, True) for h in (-5, -4, -3)]

    @pytest.mark.parametrize("rows", [[], [(1, 0, None)]])
    def test_no_duration(self, rows: list[tuple[int, float, Any]]) -> None:
        assert self._hours(epi_dur=rows) == []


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

    @pytest.mark.parametrize(
        ("rates", "expected"),
        [
            ({"norepi": 0.3}, 0.3),
            ({"norepi": 0.3, "epi": 0.1}, 0.4),
            ({"norepi": 0.3, "epi": 0.1, "adh": 0.02}, 0.45),
            ({"dopa": 15.0, "phn": 1.0}, 0.2),
            ({"norepi": 0.3, "epi": None}, 0.3),
            ({"norepi": 0.3, "epi": 0.1, "phn": float("nan")}, 0.4),
            ({"norepi": None, "epi": None}, None),
        ],
    )
    def test_norepi_equiv_adds_the_drugs(
        self, rates: dict[str, float | None], expected: float | None
    ) -> None:
        drugs = ["epi", "norepi", "dopa", "adh", "phn"]
        # Epinephrine alone in the next hour and in another stay
        rows: dict[str, list[tuple[int, float, Any]]] = {
            d: [(1, 0, rates[d])] if d in rates else [] for d in drugs
        }
        rows["epi"] += [(1, 1, 0.05), (2, 0, 0.05)]
        out = cc.norepi_equiv({f"{d}_rate": _ts(f"{d}_rate", rows[d]) for d in drugs})
        assert isinstance(out, TsTable)
        assert _rows(out, "norepi_equiv") == [
            (1, 0, pytest.approx(expected)),
            (1, 1, 0.05),
            (2, 0, 0.05),
        ]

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


@pytest.mark.parametrize(
    ("values", "expected"),
    [([True, False, None], [True, False, False]), ([2, 1, 0, None], [True, True, False, False])],
)
def test_is_true_takes_flags_and_counts(values: list[Any], expected: list[bool]) -> None:
    df = pl.DataFrame({"x": values})
    assert df.select(_is_true(pl.col("x")))["x"].to_list() == expected
