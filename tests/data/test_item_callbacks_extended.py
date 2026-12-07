"""Unit tests for item-level callbacks that the shipped concept dictionary does not
exercise end to end: the table callbacks in ``general.py`` and the
source-specific drug-rate callbacks.

All inputs are small synthetic tables. Where a callback loads a concept (patient
weight, ``wbc``) or reads source tables from an environment, the loader or the
environment is replaced by an in-memory stand-in.
"""

from __future__ import annotations

import logging
import operator
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from pricu.core.tables import TsTable
from pricu.data import concepts as concepts_mod
from pricu.data.callbacks import eicu as eicu_mod
from pricu.data.callbacks import general as general_mod
from pricu.data.callbacks import hirid as hirid_mod
from pricu.data.callbacks import mimic as mimic_mod
from pricu.data.callbacks.general import (
    _expand_df,
    aggregate_fun,
    apply_map,
    binary_op,
    blood_cell_ratio,
    convert_unit,
    dex_to_10,
    fwd_concept,
    los_callback,
    ts_to_win_tbl,
    vent_flag,
)

H = timedelta(hours=1)
M = timedelta(minutes=1)
DUR = pl.Duration("us")


def _weights(values: dict[int, float]) -> Any:
    """Stand-in for ``_add_weight_to_df``: join a fixed weight per id.

    Mirrors the real helper's contract: an existing weight column wins, the
    looked-up weight fills in where it is missing.
    """

    def _fake(
        df: pl.DataFrame,
        weight_var: str | None,
        env: object = None,
        interval: timedelta | None = None,
        id_var: str | None = None,
    ) -> pl.DataFrame:
        col = weight_var or "weight"
        assert id_var is not None
        lookup = pl.DataFrame(
            {id_var: list(values), "__w": list(values.values())},
            schema={id_var: df.schema[id_var], "__w": pl.Float64},
        )
        out = df.join(lookup, on=id_var, how="left")
        if col in out.columns:
            out = out.with_columns(
                pl.coalesce(pl.col(col).cast(pl.Float64, strict=False), pl.col("__w")).alias(col)
            )
            return out.drop("__w")
        return out.rename({"__w": col})

    return _fake


# ── convert_unit / apply_map ─────────────────────────────────────────────


class TestConvertUnitVectorized:
    def test_list_of_regexes_applied_in_turn(self) -> None:
        cb = convert_unit(
            [binary_op(operator.mul, 2), binary_op(operator.mul, 10)],
            ["a2", "b10"],
            ["^a$", "^b$"],
        )
        df = pl.DataFrame({"v": [1.0, 1.0, 1.0], "u": ["a", "b", "c"]})
        out = cb(df, val_var="v", unit_var="u")
        assert out["v"].to_list() == [2.0, 10.0, 1.0]
        assert out["u"].to_list() == ["a2", "b10", "c"]

    def test_regex_without_unit_column_is_noop(self) -> None:
        cb = convert_unit(binary_op(operator.mul, 2), "x", "^a$")
        df = pl.DataFrame({"v": [1.0]})
        out = cb(df, val_var="v", unit_var="u")
        assert out.equals(df)

    def test_missing_value_column_returns_input(self) -> None:
        cb = convert_unit(binary_op(operator.mul, 2), "x")
        df = pl.DataFrame({"w": [1.0]})
        assert cb(df, val_var="v", unit_var="u") is df
        assert cb(None, val_var="v") is None


class TestApplyMapEdgeCases:
    def test_backtick_key_that_is_not_an_integer(self) -> None:
        cb = apply_map({"_bq_abc": "mapped", "plain": "other"})
        df = pl.DataFrame({"v": ["abc", "plain", "zzz"]})
        out = cb(df, val_var="v")
        assert out["v"].to_list() == ["mapped", "other", None]

    def test_lookup_in_other_column(self) -> None:
        cb = apply_map({"a": "x"}, var="sub_var")
        df = pl.DataFrame({"s": ["a", "b"], "v": [1, 2]})
        out = cb(df, val_var="v", sub_var="s")
        assert out["v"].to_list() == ["x", None]

    def test_guards(self) -> None:
        cb = apply_map({"a": "x"}, var="sub_var")
        df = pl.DataFrame({"s": ["a"]})
        assert cb(None, val_var="v") is None
        assert cb(df, val_var="v", sub_var="missing") is df
        assert cb(df, val_var=None, sub_var="s") is df


# ── table callbacks in general.py ────────────────────────────────────────


class TestVentFlagNumeric:
    def test_numeric_values_filtered_and_flagged(self) -> None:
        df = pl.DataFrame({"row": [0, 1, 2, 3], "v": [0.0, 1.0, None, 2.0]})
        out = vent_flag(df, val_var="v", index_var=None)
        # zero and missing values are dropped; the rows with 1.0 and 2.0 remain
        assert out.sort("row").rows() == [(1, True), (3, True)]

    def test_missing_value_column(self) -> None:
        df = pl.DataFrame({"x": [1]})
        assert vent_flag(df, val_var="v") is df


class TestSmallGuards:
    def test_aggregate_fun_requires_id(self) -> None:
        df = pl.DataFrame({"v": [1.0]})
        assert aggregate_fun("sum", "ml")(df, val_var="v", id_var=None) is df

    def test_dex_to_10_missing_column(self) -> None:
        df = pl.DataFrame({"v": [1.0]})
        assert dex_to_10([1], [2])(df, val_var="v", sub_var="sub") is df

    def test_ts_to_win_tbl_none(self) -> None:
        assert ts_to_win_tbl(H)(None) is None

    def test_expand_df_empty_and_all_invalid(self) -> None:
        empty = pl.DataFrame(
            {"id": [], "t": [], "e": []}, schema={"id": pl.Int64, "t": DUR, "e": DUR}
        )
        out = _expand_df(empty, ["id"], "t", "e", 3_600_000_000)
        assert out.columns == ["id", "t"]
        assert out.height == 0
        # start after end: every row is dropped
        bad = pl.DataFrame(
            {"id": [1], "t": [2 * H], "e": [H]}, schema={"id": pl.Int64, "t": DUR, "e": DUR}
        )
        out = _expand_df(bad, ["id"], "t", "e", 3_600_000_000, keep_cols=["id", "t"])
        assert out.columns == ["id", "t"]
        assert out.height == 0

    def test_fwd_concept_without_env_returns_input(self, caplog: pytest.LogCaptureFixture) -> None:
        df = pl.DataFrame({"v": [1.0]})
        with caplog.at_level(logging.WARNING, logger=general_mod.logger.name):
            assert fwd_concept("hr")(df, val_var="v", env=None) is df
        assert "env is None" in caplog.text


def _fake_env(id_cfg: dict[str, tuple[str, int]], name: str = "fake") -> Any:
    cfg = {k: SimpleNamespace(id=v[0], position=v[1]) for k, v in id_cfg.items()}
    return SimpleNamespace(config=SimpleNamespace(name=name, id_cfg=cfg))


class TestLosCallback:
    ENV = _fake_env({"patient": ("pid", 1), "hadm": ("hid", 2), "icustay": ("sid", 3)})

    def test_guards(self) -> None:
        df = pl.DataFrame({"x": [1]})
        assert los_callback(df, env=None, id_var="sid", win_type="icustay") is df
        assert los_callback(df, env=self.ENV, id_var="nope", win_type="icustay") is df
        assert los_callback(df, env=self.ENV, id_var="sid", win_type="nope") is df

    def test_cross_level_dedups_finer_windows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from pricu.data import id_windows

        def fake_id_map(env: object, id_var: str, win_var: str, *a: object) -> pl.DataFrame:
            # two icustays of one admission, both mapped to the same admission window
            return pl.DataFrame(
                {"hid": [1, 1], "sid": [10, 11], "start": [timedelta(0)] * 2, "end": [36 * H] * 2}
            )

        monkeypatch.setattr(id_windows, "id_map", fake_id_map)
        out = los_callback(None, env=self.ENV, id_var="hid", win_type="icustay")
        assert out.columns == ["hid", "val_var"]
        assert out.height == 1
        assert out["val_var"].to_list() == [1.5]


class TestBloodCellRatio:
    ENV = _fake_env({"icustay": ("sid", 1)})

    def _wbc(self) -> TsTable:
        return TsTable(
            pl.DataFrame(
                {"sid": [1, 1], "t": [timedelta(0), H], "wbc": [10.0, 20.0]},
                schema_overrides={"t": DUR},
            ),
            id_vars=["sid"],
            index_var="t",
            interval=H,
        )

    def test_guards(self) -> None:
        df = pl.DataFrame({"v": [1.0]})
        assert blood_cell_ratio(None, val_var="v", env=self.ENV) is None
        assert blood_cell_ratio(df, val_var="v", env=None) is df
        assert blood_cell_ratio(df, val_var="x", env=self.ENV) is df

    def test_default_interval_and_ratio(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, object] = {}

        def fake_load(name: str, env: object, **kw: object) -> TsTable:
            seen.update(kw)
            return self._wbc()

        monkeypatch.setattr(concepts_mod, "_load_concept", fake_load)
        df = pl.DataFrame(
            {"sid": [1, 1], "t": [timedelta(0), H], "v": [5.0, 5.0], "u": ["G/l", "G/l"]},
            schema_overrides={"t": DUR},
        )
        out = blood_cell_ratio(
            df, val_var="v", unit_var="u", env=self.ENV, id_var="sid", index_var="t"
        )
        assert seen["interval"] == H
        assert out.sort("sid", "t").select("t", "v", "u").rows() == [
            (timedelta(0), 50.0, "%"),
            (H, 25.0, "%"),
        ]

    def test_requires_id_column(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(concepts_mod, "_load_concept", lambda *a, **k: self._wbc())
        df = pl.DataFrame({"t": [timedelta(0)], "v": [5.0]}, schema_overrides={"t": DUR})
        with pytest.raises(ValueError, match="id column is required"):
            blood_cell_ratio(df, val_var="v", env=self.ENV, id_var=None, index_var="t")

    def test_requires_time_column(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(concepts_mod, "_load_concept", lambda *a, **k: self._wbc())
        df = pl.DataFrame({"sid": [1], "v": [5.0]})
        with pytest.raises(ValueError, match="time column 't' not in data"):
            blood_cell_ratio(df, val_var="v", env=self.ENV, id_var="sid", index_var="t")


# ── MIMIC / MIIV ─────────────────────────────────────────────────────────


class TestMimicGuards:
    @pytest.mark.parametrize(
        ("fn", "kwargs"),
        [
            (mimic_mod.mimic_rate_cv, {"index_var": "nope"}),
            (mimic_mod.mimic_rate_cv, {"index_var": "t", "interval": None}),
            (mimic_mod.mimic_kg_rate, {"val_var": "v", "interval": None}),
            (mimic_mod.mimic_dur_incv, {"val_var": "v", "index_var": "t", "id_var": None}),
            (mimic_mod.mimic_rate_mv, {"stop_var": "nope"}),
            (mimic_mod.mimic_rate_mv, {"stop_var": "stop", "index_var": "nope"}),
            (mimic_mod.mimic_dur_inmv, {"val_var": None}),
            (mimic_mod.mimic_dur_inmv, {"val_var": "v", "index_var": "t", "id_var": "id"}),
            (mimic_mod.mimic_sampling, {"aux_time": "nope"}),
            (mimic_mod.mimic_sampling, {"aux_time": "stop", "index_var": "nope"}),
            (mimic_mod.distribute_amount, {"val_var": None}),
            (mimic_mod.distribute_amount, {"val_var": "v", "end_var": "nope", "index_var": "t"}),
            (
                mimic_mod.distribute_amount,
                {"val_var": "v", "end_var": "stop", "index_var": "t", "interval": None},
            ),
            (mimic_mod.mimv_rate, {"val_var": None}),
            (mimic_mod.mimv_rate, {"val_var": "v", "dur_var": None}),
            (
                mimic_mod.mimv_rate,
                {"val_var": "v", "dur_var": "d", "amount_var": "a", "auom_var": "u"},
            ),
        ],
    )
    def test_returns_input_unchanged(self, fn: Any, kwargs: dict[str, Any]) -> None:
        df = pl.DataFrame(
            {"id": [1], "t": [timedelta(0)], "stop": [H], "v": [1.0]},
            schema_overrides={"t": DUR, "stop": DUR},
        )
        assert fn(df, **kwargs) is df
        assert fn(None, **kwargs) is None

    def test_distribute_amount_drops_reversed_windows(self) -> None:
        df = pl.DataFrame(
            {"id": [1], "t": [2 * H], "stop": [H], "v": [1.0]},
            schema_overrides={"t": DUR, "stop": DUR},
        )
        out = mimic_mod.distribute_amount(
            df, val_var="v", end_var="stop", index_var="t", interval=H, id_var="id"
        )
        assert out.height == 0


# ── eICU ─────────────────────────────────────────────────────────────────


class TestEicuRateUnitsPerHour:
    def test_per_hour(self) -> None:
        df = pl.DataFrame(
            {"id": [1], "t": [timedelta(0)], "v": ["2"], "drug": ["Insulin (units/hr)"]},
            schema_overrides={"t": DUR},
        )
        cb = eicu_mod.eicu_rate_units(ml_to_mcg=1.0, mcg_to_units=1.0, per_hour=True)
        out = cb(df, val_var="v", sub_var="drug", index_var="t", interval=H, id_var="id")
        # units/hr -> units/min (/60) -> back to per hour (*60)
        assert out["v"].to_list() == pytest.approx([2.0])
        assert out["unit_var"].to_list() == ["units/hour"]


class TestEicuGuards:
    @pytest.mark.parametrize(
        ("fn", "kwargs"),
        [
            (eicu_mod.eicu_rate_kg(1.0), {"val_var": "v", "sub_var": None}),
            (
                eicu_mod.eicu_rate_kg(1.0),
                {
                    "val_var": "v",
                    "sub_var": "nope",
                    "interval": H,
                    "id_var": "id",
                    "index_var": "t",
                },
            ),
            (eicu_mod.eicu_rate_units(1.0, 1.0), {"val_var": "v", "sub_var": None}),
            (
                eicu_mod.eicu_rate_units(1.0, 1.0),
                {
                    "val_var": "v",
                    "sub_var": "nope",
                    "interval": H,
                    "id_var": "id",
                    "index_var": "t",
                },
            ),
            (
                eicu_mod.eicu_duration(H),
                {"val_var": "v", "index_var": "t", "id_var": "id", "interval": None},
            ),
            (eicu_mod.eicu_dex_med, {"val_var": "v", "dur_var": None}),
            (eicu_mod.eicu_dex_med, {"val_var": "v", "dur_var": "nope"}),
            (eicu_mod.eicu_dex_inf, {"val_var": "v", "interval": None}),
            (eicu_mod.eicu_adx, {"val_var": "nope"}),
        ],
    )
    def test_returns_input_unchanged(self, fn: Any, kwargs: dict[str, Any]) -> None:
        df = pl.DataFrame({"v": ["1"]})
        assert fn(df, **kwargs) is df
        assert fn(None, **kwargs) is None

    def test_dex_med_drops_infusions_longer_than_12h(self) -> None:
        df = pl.DataFrame(
            {"v": ["50 ml"], "d": [13 * H]},
            schema_overrides={"d": DUR},
        )
        out = eicu_mod.eicu_dex_med(df, val_var="v", dur_var="d")
        assert out.height == 0


# ── further branches ─────────────────────────────────────────────────────


class TestMoreGeneralBranches:
    def test_fwd_concept_keeps_table_when_name_matches(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tbl = TsTable(
            pl.DataFrame(
                {"sid": [1], "t": [timedelta(0)], "v": [1.0]}, schema_overrides={"t": DUR}
            ),
            id_vars=["sid"],
            index_var="t",
            interval=H,
        )
        seen: dict[str, object] = {}

        def fake_load(name: str, env: object, **kw: object) -> TsTable:
            seen.update(kw, name=name)
            return tbl

        monkeypatch.setattr(concepts_mod, "_load_concept", fake_load)
        env = _fake_env({"icustay": ("sid", 1)})
        out = fwd_concept("hr")(None, val_var="v", env=env, id_var="sid")
        assert out is tbl
        assert seen["name"] == "hr"
        assert seen["id_type"] == "icustay"
        assert seen["aggregate"] is False
        assert seen["interval"] == H


class TestGrpMountToRate:
    def _df(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "id": [1, 1, 2, 3, 3],
                "t": [timedelta(0), 30 * M, timedelta(0), timedelta(0), H],
                "v": [10.0, 20.0, 10.0, 1.0, 1.0],
                "u": ["ml", "ml", "ml", "ml", "mg"],
            },
            schema_overrides={"t": DUR},
        )

    def _run(self, interval: timedelta) -> pl.DataFrame:
        cb = mimic_mod.grp_mount_to_rate(10 * M, 5 * M)
        out = cb(
            self._df(), val_var="v", unit_var="u", index_var="t", interval=interval, id_var="id"
        )
        return out.df.sort("id")

    def test_per_hour(self) -> None:
        out = self._run(H)
        # id 1: span 30 min + 5 min extra; id 2: single event -> minimum 10 min
        assert out["dur_var"].to_list() == [35 * M, 10 * M, 65 * M]
        assert out["v"].to_list() == pytest.approx([30 / (35 / 60), 10 / (10 / 60), 2 / (65 / 60)])
        # several units in one group give no unit
        assert out["u"].to_list() == ["ml/hr", "ml/hr", None]

    def test_per_second(self) -> None:
        out = self._run(timedelta(seconds=30))
        assert out["v"].to_list()[:2] == pytest.approx([30 / 2100, 10 / 600])
        assert out["u"].to_list()[:2] == ["ml/sec", "ml/sec"]

    def test_guards(self) -> None:
        cb = mimic_mod.grp_mount_to_rate(10 * M, 5 * M)
        df = self._df()
        assert cb(df, val_var="v", index_var="t", id_var=None) is df
        assert cb(df, val_var="v", index_var="t", id_var="id", interval=None) is df


class TestMoreMimicBranches:
    def test_mimv_rate_without_unit_column(self) -> None:
        df = pl.DataFrame(
            {"v": [None, 3.0], "d": [2 * H, H], "a": [10.0, 99.0], "au": ["mg", "mg"]},
            schema_overrides={"d": DUR},
        )
        out = mimic_mod.mimv_rate(df, val_var="v", dur_var="d", amount_var="a", auom_var="au")
        assert out["v"].to_list() == [5.0, 3.0]

    def test_kg_rate_without_weight_returns_input(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mimic_mod, "_add_weight_to_df", lambda df, *a, **k: df)
        df = pl.DataFrame({"id": [1], "v": [1.0]})
        assert mimic_mod.mimic_kg_rate(df, val_var="v", interval=H, id_var="id") is df


class TestHiridRates:
    def test_rate_keeps_most_common_unit(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 1, 1],
                "t": [timedelta(0)] * 3,
                "v": [60.0, 30.0, 5.0],
                "u": ["mg", "mg", "ug"],
            },
            schema_overrides={"t": DUR},
        )
        out = hirid_mod.hirid_rate(
            df, val_var="v", unit_var="u", index_var="t", id_var="id", interval=H
        )
        # the minority unit is dropped, the rest summed and divided by 60 minutes
        assert out.height == 1
        assert out["v"].to_list() == pytest.approx([1.5])
        assert out["u"].to_list() == ["mg/min"]

    def test_rate_kg_converts_mg_and_drops_other_units(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(hirid_mod, "_add_weight_to_df", _weights({1: 50.0}))
        df = pl.DataFrame(
            {"id": [1, 1], "t": [timedelta(0)] * 2, "v": [1.0, 7.0], "u": ["mg", "ml"]},
            schema_overrides={"t": DUR},
        )
        out = hirid_mod.hirid_rate_kg(
            df, val_var="v", unit_var="u", index_var="t", id_var="id", interval=H
        )
        assert "weight" not in out.columns
        assert out["v"].to_list() == pytest.approx([1000.0 / 50.0 / 60.0])
        assert out["u"].to_list() == ["mcg/kg/min"]

    @pytest.mark.parametrize(
        ("fn", "kwargs"),
        [
            (hirid_mod.hirid_rate, {"val_var": "v", "unit_var": None}),
            (hirid_mod.hirid_rate_kg, {"val_var": "v", "unit_var": None}),
            (hirid_mod.hirid_duration, {"val_var": "v", "index_var": None}),
            (hirid_mod.hirid_urine, {"val_var": "v", "id_var": None}),
            (hirid_mod.hirid_vent, {"id_var": None}),
        ],
    )
    def test_guards(self, fn: Any, kwargs: dict[str, Any]) -> None:
        df = pl.DataFrame({"v": [1.0]})
        assert fn(df, **kwargs) is df
        assert fn(None, **kwargs) is None
