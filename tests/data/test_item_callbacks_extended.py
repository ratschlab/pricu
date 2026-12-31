"""Unit tests for item-level callbacks that the shipped concept dictionary does not
exercise end to end: the series transforms and table callbacks in ``general.py``
and the source-specific drug-rate, mortality and admission-type callbacks.

Tests use synthetic tables. In-memory stand-ins supply loaded concepts
(patient weight and ``wbc``) and source tables.
"""

from __future__ import annotations

import logging
import operator
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest

from pricu.core.tables import TsTable, WinTable
from pricu.data import concepts as concepts_mod
from pricu.data.callbacks import aumc as aumc_mod
from pricu.data.callbacks import eicu as eicu_mod
from pricu.data.callbacks import general as general_mod
from pricu.data.callbacks import hirid as hirid_mod
from pricu.data.callbacks import miiv as miiv_mod
from pricu.data.callbacks import mimic as mimic_mod
from pricu.data.callbacks.general import (
    _expand_df,
    _r_strsplit_format,
    aggregate_fun,
    apply_map,
    binary_op,
    blood_cell_ratio,
    clip_upper_and_drop_zeros,
    convert_unit,
    dex_to_10,
    fwd_concept,
    list_split,
    los_callback,
    repeat_until_stop,
    set_val_nan,
    set_val_nan_nonzero,
    ts_to_win_tbl,
    urine_rate,
    vent_flag,
)
from pricu.data.callbacks.miiv import miiv_icd_code_version_filter

H = timedelta(hours=1)
M = timedelta(minutes=1)
DUR = pl.Duration("us")


def _nn(df: pl.DataFrame | None) -> pl.DataFrame:
    """Narrow an optional callback result to a frame."""
    assert df is not None
    return df


def _weights(values: dict[int, float]) -> Any:
    """Stand-in for ``_add_weight_to_df`` using fixed weights by ID.

    Mirrors the real helper's contract. Existing weights win, and the lookup
    fills missing values.
    """

    def _fake(
        df: pl.DataFrame,
        weight_var: str | None,
        env: object = None,
        interval: timedelta | None = None,
        id_var: str | None = None,
        *,
        assume: bool = False,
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


# ── Series transforms ────────────────────────────────────────────────────


class TestSeriesTransforms:
    def test_set_val_nan_keeps_nulls(self) -> None:
        out = set_val_nan(True)(pl.Series("v", [1, None, 3]))
        assert out.name == "v"
        assert out.to_list() == [True, None, True]

    def test_set_val_nan_nonzero_drops_zeros(self) -> None:
        out = set_val_nan_nonzero(1)(pl.Series("v", [0.0, None, 5.0, 0.0]))
        assert out.to_list() == [None, None, 1, None]

    def test_clip_upper_and_drop_zeros(self) -> None:
        out = clip_upper_and_drop_zeros(10.0)(pl.Series("v", [0.0, 5.0, 15.0]))
        assert out.dtype == pl.Float64
        assert out.to_list() == [None, 5.0, 10.0]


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


class TestRepeatUntilStop:
    def test_expands_to_stop_and_keeps_columns(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 2],
                "t": [timedelta(0), H],
                "stop": [2 * H, None],
                "v": [5.0, 7.0],
            },
            schema_overrides={"t": DUR, "stop": DUR},
        )
        out = _nn(
            repeat_until_stop(
                df, val_var="v", stop_var="stop", index_var="t", interval=H, id_var="id"
            )
        )
        assert out.columns == ["id", "t", "v"]
        out = out.sort("id", "t")
        assert out["id"].to_list() == [1, 1, 1, 2]
        assert out["t"].to_list() == [timedelta(0), H, 2 * H, H]
        assert out["v"].to_list() == [5.0, 5.0, 5.0, 7.0]

    @pytest.mark.parametrize(
        "bad",
        [{"stop_var": "nope"}, {"index_var": "nope"}, {"interval": None}, {"id_var": None}],
    )
    def test_guards(self, bad: dict[str, Any]) -> None:
        # valid arguments with exactly one of them invalidated
        df = pl.DataFrame(
            {"id": [1], "t": [timedelta(0)], "stop": [H]},
            schema_overrides={"t": DUR, "stop": DUR},
        )
        kwargs: dict[str, Any] = {
            "stop_var": "stop",
            "index_var": "t",
            "interval": H,
            "id_var": "id",
        }
        assert _nn(repeat_until_stop(df, **kwargs)).height == 2
        assert repeat_until_stop(None, **kwargs) is None
        assert repeat_until_stop(df, **{**kwargs, **bad}) is df


class TestUrineRate:
    def test_rate_from_gap_to_previous(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 1, 1, 1, 2],
                "t": [timedelta(0), 2 * H, 2 * H, 30 * H, 30 * M],
                "v": [100.0, 50.0, 10.0, 60.0, 30.0],
            },
            schema_overrides={"t": DUR},
        )
        out = _nn(urine_rate(df, val_var="v", index_var="t", id_var="id"))
        assert "__urine" not in out.columns
        # Divide by elapsed hours for valid gaps. Use 1 for the first row,
        # zero gaps and gaps longer than one day.
        assert out["v"].to_list() == [100.0, 25.0, 10.0, 60.0, 30.0]

    def test_guards(self) -> None:
        df = pl.DataFrame({"id": [1], "t": [timedelta(0)], "v": [1.0]})
        assert urine_rate(None, val_var="v", index_var="t", id_var="id") is None
        assert urine_rate(df, val_var="v", index_var="t", id_var=None) is df
        assert urine_rate(df, val_var="x", index_var="t", id_var="id") is df


class TestMiivIcdVersionFilter:
    def test_keeps_target_version_and_drops_column(self) -> None:
        df = pl.DataFrame({"code": ["a", "b", "c"], "ver": [9, 10, 10]})
        out = miiv_icd_code_version_filter(10)(df, val_var="code", version_var="ver")
        assert out.columns == ["code"]
        assert out["code"].to_list() == ["b", "c"]

    def test_unwraps_typed_table(self) -> None:
        tbl = TsTable(
            pl.DataFrame(
                {"id": [1, 1], "t": [timedelta(0), H], "code": ["a", "b"], "ver": [9, 10]},
                schema_overrides={"t": DUR},
            ),
            id_vars=["id"],
            index_var="t",
            interval=H,
        )
        out = miiv_icd_code_version_filter()(tbl, val_var="code", version_var="ver")
        assert isinstance(out, pl.DataFrame)
        assert out["code"].to_list() == ["a"]

    def test_guards(self) -> None:
        cb = miiv_icd_code_version_filter()
        df = pl.DataFrame({"code": ["a"]})
        assert cb(None, version_var="ver") is None
        assert cb(df, version_var=None) is df
        assert cb(df, version_var="ver") is df


class TestVentFlagNumeric:
    def test_numeric_values_filtered_and_flagged(self) -> None:
        df = pl.DataFrame({"row": [0, 1, 2, 3], "v": [0.0, 1.0, None, 2.0]})
        out = _nn(vent_flag(df, val_var="v", index_var=None))
        # Drop zero and missing values.
        assert out.sort("row").rows() == [(1, True), (3, True)]

    def test_missing_value_column(self) -> None:
        df = pl.DataFrame({"x": [1]})
        assert vent_flag(df, val_var="v") is df


class TestSmallGuards:
    def test_list_split_none_and_format_none(self) -> None:
        assert list_split(None, val_var="v") is None
        assert _r_strsplit_format(None) is None
        assert _r_strsplit_format("a, b") == 'c("a", "b")'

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
        # Drop windows whose start follows their end.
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
            # ICU stays in the same admission share its window.
            return pl.DataFrame(
                {"hid": [1, 1], "sid": [10, 11], "start": [timedelta(0)] * 2, "end": [36 * H] * 2}
            )

        monkeypatch.setattr(id_windows, "id_map", fake_id_map)
        out = _nn(los_callback(None, env=self.ENV, id_var="hid", win_type="icustay"))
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
        out = _nn(
            blood_cell_ratio(
                df, val_var="v", unit_var="u", env=self.ENV, id_var="sid", index_var="t"
            )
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


class TestMimicRateNoWeight:
    def test_cv_reverses_weight_and_normalises_units(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mimic_mod, "_add_weight_to_df", _weights({1: 80.0, 2: 80.0, 3: 80.0}))
        df = pl.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "t": [timedelta(0)] * 5,
                "stop": [30 * M] * 5,
                "rate": [2.0, 120.0, None, 1.0, 1.0],
                "unit": ["mcgkgmin", "unitshr", None, None, "mg/min"],
                "dose": [None, None, 60.0, 5.0, 1.0],
                "dunit": ["mcg", "units", "mg", "ml", "dose"],
            },
            schema_overrides={"t": DUR, "stop": DUR},
        )
        out = _nn(
            mimic_mod.mimic_cv_rate_no_weight(
                df,
                val_var="rate",
                unit_var="unit",
                stop_var="stop",
                index_var="t",
                interval=H,
                id_var="id",
                dose_var="dose",
                doseunit_var="dunit",
            )
        ).sort("id")
        # ml rows and "dose" rows are dropped; a single observation expands to one step.
        assert out["id"].to_list() == [1, 2, 3]
        # Apply weight before converting to mg/min, convert U/hr to U/min,
        # and divide doses by duration in minutes.
        assert out["rate"].to_list() == pytest.approx([0.16, 2.0, 2.0])
        assert out["unit"].to_list() == ["mg/min", "U/min", "mg/min"]

    def test_mv_expands_to_stop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mimic_mod, "_add_weight_to_df", _weights({1: 80.0, 2: 80.0}))
        df = pl.DataFrame(
            {
                "id": [1, 2, 3],
                "t": [timedelta(0)] * 3,
                "stop": [2 * H, H, H],
                "rate": [0.5, None, 1.0],
                "unit": ["mcg/kg/min", None, "mg/min"],
                "dose": [None, 120.0, 1.0],
                "dunit": ["mcg", "units", "dose"],
            },
            schema_overrides={"t": DUR, "stop": DUR},
        )
        out = _nn(
            mimic_mod.mimic_mv_rate_no_weight(
                df,
                val_var="rate",
                unit_var="unit",
                stop_var="stop",
                index_var="t",
                interval=H,
                id_var="id",
                dose_var="dose",
                doseunit_var="dunit",
            )
        ).sort("id", "t")
        assert out.columns == ["id", "t", "rate", "unit"]
        assert out["id"].to_list() == [1, 1, 1, 2, 2]
        assert out["t"].to_list() == [timedelta(0), H, 2 * H, timedelta(0), H]
        assert out["rate"].to_list() == pytest.approx([0.04] * 3 + [2.0] * 2)
        assert out["unit"].to_list() == ["mg/min"] * 3 + ["U/min"] * 2

    def test_miiv_uses_in_table_weight(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Stub the concept lookup to exercise the weight helper's precedence rules.
        def concept_weight(
            df: pl.DataFrame,
            concept_name: str,
            env: object,
            interval: timedelta,
            id_var: str,
            var_name: str,
        ) -> pl.DataFrame:
            assert concept_name == "weight"
            lookup = pl.DataFrame(
                {id_var: [1, 2, 3], var_name: [999.0, 999.0, 80.0]},
                schema={id_var: df.schema[id_var], var_name: pl.Float64},
            )
            return df.join(lookup, on=id_var, how="left")

        monkeypatch.setattr(general_mod, "_add_concept_to_df", concept_weight)
        df = pl.DataFrame(
            {
                "id": [1, 2, 3],
                "t": [timedelta(0)] * 3,
                "stop": [H, 30 * M, timedelta(0)],
                "rate": [0.1, None, 0.1],
                "unit": ["mcg/kg/min", None, "mcg/kg/min"],
                "dose": [None, 15.0, None],
                "dunit": ["mcg", "mg", "mcg"],
                "pw": [50.0, 60.0, None],
            },
            schema_overrides={"t": DUR, "stop": DUR},
        )
        out = _nn(
            miiv_mod.miiv_rate_no_weight(
                df,
                val_var="rate",
                unit_var="unit",
                stop_var="stop",
                weight_var="pw",
                index_var="t",
                interval=H,
                id_var="id",
                dose_var="dose",
                doseunit_var="dunit",
            )
        ).sort("id", "t")
        # the in-table weight wins; the looked-up one fills a missing value
        assert out["id"].to_list() == [1, 1, 2, 3]
        assert out["rate"].to_list() == pytest.approx([5.0, 5.0, 0.5, 8.0])
        assert out["unit"].to_list() == ["mcg/min", "mcg/min", "mg/min", "mcg/min"]

    @pytest.mark.parametrize(
        "fn",
        [
            mimic_mod.mimic_cv_rate_no_weight,
            mimic_mod.mimic_mv_rate_no_weight,
            miiv_mod.miiv_rate_no_weight,
        ],
    )
    def test_guards(self, fn: Any) -> None:
        df = pl.DataFrame({"id": [1], "t": [timedelta(0)], "stop": [H], "v": [1.0]})
        assert fn(None, val_var="v", stop_var="stop", index_var="t") is None
        assert fn(df, val_var="v", stop_var="stop", index_var="nope", interval=H, id_var="id") is df
        assert fn(df, val_var="v", stop_var="stop", index_var="t", interval=None, id_var="id") is df


def _mimic_env(ward_col: str, transfer_rows: dict[str, list]) -> dict[str, Any]:
    icustays = pl.DataFrame({"stay_id": [1, 2, 3, 4], "first_careunit": ["ICU"] * 4})
    transfers = pl.DataFrame(transfer_rows).rename({"ward": ward_col})
    return {"icustays": SimpleNamespace(df=icustays), "transfers": SimpleNamespace(df=transfers)}


@pytest.mark.parametrize(
    ("fn", "ward_col"),
    [(miiv_mod.miiv_death_icu, "careunit"), (mimic_mod.mimic_death_icu, "curr_careunit")],
)
def test_death_icu_with_stay_level_transfers(fn: Any, ward_col: str) -> None:
    """Transfers keyed by the stay id itself: no admission-to-stay mapping is needed."""
    env = _mimic_env(
        ward_col,
        {
            "stay_id": [1, 1, 2, 2, 2, 3],
            "intime": [0, 1, 0, 1, 2, 0],
            "ward": ["ICU", None, "ICU", "Ward", None, "ICU"],
            "eventtype": ["admit", "discharge", "admit", "transfer", "discharge", "admit"],
        },
    )
    df = pl.DataFrame({"stay_id": [1, 2, 3, 4], "death": [1, 1, 1, 0]})
    out = fn(df, val_var="death", env=env, id_var="stay_id")
    # Cover ICU and non-ICU final wards, missing discharge rows and survival.
    assert out["death"].to_list() == [True, False, True, False]
    assert fn(None, val_var="death", env=env, id_var="stay_id") is None


@pytest.mark.parametrize(
    ("tied_wards", "expected"), [(["Ward", "ICU"], True), (["ICU", "Ward"], False)]
)
def test_miiv_death_icu_keeps_import_order_for_tied_transfers(
    tied_wards: list[str], expected: bool
) -> None:
    """Two transfers at the same time: the later row of the table is the last ward."""
    env = _mimic_env(
        "careunit",
        {
            "stay_id": [1, 1, 1, 1],
            "intime": [0, 2, 2, 3],
            "ward": ["ICU", *tied_wards, None],
            "eventtype": ["admit", "transfer", "transfer", "discharge"],
        },
    )
    df = pl.DataFrame({"stay_id": [1], "death": [1]})
    out = miiv_mod.miiv_death_icu(df, val_var="death", env=env, id_var="stay_id")
    assert out is not None
    assert out["death"].to_list() == [expected]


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
        out = _nn(
            mimic_mod.distribute_amount(
                df, val_var="v", end_var="stop", index_var="t", interval=H, id_var="id"
            )
        )
        assert out.height == 0


# ── AUMC ─────────────────────────────────────────────────────────────────


class TestAumcDeathIcu:
    def test_deceased_destination_and_late_death(self) -> None:
        df = pl.DataFrame(
            {
                "dest": ["Overleden", "Overleden", "Elders", None, "Overleden"],
                "disc": [timedelta(0)] * 5,
                "dod": [12 * H, 48 * H, 1 * H, 1 * H, None],
            },
            schema_overrides={"disc": DUR, "dod": DUR},
        )
        out = _nn(aumc_mod.aumc_death_icu(df, val_var="dest", death_date="dod", index_var="disc"))
        assert out["dest"].to_list() == [True, False, False, False, True]

    def test_without_death_date_column(self) -> None:
        df = pl.DataFrame(
            {"dest": ["Overleden", "x"], "disc": [timedelta(0)] * 2},
            schema_overrides={"disc": DUR},
        )
        out = _nn(aumc_mod.aumc_death_icu(df, val_var="dest", death_date="dod", index_var="disc"))
        assert out["dest"].to_list() == [True, False]

    def test_guards(self) -> None:
        df = pl.DataFrame({"dest": ["x"]})
        assert aumc_mod.aumc_death_icu(None, val_var="dest", index_var="disc") is None
        assert aumc_mod.aumc_death_icu(df, val_var="dest", index_var="disc") is df


class TestAumcRateInstantaneous:
    def test_rate_over_duration_and_expand(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 2],
                "t": [timedelta(0), timedelta(0)],
                "stop": [timedelta(0), 2 * H],
                "v": [10.0, 120.0],
                "u": ["mg", "mg/min"],
            },
            schema_overrides={"t": DUR, "stop": DUR},
        )
        out = _nn(
            aumc_mod.aumc_rate_instantaneous(
                df,
                val_var="v",
                unit_var="u",
                stop_var="stop",
                interval=H,
                index_var="t",
                id_var="id",
            )
        ).sort("id", "t")
        assert out.columns == ["id", "t", "v", "u"]
        # zero duration counts as one minute; "/min" is appended only once
        assert out["id"].to_list() == [1, 2, 2, 2]
        assert out["v"].to_list() == [10.0, 1.0, 1.0, 1.0]
        assert out["u"].to_list() == ["mg/min"] * 4

    def test_guards(self) -> None:
        df = pl.DataFrame({"v": [1.0]})
        kw = {"val_var": "v", "unit_var": "u", "stop_var": "s", "index_var": "t", "id_var": "i"}
        assert aumc_mod.aumc_rate_instantaneous(None, **kw, interval=H) is None
        assert aumc_mod.aumc_rate_instantaneous(df, **kw, interval=H) is df


class TestAumcGuards:
    @pytest.mark.parametrize(
        ("fn", "kwargs"),
        [
            (aumc_mod.aumc_bxs, {"val_var": "v", "dir_var": None}),
            (aumc_mod.aumc_bxs, {"val_var": "v", "dir_var": "nope"}),
            (aumc_mod.aumc_death, {"val_var": "v", "index_var": None}),
            (aumc_mod.aumc_death, {"val_var": "v", "index_var": "nope"}),
            (aumc_mod.aumc_dur, {"val_var": "v", "stop_var": None}),
            (aumc_mod.aumc_rate, {"unit_var": "u", "rate_var": None}),
            (aumc_mod.aumc_rate, {"unit_var": "u", "rate_var": "nope"}),
            (aumc_mod.aumc_rate_kg, {"val_var": "v"}),
            (
                aumc_mod.aumc_rate_kg,
                {
                    "val_var": "v",
                    "unit_var": "u",
                    "rel_weight": "rw",
                    "rate_uom": "r",
                    "stop_var": "s",
                    "interval": H,
                    "index_var": "t",
                    "id_var": "id",
                },
            ),
            (aumc_mod.aumc_rate_expand, {"val_var": "v"}),
            (
                aumc_mod.aumc_rate_expand,
                {
                    "val_var": "v",
                    "unit_var": "u",
                    "rate_uom": "r",
                    "stop_var": "s",
                    "interval": H,
                    "index_var": "t",
                    "id_var": "id",
                },
            ),
            (aumc_mod.aumc_rate_units(1.0), {"val_var": "v"}),
            (
                aumc_mod.aumc_rate_units(1.0),
                {
                    "val_var": "v",
                    "unit_var": "u",
                    "rate_uom": "r",
                    "stop_var": "s",
                    "interval": H,
                    "index_var": "t",
                    "id_var": "id",
                },
            ),
        ],
    )
    def test_returns_input_unchanged(self, fn: Any, kwargs: dict[str, Any]) -> None:
        df = pl.DataFrame({"v": [1.0], "u": ["mg"]})
        assert fn(df, **kwargs) is df
        assert fn(None, **kwargs) is None


# ── eICU ─────────────────────────────────────────────────────────────────


class TestEicuRateWithoutKg:
    def _df(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "id": [1, 2, 3],
                "t": [timedelta(0)] * 3,
                "v": ["0.5", "6", "4"],
                "drug": ["Drug A (mcg/kg/min)", "Drug B (mg/hr)", "Drug C (units/hr)"],
            },
            schema_overrides={"t": DUR},
        )

    def _run(self, monkeypatch: pytest.MonkeyPatch, **flags: bool) -> pl.DataFrame:
        monkeypatch.setattr(eicu_mod, "_add_weight_to_df", _weights({1: 80.0, 2: 80.0, 3: 80.0}))
        cb = eicu_mod.eicu_rate_without_kg(ml_to_mcg=1.0, **flags)
        return _nn(
            cb(self._df(), val_var="v", sub_var="drug", index_var="t", interval=H, id_var="id")
        ).sort("id")

    def test_per_minute_mcg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        out = self._run(monkeypatch)
        # units/... rates have no mcg equivalent and are dropped
        assert out["id"].to_list() == [1, 2]
        assert out["v"].to_list() == pytest.approx([40.0, 100.0])
        assert out["unit_var"].to_list() == ["mcg/min", "mcg/min"]

    def test_per_hour_mg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        out = self._run(monkeypatch, per_hour=True, return_mg=True)
        assert out["v"].to_list() == pytest.approx([2.4, 6.0])
        assert out["unit_var"].to_list() == ["mg/hr", "mg/hr"]

    def test_guards(self) -> None:
        cb = eicu_mod.eicu_rate_without_kg(ml_to_mcg=1.0)
        df = self._df()
        assert cb(None, val_var="v", sub_var="drug", index_var="t", interval=H, id_var="id") is None
        assert cb(df, val_var="v", sub_var="nope", index_var="t", interval=H, id_var="id") is df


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
        out = _nn(eicu_mod.eicu_dex_med(df, val_var="v", dur_var="d"))
        assert out.height == 0


# ── HiRID ────────────────────────────────────────────────────────────────


class TestHiridAdmissionType:
    def test_maps_apache_codes(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 1, 2, 3, 4],
                "v": [99.0, 98.0, 191.0, 999.0, 98.0],
                "sub": [9990002, 9990002, 9990004, 9990002, 123],
            }
        )
        out = _nn(hirid_mod.hirid_admission_type(df, val_var="v", sub_var="sub", id_var="id")).sort(
            "id"
        )
        # the last row per patient decides
        assert out["v"].to_list() == ["Cardiovascular", "Respiratory", "Other", "Other"]

    def test_guards(self) -> None:
        df = pl.DataFrame({"v": [1.0]})
        assert hirid_mod.hirid_admission_type(None, val_var="v", sub_var="s", id_var="i") is None
        assert hirid_mod.hirid_admission_type(df, val_var="v", sub_var=None, id_var="i") is df


class TestHiridDeathIcu:
    def test_last_row_of_dead_patients(self) -> None:
        general = pl.DataFrame({"patientid": [1, 2], "discharge_status": ["dead", "alive"]})
        env = {"general": SimpleNamespace(df=general)}
        df = pl.DataFrame(
            {
                "id": [1, 1, 2],
                "t": [H, 2 * H, H],
                "v": [0, 0, 0],
                "discharge_status": ["x", "y", "z"],
            },
            schema_overrides={"t": DUR},
        )
        out = _nn(hirid_mod.hirid_death_icu(df, val_var="v", env=env, index_var="t", id_var="id"))
        assert "discharge_status" not in out.columns
        assert out["id"].to_list() == [1]
        assert out["t"].to_list() == [2 * H]
        assert out["v"].to_list() == [True]

    def test_guard(self) -> None:
        df = pl.DataFrame({"v": [1]})
        assert hirid_mod.hirid_death_icu(df, val_var="v", index_var=None, id_var="id") is df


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
        frame: pl.DataFrame = cast(WinTable, out).df
        return frame.sort("id")

    def test_per_hour(self) -> None:
        out = self._run(H)
        # Cover the extra time added to an event span and the minimum duration for a single event.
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
        out = _nn(mimic_mod.mimv_rate(df, val_var="v", dur_var="d", amount_var="a", auom_var="au"))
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
        out = _nn(
            hirid_mod.hirid_rate(
                df, val_var="v", unit_var="u", index_var="t", id_var="id", interval=H
            )
        )
        # Drop the minority unit and divide the remaining sum by the interval in minutes.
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
        out = _nn(
            hirid_mod.hirid_rate_kg(
                df, val_var="v", unit_var="u", index_var="t", id_var="id", interval=H
            )
        )
        assert "weight" not in out.columns
        assert out["v"].to_list() == pytest.approx([1000.0 / 50.0 / 60.0])
        assert out["u"].to_list() == ["mcg/kg/min"]

    def test_until_end_joins_only_the_rows_of_one_infusion(self) -> None:
        # Infusion 1 has a start, an end and a dose, 2 no dose, 3 no end. 1 and 2 overlap. The last
        # two rows have no id of an infusion.
        df = pl.DataFrame(
            {
                "id": [1, 1, 1, 1, 1, 1, 2, 2, 2],
                "t": [h * H for h in (0, 1, 2, 4, 7, 9, 3, 5, 8)],
                "v": [None, 0.0, 250.0, 0.0, 0.0, 90.0, 80.0, 60.0, 70.0],
                "grp": [1, 2, 1, 2, 3, 3, 4, None, None],
                "status": [524, 524, 776, 776, 524, 520, 776, 524, 776],
            },
            schema_overrides={"t": DUR},
        )
        out = _nn(
            hirid_mod.hirid_until_end(
                df,
                val_var="v",
                grp_var="grp",
                status_var="status",
                index_var="t",
                id_var="id",
                interval=H,
            )
        ).sort("grp", "t")
        assert [(g, int(t / H), v) for g, t, v in out.select("grp", "t", "v").iter_rows()] == [
            (None, 5, 60.0),
            (None, 8, 70.0),
            *[(1, h, 250.0) for h in (0, 1, 2)],
            *[(2, h, 0.0) for h in (1, 2, 3, 4)],
            (3, 7, 0.0),
            (3, 9, 90.0),
            (4, 3, 80.0),
        ]

    @pytest.mark.parametrize(
        ("fn", "kwargs"),
        [
            (hirid_mod.hirid_until_end, {"val_var": "v", "grp_var": None}),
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
