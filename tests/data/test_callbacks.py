"""Unit tests for the item-level callback system (callbacks.py)."""

from __future__ import annotations

import operator
from datetime import timedelta

import polars as pl
import pytest

from pricu.core.tables import TsTable
from pricu.data.callbacks import (
    as_numeric,
    binary_op,
    combine_callbacks,
    comp_na,
    convert_unit,
    fahr_to_cels,
    identity_callback,
    parse_callback,
    set_val,
    transform_fun,
)
from pricu.data.callbacks.general import apply_map

# ── Transform functions ──────────────────────────────────────────────────


class TestFahrToCels:
    def test_basic(self) -> None:
        s = pl.Series("t", [212.0, 32.0, 98.6])
        result = fahr_to_cels(s)
        assert result.to_list() == pytest.approx([100.0, 0.0, 37.0])

    def test_nulls(self) -> None:
        s = pl.Series("t", [212.0, None, 32.0])
        result = fahr_to_cels(s)
        assert result[0] == pytest.approx(100.0)
        assert result[1] is None
        assert result[2] == pytest.approx(0.0)


class TestAsNumeric:
    def test_string_to_float(self) -> None:
        s = pl.Series("v", ["1.5", "2", "abc", None])
        result = as_numeric(s)
        assert result.dtype == pl.Float64
        assert result[0] == pytest.approx(1.5)
        assert result[1] == pytest.approx(2.0)
        assert result[2] is None
        assert result[3] is None


class TestBinaryOp:
    def test_multiply(self) -> None:
        fn = binary_op(operator.mul, 2.54)
        s = pl.Series("v", [1.0, 2.0, 3.0])
        result = fn(s)
        assert result.to_list() == pytest.approx([2.54, 5.08, 7.62])

    def test_divide(self) -> None:
        fn = binary_op(operator.truediv, 2.0)
        s = pl.Series("v", [10.0, 20.0])
        result = fn(s)
        assert result.to_list() == pytest.approx([5.0, 10.0])


class TestSetVal:
    def test_replaces_all(self) -> None:
        fn = set_val(True)
        s = pl.Series("v", [1.0, 2.0, 3.0])
        result = fn(s)
        assert len(result) == 3
        assert all(v == 1.0 for v in result.to_list())  # True cast to Float64

    def test_empty(self) -> None:
        fn = set_val(42)
        s = pl.Series("v", [], dtype=pl.Int64)
        result = fn(s)
        assert len(result) == 0


class TestCompNa:
    def test_basic(self) -> None:
        fn = comp_na(operator.ge, 4)
        s = pl.Series("v", [1, None, 5, 4, 3])
        result = fn(s)
        assert result.to_list() == [False, False, True, True, False]


class TestApplyMap:
    def test_maps_and_nulls_unmapped(self) -> None:
        fn = apply_map({"open": 4, "closed": 1})
        df = pl.DataFrame({"v": ["open", "closed", "other", None]})
        result = fn(df, val_var="v")
        assert result is not None
        assert result["v"].to_list() == [4, 1, None, None]

    def test_int_keys_and_mixed_values(self) -> None:
        fn = apply_map({"_bq_1": 1, "_bq_2": 2.5}, var="sub_var")
        df = pl.DataFrame({"item": ["1", "2", "3"], "val": [0.0, 0.0, 0.0]})
        result = fn(df, val_var="val", sub_var="item")
        assert result is not None
        assert result["val"].to_list() == [1.0, 2.5, None]


class TestIdentityCallback:
    def test_returns_same(self) -> None:
        s = pl.Series("v", [1.0, 2.0])
        assert identity_callback(s).to_list() == s.to_list()


# ── Callback factories ───────────────────────────────────────────────────


class TestTransformFun:
    def test_applies_function(self) -> None:
        cb = transform_fun(fahr_to_cels)
        df = pl.DataFrame({"val": [212.0, 32.0], "unit": ["F", "F"]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"].to_list() == pytest.approx([100.0, 0.0])

    def test_missing_val_var(self) -> None:
        cb = transform_fun(fahr_to_cels)
        df = pl.DataFrame({"other": [1.0]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result.shape == df.shape

    def test_none_val_var(self) -> None:
        cb = transform_fun(fahr_to_cels)
        df = pl.DataFrame({"val": [1.0]})
        result = cb(df, val_var=None, unit_var=None)
        assert result is not None
        assert result["val"].to_list() == [1.0]


class TestConvertUnit:
    def test_unconditional(self) -> None:
        """rgx=None → convert ALL rows."""
        cb = convert_unit(fahr_to_cels, "C")
        df = pl.DataFrame({"val": [212.0, 32.0], "unit": ["F", "F"]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"].to_list() == pytest.approx([100.0, 0.0])
        assert result["unit"].to_list() == ["C", "C"]

    def test_unconditional_empty_rgx(self) -> None:
        """rgx='' → same as None."""
        cb = convert_unit(fahr_to_cels, "C", rgx="")
        df = pl.DataFrame({"val": [98.6], "unit": ["F"]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"].to_list() == pytest.approx([37.0])
        assert result["unit"].to_list() == ["C"]

    def test_conditional_regex(self) -> None:
        """rgx='f' → only convert rows where unit matches."""
        cb = convert_unit(fahr_to_cels, "C", rgx="f")
        df = pl.DataFrame(
            {
                "val": [98.6, 37.0, 100.4],
                "unit": ["°F", "°C", "°f"],
            }
        )
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        # The unit regex matches case-insensitively.
        assert result["val"][0] == pytest.approx(37.0)
        assert result["val"][1] == pytest.approx(37.0)  # unchanged
        assert result["val"][2] == pytest.approx(38.0)
        assert result["unit"].to_list() == ["C", "°C", "C"]

    def test_no_unit_column(self) -> None:
        """When unit_var not in df, conditional convert is a no-op."""
        cb = convert_unit(fahr_to_cels, "C", rgx="f")
        df = pl.DataFrame({"val": [98.6]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"].to_list() == [98.6]

    def test_null_unit_values(self) -> None:
        """Null units should not match regex."""
        cb = convert_unit(fahr_to_cels, "C", rgx="f")
        df = pl.DataFrame(
            {
                "val": [98.6, 37.0],
                "unit": [None, "°C"],
            }
        )
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"][0] == pytest.approx(98.6)  # null unit → no match
        assert result["val"][1] == pytest.approx(37.0)

    def test_empty_dataframe(self) -> None:
        cb = convert_unit(fahr_to_cels, "C", rgx="f")
        df = pl.DataFrame({"val": [], "unit": []}).cast({"val": pl.Float64, "unit": pl.Utf8})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert len(result) == 0


class TestCombineCallbacks:
    def test_chains(self) -> None:
        cb = combine_callbacks(
            transform_fun(as_numeric),
            transform_fun(fahr_to_cels),
        )
        df = pl.DataFrame({"val": ["212", "32"], "unit": ["F", "F"]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"].to_list() == pytest.approx([100.0, 0.0])

    def test_empty_chain(self) -> None:
        cb = combine_callbacks()
        df = pl.DataFrame({"val": [1.0]})
        result = cb(df, val_var="val")
        assert result is not None
        assert result["val"].to_list() == [1.0]


# ── Parser ────────────────────────────────────────────────────────────────


class TestParseCallback:
    def test_none_returns_none(self) -> None:
        assert parse_callback(None) is None

    def test_eicu_temp(self) -> None:
        """eICU temp callback: cast to numeric then F→C."""
        cb = parse_callback(
            "combine_callbacks(transform_fun(as.numeric), transform_fun(fahr_to_cels))"
        )
        assert cb is not None
        df = pl.DataFrame({"val": ["212", "32"], "unit": ["F", "F"]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"].to_list() == pytest.approx([100.0, 0.0])

    def test_miiv_temp(self) -> None:
        """MIMIC-IV temp: convert_unit with regex 'f'."""
        cb = parse_callback("convert_unit(fahr_to_cels, 'C', 'f')")
        assert cb is not None
        df = pl.DataFrame(
            {
                "val": [98.6, 37.0],
                "unit": ["°F", "°C"],
            }
        )
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"][0] == pytest.approx(37.0)
        assert result["val"][1] == pytest.approx(37.0)  # unchanged
        assert result["unit"].to_list() == ["C", "°C"]

    def test_convert_unit_without_regex_converts_all_rows(self) -> None:
        """Temperature: convert_unit without a unit regex → all rows."""
        cb = parse_callback("convert_unit(fahr_to_cels, 'C')")
        assert cb is not None
        df = pl.DataFrame({"val": [98.6, 100.4], "unit": ["F", "F"]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"].to_list() == pytest.approx([37.0, 38.0])
        assert result["unit"].to_list() == ["C", "C"]

    def test_binary_op(self) -> None:
        cb = parse_callback("transform_fun(binary_op(`*`, 2.54))")
        assert cb is not None
        df = pl.DataFrame({"val": [1.0, 2.0]})
        result = cb(df, val_var="val")
        assert result is not None
        assert result["val"].to_list() == pytest.approx([2.54, 5.08])

    def test_transform_fun_as_numeric(self) -> None:
        cb = parse_callback("transform_fun(as.numeric)")
        assert cb is not None
        df = pl.DataFrame({"val": ["3.14", "bad"]})
        result = cb(df, val_var="val")
        assert result is not None
        assert result["val"][0] == pytest.approx(3.14)
        assert result["val"][1] is None

    def test_identity_callback(self) -> None:
        cb = parse_callback("identity_callback")
        assert callable(cb)

    def test_convert_unit_with_binary_op(self) -> None:
        cb = parse_callback("convert_unit(binary_op(`*`, 7.6), 'mmHg', 'None|Geen')")
        assert cb is not None
        df = pl.DataFrame(
            {
                "val": [10.0, 20.0, 5.0],
                "unit": ["None", "kPa", "Geen"],
            }
        )
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"][0] == pytest.approx(76.0)
        assert result["val"][1] == pytest.approx(20.0)  # no match
        assert result["val"][2] == pytest.approx(38.0)

    def test_invalid_callback(self) -> None:
        with pytest.raises(ValueError, match="Failed to parse"):
            parse_callback("nonexistent_function()")

    def test_combine_with_identity(self) -> None:
        cb = parse_callback(
            "combine_callbacks("
            "transform_fun(as.numeric), "
            "convert_unit(identity_callback, 'mmHg', ''))"
        )
        assert cb is not None
        df = pl.DataFrame({"val": ["120"], "unit": ["mmHg"]})
        result = cb(df, val_var="val", unit_var="unit")
        assert result is not None
        assert result["val"][0] == pytest.approx(120.0)
        assert result["unit"][0] == "mmHg"


class TestCarryUnits:
    """``_carry_units`` preserves source units during direct construction, like ``_rebuild``."""

    def test_collects_surviving_columns_from_multiple_sources(self) -> None:
        from pricu.core.tables import TsTable
        from pricu.data.callbacks.concept_callbacks._common import _carry_units

        po2 = TsTable(
            {"id": [1], "t": [timedelta(0)], "po2": [90.0]},
            id_vars=["id"],
            index_var="t",
            interval=timedelta(hours=1),
            units={"po2": "mmHg"},
        )
        fio2 = TsTable(
            {"id": [1], "t": [timedelta(0)], "fio2": [40.0]},
            id_vars=["id"],
            index_var="t",
            interval=timedelta(hours=1),
            units={"fio2": "%"},
        )
        merged_df = pl.DataFrame({"id": [1], "t": [timedelta(0)], "po2": [90.0], "fio2": [40.0]})

        assert _carry_units(merged_df, po2, fio2) == {"po2": "mmHg", "fio2": "%"}

    def test_drops_units_for_absent_columns_and_none_sources(self) -> None:
        from pricu.core.tables import TsTable
        from pricu.data.callbacks.concept_callbacks._common import _carry_units

        src = TsTable(
            {"id": [1], "t": [timedelta(0)], "lact": [1.0]},
            id_vars=["id"],
            index_var="t",
            interval=timedelta(hours=1),
            units={"lact": "mmol/l"},
        )
        # Output column renamed away → no surviving unit; None sources ignored.
        renamed = pl.DataFrame({"id": [1], "t": [timedelta(0)], "lact24": [1.0]})
        assert _carry_units(renamed, None, src) is None
        # Same-name survival keeps the unit.
        kept = pl.DataFrame({"id": [1], "t": [timedelta(0)], "lact": [1.0]})
        assert _carry_units(kept, src) == {"lact": "mmol/l"}


class TestBooleanOrCallback:
    """Treatment indicators combine sub-indicators with a row-wise any()."""

    def test_three_valued_any(self) -> None:
        from pricu.core.tables import TsTable
        from pricu.data.callbacks.concept_callbacks import anti_coag_ind

        t = [timedelta(hours=h) for h in range(4)]
        hep = TsTable(
            {"id": [1, 1, 1, 1], "t": t, "hep_ind": [True, None, None, False]},
            id_vars=["id"],
            index_var="t",
            interval=timedelta(hours=1),
        )
        oth = TsTable(
            {"id": [1, 1, 1, 1], "t": t, "oth_anti_coag_ind": [None, None, False, False]},
            id_vars=["id"],
            index_var="t",
            interval=timedelta(hours=1),
        )
        res = anti_coag_ind({"hep_ind": hep, "oth_anti_coag_ind": oth})
        out = res.sort("t")
        assert out["anti_coag_ind"].to_list() == [True, None, None, False]
        assert "hep_ind" not in out.columns
        assert "oth_anti_coag_ind" not in out.columns

    def test_single_true_wins_over_missing(self) -> None:
        from pricu.core.tables import TsTable
        from pricu.data.callbacks.concept_callbacks import pain_killer_ind

        op = TsTable(
            {"id": [1], "t": [timedelta(0)], "op_pain_ind": [True]},
            id_vars=["id"],
            index_var="t",
            interval=timedelta(hours=1),
        )
        nonop = TsTable(
            {"id": [2], "t": [timedelta(0)], "nonop_pain_ind": [True]},
            id_vars=["id"],
            index_var="t",
            interval=timedelta(hours=1),
        )
        res = pain_killer_ind({"op_pain_ind": op, "nonop_pain_ind": nonop})
        out = res.sort("id")
        assert out["pain_killer_ind"].to_list() == [True, True]


class TestSuspInfMissingInput:
    """susp_inf needs antibiotics and sampling; without one it is empty and says why."""

    @staticmethod
    def _tbl(name: str, n: int) -> TsTable:
        df = pl.DataFrame(
            {"id": list(range(n)), "t": [timedelta(0)] * n, name: [True] * n},
            schema={"id": pl.Int64, "t": pl.Duration("us"), name: pl.Boolean},
        )
        return TsTable(df, id_vars=["id"], index_var="t", interval=timedelta(hours=1))

    def test_no_samp_gives_empty_result_and_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        from pricu.data.callbacks.concept_callbacks import susp_inf

        with caplog.at_level("WARNING", logger="pricu.data.callbacks.concept_callbacks.sepsis"):
            res = susp_inf({"abx_ind": self._tbl("abx_ind", 2), "samp": self._tbl("samp", 0)})
        assert len(res) == 0
        assert "susp_inf" in res.columns
        messages = [r.getMessage() for r in caplog.records]
        assert any("no data for 'samp'" in m for m in messages), messages

    def test_both_inputs_present_does_not_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        from pricu.data.callbacks.concept_callbacks import susp_inf

        with caplog.at_level("WARNING", logger="pricu.data.callbacks.concept_callbacks.sepsis"):
            susp_inf({"abx_ind": self._tbl("abx_ind", 1), "samp": self._tbl("samp", 1)})
        assert not [r for r in caplog.records if "susp_inf is empty" in r.getMessage()]
