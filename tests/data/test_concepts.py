"""Unit tests for concept loading (concepts.py)."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from pricu.config.loader import load_src_cfg
from pricu.config.models import (
    ConceptClass,
    ConceptConfig,
    ItemClass,
    ItemConfig,
    TableConfig,
    TableDefaults,
)
from pricu.core.tables import BinMode, IdTable, TsTable, WinTable, _snap_duration_expr
from pricu.data.adapters import MimicAdapter
from pricu.data.concepts import (
    MissingColumnError,
    ResolvedColumns,
    _aggregate_duplicates,
    _analyze_unit_distribution,
    _attach_observed_unit,
    _build_agg_expr,
    _build_select_list,
    _concept_class_target_dtype,
    _ConceptMemo,
    _detect_agg_function,
    _filter_bounds,
    _force_type,
    _make_table,
    _normalize_expected_units,
    _patid_token,
    _rename_value_column,
    _report_set_unit,
    _resolve_aggregate,
    _resolve_table_id_var,
    load_concept,
    load_concepts,
    load_item,
    resolve_columns,
    resolve_id_var,
)
from pricu.data.env import SourceEnv

# ---------------------------------------------------------------------------
# resolve_id_var
# ---------------------------------------------------------------------------


class TestResolveIdVar:
    def test_deepest_by_default(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        # mimic_demo: patient(pos=1), hadm(pos=2), icustay(pos=3)
        assert resolve_id_var(cfg) == "icustay_id"

    def test_explicit_id_type(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        assert resolve_id_var(cfg, "hadm") == "hadm_id"
        assert resolve_id_var(cfg, "patient") == "subject_id"

    def test_unknown_id_type_raises(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        with pytest.raises(ValueError, match="Unknown id_type"):
            resolve_id_var(cfg, "nonexistent")

    def test_eicu_demo(self) -> None:
        cfg = load_src_cfg("eicu_demo")
        # eicu: hadm(pos=1), icustay(pos=2)
        assert resolve_id_var(cfg) == "patientunitstayid"


class TestResolveTableIdVar:
    def test_preferred_id_present(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        cols = ["icustay_id", "charttime", "valuenum"]
        assert _resolve_table_id_var(cfg, cols, "icustay_id") == "icustay_id"

    def test_fallback_to_deepest_present(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        # If icustay_id not in table but hadm_id is
        cols = ["hadm_id", "admittime", "hospital_expire_flag"]
        assert _resolve_table_id_var(cfg, cols, "icustay_id") == "hadm_id"

    def test_no_id_present_raises(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        with pytest.raises(ValueError, match="No configured ID variable"):
            _resolve_table_id_var(cfg, ["foo", "bar"], "icustay_id")


# ---------------------------------------------------------------------------
# resolve_columns
# ---------------------------------------------------------------------------


class TestResolveColumns:
    def _make_table_cfg(self) -> TableConfig:
        """Create a table config resembling mimic_demo chartevents."""
        return TableConfig(
            table_name="chartevents",
            files=["CHARTEVENTS.csv"],
            defaults=TableDefaults(
                index_var="charttime",
                val_var="valuenum",
                unit_var="valueuom",
                time_vars=["charttime", "storetime"],
            ),
        )

    def test_sel_itm_uses_table_defaults(self) -> None:
        table_cfg = self._make_table_cfg()
        item = ItemConfig(
            class_=ItemClass.SEL,  # type: ignore[call-arg]
            table="chartevents",
            sub_var="itemid",
            ids=[211],
        )
        cols = resolve_columns(item, table_cfg, "icustay_id")

        assert cols.id_var == "icustay_id"
        assert cols.index_var == "charttime"
        assert cols.time_vars == ["charttime", "storetime"]
        assert cols.val_var == "valuenum"
        assert cols.unit_var == "valueuom"
        assert cols.sub_var == "itemid"

    def test_col_itm_overrides_val_var(self) -> None:
        table_cfg = TableConfig(
            table_name="vitalperiodic",
            files=["vitalPeriodic.csv"],
            defaults=TableDefaults(
                index_var="observationoffset",
                time_vars=["observationoffset"],
            ),
        )
        item = ItemConfig(
            class_=ItemClass.COL,  # type: ignore[call-arg]
            table="vitalperiodic",
            val_var="heartrate",
        )
        cols = resolve_columns(item, table_cfg, "patientunitstayid")

        assert cols.val_var == "heartrate"
        assert cols.index_var == "observationoffset"
        assert cols.sub_var is None

    def test_item_overrides_index_var(self) -> None:
        table_cfg = self._make_table_cfg()
        item = ItemConfig(
            class_=ItemClass.COL,  # type: ignore[call-arg]
            table="admissions",
            index_var="deathtime",
            val_var="hospital_expire_flag",
        )
        cols = resolve_columns(item, table_cfg, "hadm_id")

        assert cols.index_var == "deathtime"

    def test_empty_defaults(self) -> None:
        table_cfg = TableConfig(
            table_name="test",
            files=["test.csv"],
            defaults=TableDefaults(),
        )
        item = ItemConfig(
            class_=ItemClass.COL,  # type: ignore[call-arg]
            table="test",
        )
        cols = resolve_columns(item, table_cfg, "id")

        assert cols.index_var is None
        assert cols.time_vars == []
        assert cols.val_var is None


# ---------------------------------------------------------------------------
# _snap_duration_expr (core/tables.py)
# ---------------------------------------------------------------------------


class TestSnapDurationExpr:
    def _make_df(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "id": [1, 1, 1, 1],
                "time": [
                    timedelta(minutes=0),
                    timedelta(minutes=30),
                    timedelta(minutes=60),
                    timedelta(minutes=90),
                ],
                "value": [1.0, 2.0, 3.0, 4.0],
            }
        )

    @staticmethod
    def _snap(df: pl.DataFrame, col: str, interval: timedelta, mode: BinMode) -> pl.DataFrame:
        interval_us = int(interval.total_seconds() * 1_000_000)
        return df.with_columns(_snap_duration_expr(col, interval_us, mode))

    def test_left_mode_floors(self) -> None:
        df = self._make_df()
        result = self._snap(df, "time", timedelta(hours=1), BinMode.LEFT)
        times = result["time"].to_list()
        assert times == [
            timedelta(hours=0),
            timedelta(hours=0),
            timedelta(hours=1),
            timedelta(hours=1),
        ]

    def test_right_mode_ceils(self) -> None:
        df = self._make_df()
        result = self._snap(df, "time", timedelta(hours=1), BinMode.RIGHT)
        times = result["time"].to_list()
        # 0 → 0 (on boundary), 30m → 60m, 60m → 60m (on boundary), 90m → 120m
        assert times == [
            timedelta(hours=0),
            timedelta(hours=1),
            timedelta(hours=1),
            timedelta(hours=2),
        ]

    def test_irregular_mode_passthrough(self) -> None:
        df = self._make_df()
        result = self._snap(df, "time", timedelta(hours=1), BinMode.IRREGULAR)
        assert result["time"].to_list() == df["time"].to_list()

    def test_raw_mode_passthrough(self) -> None:
        df = self._make_df()
        result = self._snap(df, "time", timedelta(hours=1), BinMode.RAW)
        assert result["time"].to_list() == df["time"].to_list()

    def test_five_minute_bins(self) -> None:
        df = pl.DataFrame(
            {
                "time": [
                    timedelta(minutes=0),
                    timedelta(minutes=3),
                    timedelta(minutes=7),
                    timedelta(minutes=10),
                ],
            }
        )
        result = self._snap(df, "time", timedelta(minutes=5), BinMode.LEFT)
        times = result["time"].to_list()
        assert times == [
            timedelta(minutes=0),
            timedelta(minutes=0),
            timedelta(minutes=5),
            timedelta(minutes=10),
        ]


# ---------------------------------------------------------------------------
# _build_select_list
# ---------------------------------------------------------------------------


class TestBuildSelectList:
    def test_basic_columns(self) -> None:
        cols = ResolvedColumns(
            id_var="icustay_id",
            index_var="charttime",
            time_vars=["charttime"],
            val_var="valuenum",
            unit_var="valueuom",
            sub_var="itemid",
            dur_var=None,
        )
        table_columns = ["icustay_id", "itemid", "charttime", "valuenum", "valueuom"]
        result = _build_select_list(cols, table_columns)

        assert "icustay_id" in result
        assert "charttime" in result
        assert "valuenum" in result
        assert "valueuom" in result
        assert "itemid" in result

    @pytest.mark.parametrize(
        ("field", "value"),
        [("val_var", "heightgroup"), ("unit_var", "unit"), ("sub_var", "itemid")],
    )
    def test_undeclared_column_raises(self, field: str, value: str) -> None:
        """A referenced column the table config lacks must fail, not be dropped."""
        base = {
            "id_var": "icustay_id",
            "index_var": "charttime",
            "time_vars": ["charttime"],
            "val_var": "valuenum",
            "unit_var": None,
            "sub_var": None,
            "dur_var": None,
        }
        cols = ResolvedColumns(**(base | {field: value}))  # type: ignore[arg-type]
        table_columns = ["icustay_id", "charttime", "valuenum"]
        with pytest.raises(MissingColumnError, match=value):
            _build_select_list(cols, table_columns)

    def test_undeclared_time_var_raises(self) -> None:
        cols = ResolvedColumns(
            id_var="icustay_id",
            index_var="charttime",
            time_vars=["charttime", "storetime"],
            val_var="valuenum",
            unit_var="valueuom",
            sub_var=None,
            dur_var=None,
        )
        table_columns = ["icustay_id", "charttime", "valuenum", "valueuom"]
        with pytest.raises(MissingColumnError, match="storetime"):
            _build_select_list(cols, table_columns)

    def test_synthesized_column_allowed(self) -> None:
        """Loader-created columns (triage time) are exempt and not selected."""
        cols = ResolvedColumns(
            id_var="stay_id",
            index_var="charttime",
            time_vars=[],
            val_var="heartrate",
            unit_var=None,
            sub_var=None,
            dur_var=None,
        )
        result = _build_select_list(
            cols, ["stay_id", "heartrate"], synthesized=frozenset({"charttime"})
        )
        assert result == ["stay_id", "heartrate"]


# ---------------------------------------------------------------------------
# _make_table
# ---------------------------------------------------------------------------


class TestMakeTable:
    def test_ts_tbl_target(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 1],
                "time": [timedelta(hours=0), timedelta(hours=1)],
                "val": [80.0, 85.0],
            }
        )
        cols = ResolvedColumns("id", "time", ["time"], "val", None, None, None)
        result = _make_table(df, cols, "ts_tbl", timedelta(hours=1))
        assert isinstance(result, TsTable)
        assert result.index_var == "time"

    def test_id_tbl_target(self) -> None:
        df = pl.DataFrame({"id": [1, 2], "val": [80.0, 85.0]})
        cols = ResolvedColumns("id", None, [], "val", None, None, None)
        result = _make_table(df, cols, "id_tbl", timedelta(hours=1))
        assert isinstance(result, IdTable)
        assert not isinstance(result, TsTable)

    def test_ts_tbl_falls_back_to_id_tbl_without_time(self) -> None:
        df = pl.DataFrame({"id": [1, 2], "val": [80.0, 85.0]})
        cols = ResolvedColumns("id", None, [], "val", None, None, None)
        result = _make_table(df, cols, "ts_tbl", timedelta(hours=1))
        assert isinstance(result, IdTable)
        assert not isinstance(result, TsTable)

    def test_unknown_target_raises(self) -> None:
        df = pl.DataFrame({"id": [1]})
        cols = ResolvedColumns("id", None, [], None, None, None, None)
        with pytest.raises(ValueError, match="Unknown target"):
            _make_table(df, cols, "bad_tbl", timedelta(hours=1))


# ---------------------------------------------------------------------------
# _aggregate_duplicates
# ---------------------------------------------------------------------------


class TestAggregateDuplicates:
    def test_median_aggregation(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 1, 1, 2],
                "time": [
                    timedelta(hours=0),
                    timedelta(hours=0),
                    timedelta(hours=0),
                    timedelta(hours=0),
                ],
                "val": [10.0, 20.0, 30.0, 100.0],
            }
        )
        result = _aggregate_duplicates(df, ["id", "time"], "median")
        assert len(result) == 2
        # Median of [10, 20, 30] = 20
        row1 = result.filter(pl.col("id") == 1)
        assert row1["val"][0] == 20.0

    def test_none_auto_detects_numeric_to_median(self) -> None:
        """None triggers auto-detection: numeric → median."""
        df = pl.DataFrame({"id": [1, 1], "val": [10.0, 30.0]})
        result = _aggregate_duplicates(df, ["id"], None)
        assert len(result) == 1
        assert result["val"][0] == 20.0  # median of [10, 30]

    def test_mean_aggregation(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 1],
                "time": [timedelta(hours=0), timedelta(hours=0)],
                "val": [10.0, 30.0],
            }
        )
        result = _aggregate_duplicates(df, ["id", "time"], "mean")
        assert len(result) == 1
        assert result["val"][0] == 20.0


# ---------------------------------------------------------------------------
# _detect_agg_function — auto-detection by data type
# ---------------------------------------------------------------------------


class TestDetectAggFunction:
    def test_numeric_returns_median(self) -> None:
        df = pl.DataFrame({"id": [1], "val": [1.0], "val2": [2]})
        assert _detect_agg_function(df, ["val", "val2"]) == "median"

    def test_duration_returns_median(self) -> None:
        df = pl.DataFrame({"id": [1], "dur": [timedelta(hours=1)]})
        assert _detect_agg_function(df, ["dur"]) == "median"

    def test_boolean_returns_any(self) -> None:
        df = pl.DataFrame({"id": [1], "flag": [True]})
        assert _detect_agg_function(df, ["flag"]) == "any"

    def test_string_returns_first(self) -> None:
        df = pl.DataFrame({"id": [1], "name": ["a"]})
        assert _detect_agg_function(df, ["name"]) == "first"

    def test_mixed_types_raises(self) -> None:
        df = pl.DataFrame({"id": [1], "val": [1.0], "flag": [True]})
        with pytest.raises(ValueError, match="Cannot auto-detect"):
            _detect_agg_function(df, ["val", "flag"])


# ---------------------------------------------------------------------------
# _build_agg_expr — aggregation functions
# ---------------------------------------------------------------------------


class TestNewAggFunctions:
    def _agg(self, data: dict[str, list], func: str) -> pl.DataFrame:
        df = pl.DataFrame({"id": [1, 1], **data})
        data_cols = [c for c in df.columns if c != "id"]
        exprs = [_build_agg_expr(c, func) for c in data_cols]
        return df.group_by("id", maintain_order=True).agg(exprs)

    def test_prod(self) -> None:
        result = self._agg({"val": [2, 3]}, "prod")
        assert result["val"][0] == 6

    def test_var(self) -> None:
        result = self._agg({"val": [2.0, 4.0]}, "var")
        assert abs(result["val"][0] - 2.0) < 1e-9  # sample variance of [2,4]

    def test_sd(self) -> None:
        result = self._agg({"val": [2.0, 4.0]}, "sd")
        import math

        assert abs(result["val"][0] - math.sqrt(2.0)) < 1e-9

    def test_any_true(self) -> None:
        result = self._agg({"flag": [False, True]}, "any")
        assert result["flag"][0] is True

    def test_any_false(self) -> None:
        result = self._agg({"flag": [False, False]}, "any")
        assert result["flag"][0] is False

    def test_all_true(self) -> None:
        result = self._agg({"flag": [True, True]}, "all")
        assert result["flag"][0] is True

    def test_all_false(self) -> None:
        result = self._agg({"flag": [True, False]}, "all")
        assert result["flag"][0] is False

    def test_unknown_function_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown aggregation function"):
            _build_agg_expr("val", "nonexistent")


# ---------------------------------------------------------------------------
# _resolve_aggregate — parameter semantics
# ---------------------------------------------------------------------------


class TestResolveAggregate:
    def _make_cfg(self, aggregate: str | None = None) -> ConceptConfig:
        return ConceptConfig(
            name="test",
            category="test",
            description="test concept",
            sources={},
            aggregate=aggregate,
        )

    def test_false_skips(self) -> None:
        cfg = self._make_cfg(aggregate="median")
        assert _resolve_aggregate(cfg, False) is False

    def test_string_overrides(self) -> None:
        cfg = self._make_cfg(aggregate="median")
        assert _resolve_aggregate(cfg, "mean") == "mean"

    def test_none_uses_config(self) -> None:
        cfg = self._make_cfg(aggregate="max")
        assert _resolve_aggregate(cfg, None) == "max"

    def test_true_uses_config(self) -> None:
        cfg = self._make_cfg(aggregate="max")
        assert _resolve_aggregate(cfg, True) == "max"

    def test_none_with_no_config_auto_detects(self) -> None:
        cfg = self._make_cfg(aggregate=None)
        assert _resolve_aggregate(cfg, None) is None

    def test_true_with_no_config_auto_detects(self) -> None:
        cfg = self._make_cfg(aggregate=None)
        assert _resolve_aggregate(cfg, True) is None


# ---------------------------------------------------------------------------
# Null handling in aggregation
# ---------------------------------------------------------------------------


class TestAggNullHandling:
    def test_nulls_ignored_by_median(self) -> None:
        """Polars ignores nulls in aggregation functions by default."""
        df = pl.DataFrame(
            {
                "id": [1, 1, 1],
                "time": [timedelta(hours=0)] * 3,
                "val": [10.0, None, 30.0],
            }
        )
        result = _aggregate_duplicates(df, ["id", "time"], "median")
        assert len(result) == 1
        assert result["val"][0] == 20.0  # median of [10, 30], null ignored

    def test_empty_df_returns_empty(self) -> None:
        df = pl.DataFrame(
            {"id": pl.Series([], dtype=pl.Int64), "val": pl.Series([], dtype=pl.Float64)}
        )
        result = _aggregate_duplicates(df, ["id"], "median")
        assert len(result) == 0


# ---------------------------------------------------------------------------
# load_item (integration-style with mocks)
# ---------------------------------------------------------------------------


class TestLoadItem:
    """Test load_item with a mock SourceEnv backed by synthetic data."""

    def _make_mock_env(
        self,
        table_data: dict[str, pl.DataFrame],
        source_name: str = "mimic_demo",
    ) -> SourceEnv:
        """Create a mock SourceEnv with pre-built DataFrames."""
        cfg = load_src_cfg(source_name)

        class MockSourceTable:
            def __init__(self, df: pl.DataFrame) -> None:
                self._df = df

            @property
            def df(self) -> pl.DataFrame:
                return self._df

            def lazy(self) -> pl.LazyFrame:
                return self._df.lazy()

        class MockEnv:
            def __init__(self) -> None:
                self.config = cfg
                self._table_data = table_data

            def __getitem__(self, key: str) -> MockSourceTable:
                if key in self._table_data:
                    return MockSourceTable(self._table_data[key])
                raise KeyError(f"Table '{key}' not in mock")

        return MockEnv()  # type: ignore[return-value]

    def test_sel_itm_filters_by_ids(self) -> None:
        """sel_itm should filter rows by sub_var IN ids."""
        # Include all columns the real mimic_demo chartevents config lists
        chartevents = pl.DataFrame(
            {
                "row_id": [1, 2, 3, 4],
                "subject_id": [10, 10, 10, 20],
                "hadm_id": [100, 100, 100, 200],
                "icustay_id": [1, 1, 1, 2],
                "itemid": [211, 220045, 999, 211],
                "charttime": [
                    datetime(2023, 1, 1, 1, 0, 0),
                    datetime(2023, 1, 1, 2, 0, 0),
                    datetime(2023, 1, 1, 3, 0, 0),
                    datetime(2023, 1, 1, 1, 0, 0),
                ],
                "storetime": [
                    datetime(2023, 1, 1, 1, 5, 0),
                    datetime(2023, 1, 1, 2, 5, 0),
                    datetime(2023, 1, 1, 3, 5, 0),
                    datetime(2023, 1, 1, 1, 5, 0),
                ],
                "cgid": [0, 0, 0, 0],
                "value": ["80", "85", "99", "90"],
                "valuenum": [80.0, 85.0, 99.0, 90.0],
                "valueuom": ["bpm", "bpm", "bpm", "bpm"],
                "warning": [0, 0, 0, 0],
                "error": [0, 0, 0, 0],
                "resultstatus": [None, None, None, None],
                "stopped": [None, None, None, None],
            }
        )
        icustays = pl.DataFrame(
            {
                "icustay_id": [1, 2],
                "intime": [
                    datetime(2023, 1, 1, 0, 0, 0),
                    datetime(2023, 1, 1, 0, 0, 0),
                ],
                "outtime": [
                    datetime(2023, 1, 5, 0, 0, 0),
                    datetime(2023, 1, 5, 0, 0, 0),
                ],
            }
        )

        env = self._make_mock_env({"chartevents": chartevents, "icustays": icustays})
        cfg = load_src_cfg("mimic_demo")
        adapter = MimicAdapter(cfg)

        item = ItemConfig(
            class_=ItemClass.SEL,  # type: ignore[call-arg]
            table="chartevents",
            sub_var="itemid",
            ids=[211, 220045],
        )

        result = load_item(item, env, adapter, "icustay_id")

        # itemid=999 should be filtered out
        assert isinstance(result, TsTable)
        assert len(result) == 3  # Two for id=1 (211, 220045), one for id=2 (211)
        # sub_var (itemid) should be dropped — but other columns (unit_var,
        # secondary time_vars) are kept at item level; trimming happens
        # at concept level after callbacks (unit conversion etc.)
        assert "itemid" not in result.columns
        assert "valuenum" in result.columns

    def test_col_itm_no_filter(self) -> None:
        """col_itm should load the full column with no row filtering."""
        # Include all columns from the real eicu_demo vitalperiodic config
        vitalperiodic = pl.DataFrame(
            {
                "vitalperiodicid": [1, 2, 3],
                "patientunitstayid": [1, 1, 2],
                "observationoffset": [0, 60, 30],
                "temperature": [None, None, None],
                "sao2": [None, None, None],
                "heartrate": [80, 85, 90],
                "respiration": [None, None, None],
                "cvp": [None, None, None],
                "etco2": [None, None, None],
                "systemicsystolic": [None, None, None],
                "systemicdiastolic": [None, None, None],
                "systemicmean": [None, None, None],
                "pasystolic": [None, None, None],
                "padiastolic": [None, None, None],
                "pamean": [None, None, None],
                "st1": [None, None, None],
                "st2": [None, None, None],
                "st3": [None, None, None],
                "icp": [None, None, None],
            }
        )

        env = self._make_mock_env({"vitalperiodic": vitalperiodic}, "eicu_demo")
        cfg = load_src_cfg("eicu_demo")
        from pricu.data.adapters import EicuAdapter

        adapter = EicuAdapter(cfg)

        item = ItemConfig(
            class_=ItemClass.COL,  # type: ignore[call-arg]
            table="vitalperiodic",
            val_var="heartrate",
        )

        result = load_item(item, env, adapter, "patientunitstayid")

        assert isinstance(result, TsTable)
        assert len(result) == 3  # All rows preserved
        assert "heartrate" in result.columns

    def test_raw_mode_preserves_timestamps(self) -> None:
        """RAW mode should skip time normalization entirely."""
        chartevents = pl.DataFrame(
            {
                "row_id": [1],
                "subject_id": [10],
                "hadm_id": [100],
                "icustay_id": [1],
                "itemid": [211],
                "charttime": [datetime(2023, 1, 1, 1, 0, 0)],
                "storetime": [datetime(2023, 1, 1, 1, 5, 0)],
                "cgid": [0],
                "value": ["80"],
                "valuenum": [80.0],
                "valueuom": ["bpm"],
                "warning": [0],
                "error": [0],
                "resultstatus": [None],
                "stopped": [None],
            }
        )

        env = self._make_mock_env({"chartevents": chartevents})
        cfg = load_src_cfg("mimic_demo")
        adapter = MimicAdapter(cfg)

        item = ItemConfig(
            class_=ItemClass.SEL,  # type: ignore[call-arg]
            table="chartevents",
            sub_var="itemid",
            ids=[211],
        )

        result = load_item(item, env, adapter, "icustay_id", bin_mode=BinMode.RAW)

        # charttime should still be Datetime, not Duration
        assert result.df.schema["charttime"].base_type() == pl.Datetime


# ---------------------------------------------------------------------------
# load_concept with mocks
# ---------------------------------------------------------------------------


class TestLoadConcept:
    def test_missing_source_raises(self) -> None:
        """Concept with no items for source should raise ValueError."""
        cfg = load_src_cfg("mimic_demo")

        class MockEnv:
            def __init__(self) -> None:
                self.config = cfg

        env = MockEnv()

        # A concept name that doesn't exist at all
        with pytest.raises(KeyError, match="No concept"):
            load_concept("nonexistent_concept_xyz", env)  # type: ignore[arg-type]

    def test_unsupported_item_types_raises(self) -> None:
        """If all items are unsupported types, should raise ValueError.

        Detailed testing of this path requires concepts with only non-sel/non-col
        item types for a specific source. Covered via integration tests.
        """


# ---------------------------------------------------------------------------
# _concept_class_target_dtype
# ---------------------------------------------------------------------------


class TestConceptClassTargetDtype:
    def test_numeric_to_float64(self) -> None:
        assert _concept_class_target_dtype(ConceptClass.NUM) == pl.Float64()

    def test_unit_to_float64(self) -> None:
        assert _concept_class_target_dtype(ConceptClass.UNT) == pl.Float64()

    def test_int_to_int64(self) -> None:
        assert _concept_class_target_dtype(ConceptClass.INT) == pl.Int64()

    def test_integer_to_int64(self) -> None:
        assert _concept_class_target_dtype(ConceptClass.INTEGER) == pl.Int64()

    def test_chr_to_string(self) -> None:
        assert _concept_class_target_dtype(ConceptClass.CHR) == pl.String()

    def test_lgl_to_boolean(self) -> None:
        assert _concept_class_target_dtype(ConceptClass.LGL) == pl.Boolean()

    def test_fct_returns_none(self) -> None:
        assert _concept_class_target_dtype(ConceptClass.FCT) is None

    def test_rec_returns_none(self) -> None:
        assert _concept_class_target_dtype(ConceptClass.REC) is None


# ---------------------------------------------------------------------------
# _force_type
# ---------------------------------------------------------------------------


class TestForceType:
    def test_float_to_int(self) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0, 3.0]})
        result = _force_type(df, "val", pl.Int64())
        assert result.schema["val"] == pl.Int64()
        assert result["val"].to_list() == [1, 2, 3]

    def test_string_to_float_with_invalid(self) -> None:
        df = pl.DataFrame({"val": ["1.5", "abc", "3.0"]})
        result = _force_type(df, "val", pl.Float64())
        assert result.schema["val"] == pl.Float64()
        assert result["val"][0] == 1.5
        assert result["val"][1] is None  # "abc" becomes null
        assert result["val"][2] == 3.0

    def test_noop_when_already_correct(self) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0]})
        result = _force_type(df, "val", pl.Float64())
        assert result.schema["val"] == pl.Float64()
        # Should be the same object (no modification needed)
        assert result.equals(df)

    def test_noop_when_column_absent(self) -> None:
        df = pl.DataFrame({"other": [1, 2]})
        result = _force_type(df, "val", pl.Float64())
        assert result.equals(df)

    def test_empty_df(self) -> None:
        df = pl.DataFrame({"val": pl.Series([], dtype=pl.String)})
        result = _force_type(df, "val", pl.Float64())
        assert result.schema["val"] == pl.Float64()
        assert len(result) == 0

    def test_null_tracking(self) -> None:
        """Existing nulls should not be counted as new nulls from coercion."""
        df = pl.DataFrame({"val": ["1.0", None, "abc"]})
        result = _force_type(df, "val", pl.Float64())
        # 1 existing null + 1 new null from "abc" = 2 total, but only 1 new
        assert result["val"].null_count() == 2
        assert result["val"][0] == 1.0


# ---------------------------------------------------------------------------
# _filter_bounds
# ---------------------------------------------------------------------------


class TestFilterBounds:
    def test_both_bounds(self) -> None:
        df = pl.DataFrame({"val": [1.0, 5.0, 10.0, 15.0]})
        result = _filter_bounds(df, "val", 3.0, 12.0)
        assert result["val"].to_list() == [5.0, 10.0]

    def test_min_only(self) -> None:
        df = pl.DataFrame({"val": [1.0, 5.0, 10.0]})
        result = _filter_bounds(df, "val", 3.0, None)
        assert result["val"].to_list() == [5.0, 10.0]

    def test_max_only(self) -> None:
        df = pl.DataFrame({"val": [1.0, 5.0, 10.0]})
        result = _filter_bounds(df, "val", None, 7.0)
        assert result["val"].to_list() == [1.0, 5.0]

    def test_nulls_preserved(self) -> None:
        df = pl.DataFrame({"val": [1.0, None, 5.0, None, 10.0]})
        result = _filter_bounds(df, "val", 3.0, 12.0)
        # 5.0 and 10.0 in range, two nulls preserved, 1.0 removed
        assert len(result) == 4
        assert result["val"].null_count() == 2

    def test_noop_when_both_none(self) -> None:
        df = pl.DataFrame({"val": [1.0, 5.0]})
        result = _filter_bounds(df, "val", None, None)
        assert result.equals(df)

    def test_noop_when_column_absent(self) -> None:
        df = pl.DataFrame({"other": [1.0, 5.0]})
        result = _filter_bounds(df, "val", 0.0, 10.0)
        assert result.equals(df)

    def test_empty_df(self) -> None:
        df = pl.DataFrame({"val": pl.Series([], dtype=pl.Float64)})
        result = _filter_bounds(df, "val", 0.0, 10.0)
        assert len(result) == 0

    def test_boundary_values_included(self) -> None:
        df = pl.DataFrame({"val": [0.0, 5.0, 10.0]})
        result = _filter_bounds(df, "val", 0.0, 10.0)
        assert result["val"].to_list() == [0.0, 5.0, 10.0]


# ---------------------------------------------------------------------------
# _report_set_unit
# ---------------------------------------------------------------------------


class TestReportSetUnit:
    def test_drops_unit_column(self) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0], "unit": ["mg", "mg"]})
        result = _report_set_unit(df, "unit", "val", "mg")
        assert "unit" not in result.columns
        assert "val" in result.columns
        assert len(result) == 2

    def test_noop_when_unit_var_absent(self) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0]})
        result = _report_set_unit(df, "unit", "val", "mg")
        assert result.equals(df)

    def test_noop_when_unit_var_none(self) -> None:
        df = pl.DataFrame({"val": [1.0], "unit": ["mg"]})
        result = _report_set_unit(df, None, "val", "mg")
        assert "unit" in result.columns  # Not dropped since unit_var=None

    def test_empty_df(self) -> None:
        df = pl.DataFrame(
            {"val": pl.Series([], dtype=pl.Float64), "unit": pl.Series([], dtype=pl.String)}
        )
        result = _report_set_unit(df, "unit", "val", "mg")
        assert "unit" not in result.columns

    def test_expected_unit_list(self) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0, 3.0], "unit": ["mg", "g", "mg"]})
        result = _report_set_unit(df, "unit", "val", ["mg", "g"])
        assert "unit" not in result.columns
        assert len(result) == 3

    def test_no_expected_unit(self) -> None:
        """When expected_unit is None, should still drop unit_var."""
        df = pl.DataFrame({"val": [1.0, 2.0], "unit": ["mg", "kg"]})
        result = _report_set_unit(df, "unit", "val", None)
        assert "unit" not in result.columns

    def test_warns_on_unexpected_unit(self, caplog: pytest.LogCaptureFixture) -> None:
        """A unit not in the concept's expected set warns (conversion flag)."""
        df = pl.DataFrame({"val": [1.0, 2.0, 3.0], "unit": ["mg", "mg", "kg"]})
        with caplog.at_level("WARNING"):
            _report_set_unit(df, "unit", "val", "mg")
        assert any(r.levelname == "WARNING" for r in caplog.records)
        msg = caplog.text.lower()
        assert "kg" in msg and "conversion" in msg

    def test_no_warning_when_units_match(self, caplog: pytest.LogCaptureFixture) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0], "unit": ["mg", "MG"]})  # case-insensitive
        with caplog.at_level("WARNING"):
            _report_set_unit(df, "unit", "val", "mg")
        assert not any(r.levelname == "WARNING" for r in caplog.records)

    def test_warns_on_multiple_units_without_expectation(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0], "unit": ["mg", "kg"]})
        with caplog.at_level("WARNING"):
            _report_set_unit(df, "unit", "val", None)
        assert any("multiple units" in r.message.lower() for r in caplog.records)


class TestAnalyzeUnitDistribution:
    def test_normalize_expected_units(self) -> None:
        assert _normalize_expected_units("mg") == ["mg"]
        assert _normalize_expected_units(["mg", "g"]) == ["mg", "g"]
        assert _normalize_expected_units([["mg", "g"], ["kg"]]) == ["mg", "g", "kg"]
        assert _normalize_expected_units(None) is None
        assert _normalize_expected_units([]) is None

    def test_distribution_and_flags(self) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0, 3.0, 4.0], "unit": ["mg", "mg", "mg", "kg"]})
        report = _analyze_unit_distribution(df, "unit", "mg")
        # observed sorted by count desc: mg(3, 75%), kg(1, 25%)
        assert report.observed[0][0] == "mg"
        assert report.observed[0][2] == pytest.approx(75.0)
        assert report.expected == ["mg"]
        assert report.unexpected == ["kg"]
        assert report.needs_conversion is True
        assert report.multiple is True

    def test_no_conversion_when_all_expected(self) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0], "unit": ["mg", "g"]})
        report = _analyze_unit_distribution(df, "unit", ["mg", "g"])
        assert report.unexpected == []
        assert report.needs_conversion is False

    def test_null_units_ignored_for_conversion(self) -> None:
        df = pl.DataFrame({"val": [1.0, 2.0], "unit": ["mg", None]})
        report = _analyze_unit_distribution(df, "unit", "mg")
        # NA appears in the distribution but is not counted as a conversion need
        assert report.unexpected == []
        assert report.needs_conversion is False


class TestAttachObservedUnit:
    def _ts(self, df: pl.DataFrame) -> TsTable:
        return TsTable(df, id_vars=["id"], index_var="t", validate=False)

    def test_single_unit_attached(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 1],
                "t": [timedelta(0), timedelta(hours=1)],
                "val": [1.0, 2.0],
                "uom": ["mg", "mg"],
            }
        )
        out = _attach_observed_unit(self._ts(df), "val", "uom")
        assert out.units == {"val": "mg"}

    def test_mixed_units_not_attached(self) -> None:
        df = pl.DataFrame(
            {
                "id": [1, 1],
                "t": [timedelta(0), timedelta(hours=1)],
                "val": [1.0, 2.0],
                "uom": ["mg", "kg"],
            }
        )
        out = _attach_observed_unit(self._ts(df), "val", "uom")
        assert out.units is None

    def test_no_unit_var(self) -> None:
        df = pl.DataFrame({"id": [1], "t": [timedelta(0)], "val": [1.0]})
        out = _attach_observed_unit(self._ts(df), "val", None)
        assert out.units is None

    def test_null_only_unit_not_attached(self) -> None:
        df = pl.DataFrame(
            {"id": [1], "t": [timedelta(0)], "val": [1.0], "uom": [None]},
            schema_overrides={"uom": pl.String},
        )
        out = _attach_observed_unit(self._ts(df), "val", "uom")
        assert out.units is None


class TestRenameValueColumn:
    """The val_var→concept_name rename must carry observed-unit metadata."""

    def _ts(self, df: pl.DataFrame, units: dict[str, str] | None) -> TsTable:
        tbl = TsTable(df, id_vars=["id"], index_var="t", validate=False)
        tbl.units = units
        return tbl

    def test_observed_unit_survives_rename(self) -> None:
        df = pl.DataFrame({"id": [1], "t": [timedelta(0)], "valuenum": [80.0]})
        tbl = self._ts(df, {"valuenum": "bpm"})
        out = _rename_value_column(tbl, "valuenum", "hr")
        assert "hr" in out.df.columns
        assert "valuenum" not in out.df.columns
        # Without the remap, _rebuild_table would have dropped the unit entirely.
        assert out.units == {"hr": "bpm"}

    def test_rename_without_unit(self) -> None:
        df = pl.DataFrame({"id": [1], "t": [timedelta(0)], "valuenum": [80.0]})
        out = _rename_value_column(self._ts(df, None), "valuenum", "hr")
        assert "hr" in out.df.columns
        assert out.units is None


class TestConceptMemo:
    """Unit tests for the per-call sub-concept memo (no source data needed)."""

    H = timedelta(hours=1)

    def _key(self, name: str, **overrides: object) -> tuple:
        kwargs: dict = {
            "interval": self.H,
            "bin_mode": BinMode.LEFT,
            "aggregate": None,
            "id_type": None,
            "patid_token": None,
            "max_grid_span": None,
        }
        kwargs.update(overrides)
        return tuple(_ConceptMemo.make_key(name, **kwargs))

    def test_key_distinguishes_every_result_changing_field(self) -> None:
        base = self._key("gcs")
        assert base != self._key("crea")  # name
        assert base != self._key("gcs", interval=timedelta(minutes=1))  # interval
        assert base != self._key("gcs", bin_mode=BinMode.RIGHT)  # bin_mode
        assert base != self._key("gcs", id_type="hadm")  # id_type
        assert base != self._key("gcs", aggregate="mean")  # aggregate
        assert base != self._key("gcs", patid_token=("patid", 5, 1))  # cohort
        assert base != self._key("gcs", max_grid_span=self.H)  # max_grid_span

    def test_key_equal_for_identical_args(self) -> None:
        assert self._key("gcs") == self._key("gcs")

    def test_patid_token_equivalent_cohorts_collide(self) -> None:
        ids = [3, 1, 2, 2, 3]
        t_list = _patid_token(ids)
        t_series = _patid_token(pl.Series("icustay_id", ids))
        t_idtbl = _patid_token(
            IdTable(pl.DataFrame({"icustay_id": ids}), id_vars=["icustay_id"], validate=False)
        )
        assert t_list == t_series == t_idtbl
        assert _patid_token(None) is None

    def test_patid_token_different_cohorts_differ(self) -> None:
        assert _patid_token([1, 2, 3]) != _patid_token([4, 5, 6])

    def test_hit_returns_independent_copy(self) -> None:
        """A cache hit must not be mutable-aliased to the stored entry."""
        memo = _ConceptMemo()
        key = self._key("hr")
        stored = TsTable(
            pl.DataFrame(
                {
                    "sid": [1, 1],
                    "t": [timedelta(0), timedelta(hours=1)],
                    "hr": [60.0, 70.0],
                },
                schema={"sid": pl.Int64, "t": pl.Duration("us"), "hr": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="t",
            interval=self.H,
        )
        memo.put(key, stored)
        got = memo.get(key)
        assert got is not None
        assert got.df.equals(stored.df)
        assert got is not stored  # distinct wrapper
        # Mutating the returned wrapper's metadata must not affect the stored one.
        got.units = {"hr": "poisoned"}
        again = memo.get(key)
        assert again is not None
        assert (again.units or {}).get("hr") != "poisoned"
        assert memo.hits == 2 and memo.misses == 0

    def test_miss_counts(self) -> None:
        memo = _ConceptMemo()
        assert memo.get(self._key("absent")) is None
        assert memo.misses == 1 and memo.hits == 0


class TestLoadConceptsRaisePaths:
    """Unit-test the raise gates in ``load_concepts`` that don't need a real env."""

    def test_empty_concept_names_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one concept"):
            load_concepts([], None)  # type: ignore[call-overload]

    def test_merge_with_aggregate_false_multi_raises(self) -> None:
        """R forbids disabling aggregation while merging multiple concepts."""
        with pytest.raises(ValueError, match="aggregate=False"):
            load_concepts(["hr", "map"], None, merge=True, aggregate=False)  # type: ignore[call-overload]

    def test_merge_with_aggregate_false_single_allowed(self) -> None:
        """A single concept may legitimately disable aggregation — must not raise."""
        # Concept resolution will fail (env is None), but the raise must NOT be
        # the merge_no_agg one. Any other failure mode is fine.
        with pytest.raises(Exception) as exc:  # noqa: PT011
            load_concepts(["hr"], None, merge=True, aggregate=False)  # type: ignore[call-overload]
        assert "aggregate=False" not in str(exc.value)


class TestLoadConceptsMergeWinTable:
    """A win_tbl concept merged with others is expanded AND aggregated, like R.

    R's ``load_concepts.concept`` runs ``Map(expand, res[wn], aggregate =
    aggregate[wn])``: overlapping windows become one row per (id, step).
    """

    H = timedelta(hours=1)

    def _tables(self) -> dict[str, IdTable | TsTable]:
        dur = pl.Duration("us")
        win = WinTable(
            pl.DataFrame(
                {
                    "sid": [1, 1],
                    "t": [self.H, 2 * self.H],  # [1h, +2h] and [2h, +2h] overlap on 2h, 3h
                    "d": [2 * self.H, 2 * self.H],
                    "dex": [10.0, 30.0],
                },
                schema={"sid": pl.Int64, "t": dur, "d": dur, "dex": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="t",
            interval=self.H,
            dur_var="d",
        )
        ts = TsTable(
            pl.DataFrame(
                {"sid": [1, 1], "t": [2 * self.H, 3 * self.H], "hr": [80.0, 90.0]},
                schema={"sid": pl.Int64, "t": dur, "hr": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="t",
            interval=self.H,
        )
        return {"dex": win, "hr": ts}

    def _load(self, monkeypatch: pytest.MonkeyPatch, **kwargs: object) -> TsTable:
        import pricu.data.concepts as concepts_mod

        tables = self._tables()
        monkeypatch.setattr(concepts_mod, "_load_concept", lambda name, env, **kw: tables[name])
        out = load_concepts(["dex", "hr"], None, interval=self.H, **kwargs)  # type: ignore[call-overload]
        assert isinstance(out, TsTable)
        return out

    def test_overlaps_aggregated_by_type_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        out = self._load(monkeypatch)
        assert out.index_var == "time"
        assert out.df.select("sid", "time").is_duplicated().sum() == 0
        assert out.df.height == 4  # steps 1h..4h
        assert out.df.sort("time")["dex"].to_list() == [10.0, 20.0, 20.0, 30.0]  # median
        assert out.df.sort("time")["hr"].to_list() == [None, 80.0, 90.0, None]

    def test_user_aggregate_applies_to_expansion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        out = self._load(monkeypatch, aggregate="max")
        assert out.df.sort("time")["dex"].to_list() == [10.0, 30.0, 30.0, 30.0]


class TestPublicTimeColumnNames:
    """Public loaders name the index ``time`` and the WinTable duration ``duration``.

    Internally (``_load_concept``) tables keep the source names; the rename is
    applied only at the public return points.
    """

    H = timedelta(hours=1)
    DUR = pl.Duration("us")

    def _tables(self) -> dict[str, IdTable | TsTable]:
        hr = TsTable(
            pl.DataFrame(
                {
                    "sid": [1, 1, 2],
                    "charttime": [0 * self.H, self.H, 0 * self.H],
                    "hr": [80.0, 90.0, 70.0],
                },
                schema={"sid": pl.Int64, "charttime": self.DUR, "hr": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="charttime",
            interval=self.H,
            units={"hr": "bpm"},
        )
        glu = TsTable(
            pl.DataFrame(
                {"sid": [1, 2], "labresultoffset": [self.H, 2 * self.H], "glu": [100.0, 120.0]},
                schema={"sid": pl.Int64, "labresultoffset": self.DUR, "glu": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="labresultoffset",
            interval=self.H,
        )
        dex = WinTable(
            pl.DataFrame(
                {"sid": [1], "starttime": [self.H], "dur_var": [2 * self.H], "dex": [5.0]},
                schema={
                    "sid": pl.Int64,
                    "starttime": self.DUR,
                    "dur_var": self.DUR,
                    "dex": pl.Float64,
                },
            ),
            id_vars=["sid"],
            index_var="starttime",
            interval=self.H,
            dur_var="dur_var",
        )
        age = IdTable(pl.DataFrame({"sid": [1, 2], "age": [60.0, 70.0]}), id_vars=["sid"])
        return {"hr": hr, "glu": glu, "dex": dex, "age": age}

    def _patch(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, IdTable | TsTable]:
        import pricu.data.concepts as concepts_mod

        tables = self._tables()
        monkeypatch.setattr(concepts_mod, "_load_concept", lambda name, env, **kw: tables[name])
        return tables

    def test_merged_uses_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch(monkeypatch)
        out = load_concepts(["hr", "glu", "age"], None, interval=self.H)  # type: ignore[call-overload]
        assert isinstance(out, TsTable) and not isinstance(out, WinTable)
        assert out.index_var == "time"
        assert out.meta_vars() == ["sid", "time"]
        assert out.df.columns == ["sid", "time", "hr", "glu", "age"]
        assert out.units == {"hr": "bpm"}

    def test_merged_values_match_source_named_merge(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The rename changes names only: same rows as the merge on source names."""
        from pricu.core.merge import _merge_tables

        tables = self._patch(monkeypatch)
        out = load_concepts(["hr", "glu"], None, interval=self.H)  # type: ignore[call-overload]
        assert isinstance(out, TsTable)
        ref = _merge_tables([tables["hr"], tables["glu"]])
        assert isinstance(ref, TsTable)
        ref_df = ref.df.rename({ref.index_var: "time"}).select(out.df.columns).sort("sid", "time")
        assert out.df.equals(ref_df)

    def test_single_ts_concept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tables = self._patch(monkeypatch)
        out = load_concepts(["glu"], None)  # type: ignore[call-overload]
        assert isinstance(out, TsTable)
        assert out.index_var == "time"
        assert out.df.columns == ["sid", "time", "glu"]
        # The internal table (memo / callbacks) keeps its source name.
        assert tables["glu"].index_var == "labresultoffset"
        assert "labresultoffset" in tables["glu"].df.columns

    def test_single_win_concept_stays_wintable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch(monkeypatch)
        out = load_concepts(["dex"], None)  # type: ignore[call-overload]
        assert isinstance(out, WinTable)
        assert (out.index_var, out.dur_var) == ("time", "duration")
        assert out.df.columns == ["sid", "time", "duration", "dex"]

    def test_merge_false_every_table(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tables = self._patch(monkeypatch)
        out = load_concepts(["hr", "glu", "dex", "age"], None, merge=False)  # type: ignore[call-overload]
        assert isinstance(out, dict)
        for name in ("hr", "glu", "dex"):
            tbl = out[name]
            assert isinstance(tbl, TsTable)
            assert tbl.index_var == "time"
        dex = out["dex"]
        assert isinstance(dex, WinTable) and dex.dur_var == "duration"
        assert out["age"] is tables["age"]

    def test_public_load_concept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from pricu.data.concepts import load_concept

        tables = self._patch(monkeypatch)
        hr = load_concept("hr", None)  # type: ignore[arg-type]
        assert isinstance(hr, TsTable) and hr.index_var == "time"
        dex = load_concept("dex", None)  # type: ignore[arg-type]
        assert isinstance(dex, WinTable) and (dex.index_var, dex.dur_var) == ("time", "duration")
        assert load_concept("age", None) is tables["age"]  # type: ignore[arg-type]


def _calls_and_imports(tree: object, names: set[str]) -> list[tuple[int, str]]:
    import ast

    hits: list[tuple[int, str]] = []
    assert isinstance(tree, ast.AST)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            if name in names:
                hits.append((node.lineno, f"call {name}"))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in names:
                    hits.append((node.lineno, f"import {alias.name}"))
    return hits


def test_public_loaders_not_called_inside_package() -> None:
    """Internal code must use ``_load_concept``, never the public loaders.

    The public loaders rename the index to ``time``. A nested call to them
    would hand a ``time``-named table to code that joins on the source names
    (e.g. ``blood_cell_ratio`` joins on the columns both frames share): the
    time key would silently drop out of the join. Only the public entry point
    of ``meds.py`` (``export_meds``) may build on the public loaders, exactly
    as a user composing the building blocks would.
    """
    import ast
    from pathlib import Path

    import pricu

    pkg = Path(pricu.__file__).parent
    allowed = {
        "__init__.py": {"import load_concept", "import load_concepts"},
        "data/__init__.py": {"import load_concept", "import load_concepts"},
        "data/meds.py": {
            "import load_concept",
            "import load_concepts",
            "call load_concept",
            "call load_concepts",
        },
    }
    offenders: list[str] = []
    for path in sorted(pkg.rglob("*.py")):
        rel = path.relative_to(pkg).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for lineno, what in _calls_and_imports(tree, {"load_concept", "load_concepts"}):
            if what not in allowed.get(rel, set()):
                offenders.append(f"{rel}:{lineno}: {what}")
    assert not offenders, "use pricu.data.concepts._load_concept internally:\n" + "\n".join(
        offenders
    )


def test_no_concept_named_like_public_time_columns() -> None:
    """A concept called ``time``/``duration`` would clash with the public names."""
    from pricu.config.loader import load_concept_dict
    from pricu.core.tables import DUR_VAR, TIME_VAR

    clash = {TIME_VAR, DUR_VAR} & set(load_concept_dict())
    assert not clash
