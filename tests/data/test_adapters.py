"""Unit tests for source adapters (time normalization)."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from pricu.config.loader import list_available_sources, load_src_cfg
from pricu.data.adapters import (
    AumcAdapter,
    EicuAdapter,
    EicuDemoAdapter,
    MiivAdapter,
    MiivDemoAdapter,
    MimicAdapter,
    MimicDemoAdapter,
    _datetime_diff_minutes,
    _floor_minutes_to_duration,
    _hours_to_duration,
    _ms_diff_minutes,
    _seconds_to_duration,
    get_adapter,
)

# ---------------------------------------------------------------------------
# Helper conversion function tests
# ---------------------------------------------------------------------------


class TestConversionFunctions:
    def test_floor_minutes_to_duration(self) -> None:
        df = pl.DataFrame({"t": [0.0, 1.5, 2.9, -0.5, 60.0]})
        result = df.select(_floor_minutes_to_duration(pl.col("t")).alias("t"))
        # Match R's as.integer() by truncating negative offsets toward zero.
        expected_mins = [0, 1, 2, 0, 60]
        actual = result["t"].to_list()
        assert all(a == timedelta(minutes=m) for a, m in zip(actual, expected_mins, strict=True))

    def test_seconds_to_duration(self) -> None:
        df = pl.DataFrame({"t": [0.0, 60.0, 90.0, 3600.0]})
        result = df.select(_seconds_to_duration(pl.col("t")).alias("t"))
        expected_mins = [0, 1, 1, 60]
        actual = result["t"].to_list()
        assert all(a == timedelta(minutes=m) for a, m in zip(actual, expected_mins, strict=True))

    def test_hours_to_duration(self) -> None:
        df = pl.DataFrame({"t": [0.0, 0.5, 1.0, 2.5]})
        result = df.select(_hours_to_duration(pl.col("t")).alias("t"))
        expected_mins = [0, 30, 60, 150]
        actual = result["t"].to_list()
        assert all(a == timedelta(minutes=m) for a, m in zip(actual, expected_mins, strict=True))

    def test_datetime_diff_minutes(self) -> None:
        df = pl.DataFrame(
            {
                "time": [
                    datetime(2023, 1, 1, 1, 30, 0),
                    datetime(2023, 1, 1, 2, 45, 30),
                ],
                "origin": [
                    datetime(2023, 1, 1, 0, 0, 0),
                    datetime(2023, 1, 1, 0, 0, 0),
                ],
            }
        )
        result = df.select(_datetime_diff_minutes(pl.col("time"), pl.col("origin")).alias("t"))
        # The conversion discards sub-minute remainders.
        actual = result["t"].to_list()
        assert actual[0] == timedelta(minutes=90)
        assert actual[1] == timedelta(minutes=165)

    def test_ms_diff_minutes(self) -> None:
        df = pl.DataFrame(
            {
                "time": [0, 90_000, 3_660_000],  # Millisecond offsets include a fractional minute.
                "origin": [0, 0, 0],
            }
        )
        result = df.select(_ms_diff_minutes(pl.col("time"), pl.col("origin")).alias("t"))
        actual = result["t"].to_list()
        assert actual[0] == timedelta(minutes=0)
        assert actual[1] == timedelta(minutes=1)  # Sub-minute remainder discarded
        assert actual[2] == timedelta(minutes=61)


# ---------------------------------------------------------------------------
# Adapter registry tests
# ---------------------------------------------------------------------------


class TestAdapterRegistry:
    def test_get_adapter_mimic_demo(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        adapter = get_adapter("mimic_demo", cfg)
        assert isinstance(adapter, MimicDemoAdapter)

    def test_get_adapter_eicu_demo(self) -> None:
        cfg = load_src_cfg("eicu_demo")
        adapter = get_adapter("eicu_demo", cfg)
        assert isinstance(adapter, EicuDemoAdapter)

    def test_get_adapter_miiv_demo(self) -> None:
        cfg = load_src_cfg("miiv_demo")
        adapter = get_adapter("miiv_demo", cfg)
        assert isinstance(adapter, MiivDemoAdapter)

    @pytest.mark.parametrize("name", [n for n in list_available_sources() if n.endswith("_demo")])
    def test_demo_class_prefix_lists_the_demo_first(self, name: str) -> None:
        # Lookups take the first prefix with code of its own, so the demo comes before its full dataset.
        assert load_src_cfg(name).class_prefix == [name, name.removesuffix("_demo")]

    def test_get_adapter_via_class_prefix(self) -> None:
        """class_prefix lookup should resolve correctly."""
        cfg = load_src_cfg("mimic_demo")
        # mimic_demo's class_prefix is ["mimic_demo", "mimic"]
        adapter = get_adapter("mimic_demo", cfg)
        assert isinstance(adapter, MimicDemoAdapter)

    def test_get_adapter_unknown_raises(self) -> None:
        from pydantic import BaseModel

        class FakeCfg(BaseModel):
            class_prefix: list[str] = ["nonexistent"]

        with pytest.raises(ValueError, match="No adapter"):
            get_adapter("nonexistent", FakeCfg())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Absolute time normalization tests
# ---------------------------------------------------------------------------


class TestAbsoluteTimeNormalization:
    """Test MimicAdapter.normalize_time with synthetic data."""

    def _make_env_mock(self, origin_df: pl.DataFrame, id_var: str) -> object:
        """Create a minimal mock SourceEnv for compute_origin."""

        class MockSourceTable:
            def __init__(self, df: pl.DataFrame) -> None:
                self._df = df

            @property
            def df(self) -> pl.DataFrame:
                return self._df

        class MockEnv:
            def __init__(self) -> None:
                self.config = load_src_cfg("mimic_demo")
                self._tables: dict[str, MockSourceTable] = {}

            def __getitem__(self, key: str) -> MockSourceTable:
                if key not in self._tables:
                    self._tables[key] = MockSourceTable(origin_df)
                return self._tables[key]

        return MockEnv()

    def test_normalize_subtracts_origin_and_floors(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        adapter = MimicAdapter(cfg)

        # Use a synthetic ICU admission as the time origin.
        origin_df = pl.DataFrame(
            {
                "icustay_id": [1, 2],
                "intime": [
                    datetime(2023, 1, 1, 0, 0, 0),
                    datetime(2023, 1, 2, 0, 0, 0),
                ],
            }
        )
        env = self._make_env_mock(origin_df, "icustay_id")

        df = pl.DataFrame(
            {
                "icustay_id": [1, 1, 2],
                "charttime": [
                    datetime(2023, 1, 1, 1, 30, 0),
                    datetime(2023, 1, 1, 2, 45, 30),
                    datetime(2023, 1, 2, 0, 30, 45),
                ],
                "value": [80.0, 85.0, 90.0],
            }
        )

        result = adapter.normalize_time(df, ["charttime"], "icustay_id", env)  # type: ignore[arg-type]

        # The normalized charttime column uses Duration.
        assert result.schema["charttime"] == pl.Duration("us")

        times = result["charttime"].to_list()
        assert times[0] == timedelta(minutes=90)
        assert times[1] == timedelta(minutes=165)  # Drop the sub-minute remainder.
        assert times[2] == timedelta(minutes=30)

    def test_normalize_keeps_the_row_order(self) -> None:
        adapter = MimicAdapter(load_src_cfg("mimic_demo"))
        n = 10_000
        admissions = pl.DataFrame(
            {"icustay_id": range(100), "intime": [datetime(2023, 1, 1)] * 100}
        )
        env = self._make_env_mock(admissions.reverse(), "icustay_id")
        df = pl.DataFrame(
            {
                "icustay_id": [i * 7919 % 101 for i in range(n)],  # one id without an admission
                "charttime": [datetime(2023, 1, 2)] * n,
                "row": range(n),
            }
        )
        result = adapter.normalize_time(df, ["charttime"], "icustay_id", env)  # type: ignore[arg-type]
        assert result["row"].to_list() == list(range(n))


# ---------------------------------------------------------------------------
# Relative time normalization tests
# ---------------------------------------------------------------------------


class TestRelativeTimeNormalization:
    def test_eicu_minutes_passthrough(self) -> None:
        """eICU: values are already minutes, floor and convert to Duration."""
        cfg = load_src_cfg("eicu_demo")
        adapter = EicuAdapter(cfg)

        df = pl.DataFrame(
            {
                "patientunitstayid": [1, 1, 2],
                "observationoffset": [0, 60, -30],
                "value": [80.0, 85.0, 90.0],
            }
        )

        result = adapter.normalize_time(df, ["observationoffset"], "patientunitstayid", None)  # type: ignore[arg-type]

        assert result.schema["observationoffset"] == pl.Duration("us")
        times = result["observationoffset"].to_list()
        assert times[0] == timedelta(minutes=0)
        assert times[1] == timedelta(minutes=60)
        assert times[2] == timedelta(minutes=-30)

    # SICdb rebases offsets to the ICU admission (see tests/data/test_sic_time_frame.py).


# ---------------------------------------------------------------------------
# AUMC adapter tests
# ---------------------------------------------------------------------------


class TestAumcNormalization:
    def test_ms_diff_normalization(self) -> None:
        cfg = load_src_cfg("aumc")
        adapter = AumcAdapter(cfg)

        origin_df = pl.DataFrame(
            {
                "admissionid": [1],
                "admittedat": [0],
            }
        )

        class MockSourceTable:
            def __init__(self, df: pl.DataFrame) -> None:
                self._df = df

            @property
            def df(self) -> pl.DataFrame:
                return self._df

        class MockEnv:
            def __init__(self) -> None:
                self.config = cfg
                self._tables: dict[str, MockSourceTable] = {}

            def __getitem__(self, key: str) -> MockSourceTable:
                if key not in self._tables:
                    self._tables[key] = MockSourceTable(origin_df)
                return self._tables[key]

        env = MockEnv()

        df = pl.DataFrame(
            {
                "admissionid": [1, 1],
                "measuredat": [0, 3_660_000],  # Offsets in milliseconds
                "value": [80.0, 85.0],
            }
        )

        result = adapter.normalize_time(df, ["measuredat"], "admissionid", env)  # type: ignore[arg-type]

        assert result.schema["measuredat"] == pl.Duration("us")
        times = result["measuredat"].to_list()
        assert times[0] == timedelta(minutes=0)
        assert times[1] == timedelta(minutes=61)


# ---------------------------------------------------------------------------
# compute_origin tests
# ---------------------------------------------------------------------------


class TestComputeOrigin:
    def test_default_origin_extracts_start(self) -> None:
        """Default compute_origin loads [id, start] from the id table."""
        cfg = load_src_cfg("mimic_demo")
        adapter = MimicAdapter(cfg)

        origin_df = pl.DataFrame(
            {
                "icustay_id": [100, 200],
                "intime": [
                    datetime(2023, 1, 1, 8, 0, 0),
                    datetime(2023, 1, 2, 10, 0, 0),
                ],
                "outtime": [
                    datetime(2023, 1, 5, 8, 0, 0),
                    datetime(2023, 1, 6, 10, 0, 0),
                ],
            }
        )

        class MockSourceTable:
            @property
            def df(self) -> pl.DataFrame:
                return origin_df

        class MockEnv:
            def __init__(self) -> None:
                self.config = cfg

            def __getitem__(self, key: str) -> MockSourceTable:
                return MockSourceTable()

        env = MockEnv()
        result = adapter.compute_origin(env, "icustay_id")  # type: ignore[arg-type]

        assert "icustay_id" in result.columns
        assert "__origin__" in result.columns
        assert len(result) == 2
        # Compare origins by ID because row order can vary.
        row_100 = result.filter(pl.col("icustay_id") == 100)
        assert row_100["__origin__"][0] == datetime(2023, 1, 1, 8, 0, 0)

    def test_miiv_subject_id_uses_anchor_year(self) -> None:
        """MIIV adapter uses anchor_year - anchor_age for subject_id origin."""
        cfg = load_src_cfg("miiv_demo")
        adapter = MiivAdapter(cfg)

        patients_df = pl.DataFrame(
            {
                "subject_id": [10, 20],
                "anchor_year": [2020, 2018],
                "anchor_age": [50, 30],
                "gender": ["M", "F"],
            }
        )

        class MockSourceTable:
            @property
            def df(self) -> pl.DataFrame:
                return patients_df

        class MockEnv:
            def __init__(self) -> None:
                self.config = cfg

            def __getitem__(self, key: str) -> MockSourceTable:
                return MockSourceTable()

        env = MockEnv()
        result = adapter.compute_origin(env, "subject_id")  # type: ignore[arg-type]

        assert "subject_id" in result.columns
        assert "__origin__" in result.columns
        # The origin is January 1 of the year given by anchor_year minus anchor_age.
        origins = result.sort("subject_id")["__origin__"].to_list()
        assert origins[0] == datetime(1970, 1, 1, 0, 0, 0)
        assert origins[1] == datetime(1988, 1, 1, 0, 0, 0)
