"""Tests for core table classes."""

import html
from collections.abc import Callable
from datetime import timedelta

import polars as pl
import pytest

from pricu.core import BinMode, IdTable, TsTable, WinTable
from pricu.core.tables import standardize_time_names


class TestIdTable:
    """Tests for IdTable class."""

    def test_create_from_dict(self) -> None:
        """Test creating IdTable from dict."""
        tbl = IdTable(
            {"patient_id": [1, 1, 2, 2], "age": [45, 45, 67, 67], "value": [10, 20, 30, 40]},
            id_vars=["patient_id"],
        )

        assert len(tbl) == 4
        assert tbl.id_vars == ["patient_id"]
        assert tbl.shape == (4, 3)

    def test_create_from_dataframe(self) -> None:
        """Test creating IdTable from DataFrame."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 2, 3],
                "value": [10, 20, 30],
            }
        )
        tbl = IdTable(df, id_vars=["patient_id"])

        assert len(tbl) == 3
        assert tbl.id_vars == ["patient_id"]

    def test_metadata_preserved_after_filter(self) -> None:
        """Test metadata preserved after filter operation."""
        tbl = IdTable(
            {"patient_id": [1, 2, 3], "age": [45, 67, 32], "value": [10, 20, 30]},
            id_vars=["patient_id"],
        )

        filtered = tbl.filter(pl.col("age") > 40)

        assert isinstance(filtered, IdTable)
        assert filtered.id_vars == ["patient_id"]
        assert len(filtered) == 2

    def test_metadata_preserved_after_subset(self) -> None:
        """Test metadata preserved after column selection."""
        tbl = IdTable(
            {"patient_id": [1, 2, 3], "age": [45, 67, 32]},
            id_vars=["patient_id"],
        )

        subset = tbl[["patient_id", "age"]]

        assert isinstance(subset, IdTable)
        assert subset.id_vars == ["patient_id"]

    def test_graceful_degradation_when_id_removed(self) -> None:
        """Test degradation to DataFrame when ID column removed."""
        tbl = IdTable(
            {"patient_id": [1, 2, 3], "value": [10, 20, 30]},
            id_vars=["patient_id"],
        )

        result = tbl[["value"]]

        assert isinstance(result, pl.DataFrame)
        assert not isinstance(result, IdTable)

    def test_meta_vars_returns_id_vars(self) -> None:
        """Test meta_vars returns id_vars."""
        tbl = IdTable(
            {"patient_id": [1, 2], "hadm_id": [10, 20], "value": [100, 200]},
            id_vars=["patient_id", "hadm_id"],
        )

        assert tbl.meta_vars() == ["patient_id", "hadm_id"]

    def test_data_vars_returns_non_meta_columns(self) -> None:
        """Test data_vars returns non-metadata columns."""
        tbl = IdTable(
            {"patient_id": [1, 2], "age": [45, 67], "value": [10, 20]},
            id_vars=["patient_id"],
        )

        assert set(tbl.data_vars()) == {"age", "value"}

    def test_join_preserves_metadata(self) -> None:
        """Test join preserves metadata."""
        tbl1 = IdTable(
            {"patient_id": [1, 2], "value1": [10, 20]},
            id_vars=["patient_id"],
        )
        tbl2 = IdTable(
            {"patient_id": [1, 2], "value2": [100, 200]},
            id_vars=["patient_id"],
        )

        joined = tbl1.join(tbl2)

        assert isinstance(joined, IdTable)
        assert joined.id_vars == ["patient_id"]
        assert "value1" in joined.df.columns
        assert "value2" in joined.df.columns

    def test_groupby_preserves_metadata(self) -> None:
        """Test groupby operations preserve metadata."""
        tbl = IdTable(
            {"patient_id": [1, 1, 2, 2], "value": [10, 20, 30, 40]},
            id_vars=["patient_id"],
        )

        result = tbl.group_by().agg(pl.col("value").mean())

        assert isinstance(result, IdTable)
        assert result.id_vars == ["patient_id"]


class TestTypedWrappers:
    """Tests for the typed metadata-preserving op wrappers.

    ``with_columns``, ``drop``, ``rename``, ``head``, ``unique`` and ``sort`` share
    ``_reconstruct`` with ``__getattr__`` but return a concrete table type, so chains
    need no ``.df`` unwrapping.
    """

    def _id_tbl(self) -> IdTable:
        return IdTable(
            {"patient_id": [1, 1, 2, 2], "age": [45, 45, 67, 67], "value": [10, 20, 30, 40]},
            id_vars=["patient_id"],
            units={"value": "mg"},
        )

    def _ts_tbl(self) -> TsTable:
        return TsTable(
            {
                "patient_id": [1, 1, 2],
                "time": [timedelta(hours=0), timedelta(hours=1), timedelta(hours=0)],
                "value": [10, 20, 30],
            },
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
            units={"value": "mg"},
        )

    def test_with_columns_preserves_metadata(self) -> None:
        result = self._id_tbl().with_columns((pl.col("value") * 2).alias("dbl"))

        assert isinstance(result, IdTable)
        assert result.id_vars == ["patient_id"]
        assert result.units == {"value": "mg"}
        assert "dbl" in result.columns

    def test_drop_data_column_preserves_metadata(self) -> None:
        result = self._id_tbl().drop("age")

        assert isinstance(result, IdTable)
        assert result.id_vars == ["patient_id"]
        assert "age" not in result.columns

    def test_rename_preserves_table_type(self) -> None:
        result = self._id_tbl().rename({"value": "val"})

        assert isinstance(result, IdTable)
        assert result.id_vars == ["patient_id"]
        assert "val" in result.columns

    def test_head_and_unique_and_sort(self) -> None:
        tbl = self._id_tbl()

        assert isinstance(tbl.head(2), IdTable)
        assert len(tbl.head(2)) == 2

        deduped = tbl.unique(subset=["patient_id"], maintain_order=True)
        assert isinstance(deduped, IdTable)
        assert deduped.id_vars == ["patient_id"]

        ordered = tbl.sort("value", descending=True)
        assert isinstance(ordered, IdTable)
        assert ordered["value"].to_list() == [40, 30, 20, 10]

    def test_tstable_wrappers_keep_time_metadata(self) -> None:
        result = self._ts_tbl().with_columns((pl.col("value") + 1).alias("value"))

        assert isinstance(result, TsTable)
        assert result.index_var == "time"
        assert result.interval == timedelta(hours=1)
        assert result.id_vars == ["patient_id"]

    def test_drop_index_degrades_to_id_table(self) -> None:
        result = self._ts_tbl().drop("time")

        assert isinstance(result, IdTable)
        assert not isinstance(result, TsTable)
        assert result.id_vars == ["patient_id"]


class TestTsTable:
    """Tests for TsTable class."""

    def test_create_with_explicit_params(self) -> None:
        """Test creating TsTable with all parameters specified."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1, 1],
                "time": [timedelta(hours=0), timedelta(hours=1), timedelta(hours=2)],
                "hr": [80, 85, 82],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
        )

        assert tbl.index_var == "time"
        assert tbl.interval == timedelta(hours=1)
        assert tbl.meta_vars() == ["patient_id", "time"]

    def test_auto_detect_index_var(self) -> None:
        """Test automatic detection of index_var."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1, 1],
                "time": [timedelta(hours=0), timedelta(hours=1), timedelta(hours=2)],
                "hr": [80, 85, 82],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            interval=timedelta(hours=1),
        )

        assert tbl.index_var == "time"

    def test_auto_infer_interval(self) -> None:
        """Test automatic interval inference."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1, 1],
                "time": [timedelta(hours=0), timedelta(hours=2), timedelta(hours=4)],
                "hr": [80, 85, 82],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
        )

        assert tbl.interval == timedelta(hours=2)

    def test_fill_gaps_creates_missing_rows(self) -> None:
        """Test fill_gaps creates rows for missing time steps."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1, 1],
                "time": [timedelta(hours=0), timedelta(hours=2), timedelta(hours=4)],
                "value": [10, 20, 30],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
        )

        filled = tbl.fill_gaps()

        assert len(filled) == 5  # Full hourly grid
        assert filled.df["value"].is_null().sum() == 2  # Inserted time steps have null values.

    def test_change_interval_rounds_times(self) -> None:
        """Test change_interval rounds timestamps."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1, 1, 1],
                "time": [
                    timedelta(hours=0),
                    timedelta(hours=1),
                    timedelta(hours=2),
                    timedelta(hours=3),
                ],
                "value": [10, 20, 30, 40],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
        )

        resampled = tbl.change_interval(timedelta(hours=2))

        assert resampled.interval == timedelta(hours=2)
        unique_times = resampled.df["time"].unique()
        assert all(t.total_seconds() % 7200 == 0 for t in unique_times)

    def test_change_interval_right_mode(self) -> None:
        """Test change_interval with RIGHT (ceil) binning."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1, 1],
                "time": [
                    timedelta(minutes=0),
                    timedelta(minutes=90),
                    timedelta(minutes=120),
                ],
                "value": [10, 20, 30],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(minutes=1),
            bin_mode=BinMode.RIGHT,
        )

        resampled = tbl.change_interval(timedelta(hours=2))

        assert resampled.interval == timedelta(hours=2)
        assert resampled.bin_mode == BinMode.RIGHT
        times = sorted(resampled.df["time"].to_list())
        # Ceiling advances timestamps between boundaries and keeps exact boundaries.
        assert times == [timedelta(hours=0), timedelta(hours=2), timedelta(hours=2)]

    def test_change_interval_irregular_mode(self) -> None:
        """Test change_interval with IRREGULAR mode leaves timestamps unchanged."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1, 1],
                "time": [
                    timedelta(minutes=0),
                    timedelta(minutes=37),
                    timedelta(minutes=91),
                ],
                "value": [10, 20, 30],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(minutes=1),
            bin_mode=BinMode.IRREGULAR,
        )

        resampled = tbl.change_interval(timedelta(hours=1))

        assert resampled.interval == timedelta(hours=1)
        assert resampled.bin_mode == BinMode.IRREGULAR
        # Timestamps should be untouched
        assert resampled.df["time"].to_list() == [
            timedelta(minutes=0),
            timedelta(minutes=37),
            timedelta(minutes=91),
        ]

    def test_change_interval_preserves_stored_mode(self) -> None:
        """Test change_interval uses stored bin_mode by default."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1],
                "time": [timedelta(minutes=0), timedelta(minutes=90)],
                "value": [10, 20],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(minutes=1),
            bin_mode=BinMode.RIGHT,
        )

        # No explicit mode → should use stored RIGHT
        resampled = tbl.change_interval(timedelta(hours=1))
        times = sorted(resampled.df["time"].to_list())
        # The stored mode rounds the off-grid timestamp up.
        assert times == [timedelta(hours=0), timedelta(hours=2)]

    def test_change_interval_mode_override(self) -> None:
        """Test change_interval with explicit mode override."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1],
                "time": [timedelta(minutes=0), timedelta(minutes=90)],
                "value": [10, 20],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(minutes=1),
            bin_mode=BinMode.RIGHT,
        )

        # Override with LEFT → should use floor
        resampled = tbl.change_interval(timedelta(hours=1), mode=BinMode.LEFT)
        assert resampled.bin_mode == BinMode.LEFT
        times = sorted(resampled.df["time"].to_list())
        # The override rounds the off-grid timestamp down.
        assert times == [timedelta(hours=0), timedelta(hours=1)]

    def test_bin_mode_default_is_left(self) -> None:
        """Test that bin_mode defaults to LEFT."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1],
                "time": [timedelta(hours=0), timedelta(hours=1)],
                "value": [10, 20],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
        )

        assert tbl.bin_mode == BinMode.LEFT

    def test_graceful_degradation_to_id_table(self) -> None:
        """Test degradation to IdTable when time column removed."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1],
                "time": [timedelta(hours=0), timedelta(hours=1)],
                "hr": [80, 85],
            }
        )

        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
        )

        result = tbl[["patient_id", "hr"]]

        assert isinstance(result, IdTable)
        assert not isinstance(result, TsTable)


class TestFillGapsSpanCap:
    """The per-id grid-span cap of ``fill_gaps`` keeps the window around the stay start."""

    DAY = 24  # hours

    @staticmethod
    def _tbl(hours: list[int], ids: list[int] | None = None) -> TsTable:
        ids = ids if ids is not None else [1] * len(hours)
        df = pl.DataFrame(
            {
                "patient_id": ids,
                "time": [timedelta(hours=h) for h in hours],
                "value": list(range(len(hours))),
            }
        )
        return TsTable(df, id_vars=["patient_id"], index_var="time", interval=timedelta(hours=1))

    @staticmethod
    def _hours(tbl: TsTable, *, observed: bool = False) -> list[float]:
        df = tbl.df.filter(pl.col("value").is_not_null()) if observed else tbl.df
        return [t.total_seconds() / 3600 for t in df.sort("time")["time"]]

    def test_span_within_cap_unchanged(self) -> None:
        """A series spanning <= 365 days (with data before admission) is filled in full."""
        hours = [-10 * self.DAY, 0, 5, 300 * self.DAY]
        tbl = self._tbl(hours)
        capped = tbl.fill_gaps()
        assert capped.df.equals(tbl.fill_gaps(None).df)
        assert len(capped) == 310 * self.DAY + 1
        assert self._hours(capped, observed=True) == hours

    def test_late_outlier_keeps_stay_start(self) -> None:
        """Drop a late outlier beyond the span cap while retaining the stay."""
        stay = [0, 1, 2, 48]
        out = self._tbl([*stay, 400 * self.DAY]).fill_gaps()
        times = self._hours(out)
        assert times[0] == 0
        assert times[-1] == 365 * self.DAY
        assert len(out) == 365 * self.DAY + 1
        assert self._hours(out, observed=True) == stay

    def test_early_outlier_keeps_stay(self) -> None:
        """Drop an early outlier outside the capped window while retaining the stay."""
        stay = [-2, 0, 1, 48]
        out = self._tbl([-500 * self.DAY, *stay]).fill_gaps()
        times = self._hours(out)
        assert times[0] == 48 - 365 * self.DAY
        assert times[-1] == 48
        assert self._hours(out, observed=True) == stay

    def test_early_and_late_outliers(self) -> None:
        """With outliers on both sides, the capped window starts at the pre-admission look-back."""
        stay = [-48, -2, 0, 1, 48, 300 * self.DAY]
        out = self._tbl([-500 * self.DAY, -10 * self.DAY, *stay, 400 * self.DAY]).fill_gaps()
        times = self._hours(out)
        assert times[0] == -72
        assert times[-1] == 365 * self.DAY - 72
        assert len(out) == 365 * self.DAY + 1
        assert self._hours(out, observed=True) == stay

    def test_series_after_admission_keeps_earliest_year(self) -> None:
        """A series entirely after time 0 keeps the year from its first row."""
        first = [10 * self.DAY, 10 * self.DAY + 3]
        out = self._tbl([*first, 500 * self.DAY]).fill_gaps()
        times = self._hours(out)
        assert times[0] == 10 * self.DAY
        assert times[-1] == 375 * self.DAY
        assert self._hours(out, observed=True) == first

    def test_series_before_admission_keeps_latest_year(self) -> None:
        """A series entirely before time 0 keeps the year up to its last row."""
        last = [-5 * self.DAY, -3 * self.DAY]
        out = self._tbl([-600 * self.DAY, *last]).fill_gaps()
        times = self._hours(out)
        assert times[0] == -368 * self.DAY
        assert times[-1] == -3 * self.DAY
        assert self._hours(out, observed=True) == last

    def test_explicit_span(self) -> None:
        """An explicit cap bounds the window; the look-back is at most half of it."""
        stay = [-1, 0, 30]
        tbl = self._tbl([-20 * self.DAY, *stay, 20 * self.DAY])
        out = tbl.fill_gaps(timedelta(days=10))
        assert self._hours(out)[0] == -72
        assert self._hours(out)[-1] == 10 * self.DAY - 72
        assert self._hours(out, observed=True) == stay
        # a cap shorter than twice the look-back: window [-span/2, span/2]
        short = tbl.fill_gaps(timedelta(hours=4))
        assert self._hours(short) == [-2, -1, 0, 1, 2]
        assert self._hours(short, observed=True) == [-1, 0]

    def test_explicit_span_off_interval_stays_on_grid(self) -> None:
        """A cap that falls between grid points preserves input rows."""
        stay = [0, 1, 2]
        out = self._tbl([-5 * self.DAY, *stay]).fill_gaps(timedelta(hours=10, minutes=30))
        assert self._hours(out) == [float(h) for h in range(-8, 3)]
        assert self._hours(out, observed=True) == stay

    def test_none_disables_cap(self) -> None:
        """``max_grid_span=None`` builds the full [min, max] grid."""
        hours = [-500 * self.DAY, 0, 400 * self.DAY]
        out = self._tbl(hours).fill_gaps(None)
        assert len(out) == 900 * self.DAY + 1
        assert self._hours(out, observed=True) == hours

    def test_cap_is_per_id(self) -> None:
        """Only the over-long id is capped; the others are untouched."""
        out = self._tbl([0, 5, 0, 400 * self.DAY], ids=[1, 1, 2, 2]).fill_gaps()
        assert out.df.filter(pl.col("patient_id") == 1).height == 6
        two = out.df.filter(pl.col("patient_id") == 2)
        assert two.height == 365 * self.DAY + 1
        assert two["value"].drop_nulls().to_list() == [2]

    def test_lookback_matches_sep3_sofa_defaults(self) -> None:
        """The look-back is sep3's si_lwr plus sofa_score's win_length (defaults)."""
        import inspect

        from pricu.data.callbacks.concept_callbacks import sep3, sofa_score

        si_lwr = inspect.signature(sep3).parameters["si_lwr"].default
        win_length = inspect.signature(sofa_score).parameters["win_length"].default
        assert si_lwr + win_length == TsTable._GRID_SPAN_LOOKBACK


class TestWinTable:
    """Tests for WinTable class."""

    def test_create_with_duration(self) -> None:
        """Test creating WinTable with duration variable."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 2],
                "start_time": [timedelta(hours=0), timedelta(hours=2)],
                "duration": [timedelta(hours=4), timedelta(hours=3)],
                "drug": ["dopamine", "norepinephrine"],
            }
        )

        tbl = WinTable(
            df,
            id_vars=["patient_id"],
            index_var="start_time",
            interval=timedelta(hours=1),
            dur_var="duration",
        )

        assert tbl.dur_var == "duration"
        assert tbl.meta_vars() == ["patient_id", "start_time", "duration"]

    def test_expand_creates_explicit_time_steps(self) -> None:
        """Test expand converts windows to explicit time steps."""
        df = pl.DataFrame(
            {
                "patient_id": [1],
                "start_time": [timedelta(hours=0)],
                "duration": [timedelta(hours=3)],
                "drug": ["dopamine"],
            }
        )

        tbl = WinTable(
            df,
            id_vars=["patient_id"],
            index_var="start_time",
            interval=timedelta(hours=1),
            dur_var="duration",
        )

        expanded = tbl.expand()

        assert isinstance(expanded, TsTable)
        assert not isinstance(expanded, WinTable)
        assert len(expanded) == 4  # Hourly steps covered by the windows
        assert "duration" not in expanded.df.columns


class TestUnits:
    """Tests for units metadata propagation."""

    def test_id_table_stores_units(self) -> None:
        """Test that IdTable stores units dict."""
        tbl = IdTable(
            {"patient_id": [1, 2], "hr": [80, 85]},
            id_vars=["patient_id"],
            units={"hr": "bpm"},
        )
        assert tbl.units == {"hr": "bpm"}

    def test_id_table_units_default_none(self) -> None:
        """Test that units defaults to None for backward compatibility."""
        tbl = IdTable(
            {"patient_id": [1, 2], "hr": [80, 85]},
            id_vars=["patient_id"],
        )
        assert tbl.units is None

    def test_reconstruct_preserves_units(self) -> None:
        """Test that _reconstruct preserves units for present columns."""
        tbl = IdTable(
            {"patient_id": [1, 2], "hr": [80, 85], "temp": [36.5, 37.0]},
            id_vars=["patient_id"],
            units={"hr": "bpm", "temp": "°C"},
        )
        filtered = tbl.filter(pl.col("hr") > 80)
        assert isinstance(filtered, IdTable)
        assert filtered.units == {"hr": "bpm", "temp": "°C"}

    def test_reconstruct_drops_units_for_removed_columns(self) -> None:
        """Test that _reconstruct drops units for columns no longer present."""
        tbl = IdTable(
            {"patient_id": [1, 2], "hr": [80, 85], "temp": [36.5, 37.0]},
            id_vars=["patient_id"],
            units={"hr": "bpm", "temp": "°C"},
        )
        subset = tbl[["patient_id", "hr"]]
        assert isinstance(subset, IdTable)
        assert subset.units == {"hr": "bpm"}

    def test_reconstruct_units_none_when_all_removed(self) -> None:
        """Test units becomes None when all unit columns are removed."""
        tbl = IdTable(
            {"patient_id": [1, 2], "hr": [80, 85], "age": [45, 67]},
            id_vars=["patient_id"],
            units={"hr": "bpm"},
        )
        subset = tbl[["patient_id", "age"]]
        assert isinstance(subset, IdTable)
        assert subset.units is None

    def test_clone_preserves_units(self) -> None:
        """Test that clone() preserves units."""
        tbl = IdTable(
            {"patient_id": [1, 2], "hr": [80, 85]},
            id_vars=["patient_id"],
            units={"hr": "bpm"},
        )
        cloned = tbl.clone()
        assert cloned.units == {"hr": "bpm"}

    def test_ts_table_units(self) -> None:
        """Test TsTable accepts and propagates units."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1],
                "time": [timedelta(hours=0), timedelta(hours=1)],
                "hr": [80, 85],
            }
        )
        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
            units={"hr": "bpm"},
        )
        assert tbl.units == {"hr": "bpm"}

        # Reconstruct preserves units
        filtered = tbl.filter(pl.col("hr") > 80)
        assert isinstance(filtered, TsTable)
        assert filtered.units == {"hr": "bpm"}

    def test_ts_table_degradation_preserves_units(self) -> None:
        """Test TsTable degrading to IdTable preserves units."""
        df = pl.DataFrame(
            {
                "patient_id": [1, 1],
                "time": [timedelta(hours=0), timedelta(hours=1)],
                "hr": [80, 85],
            }
        )
        tbl = TsTable(
            df,
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
            units={"hr": "bpm"},
        )
        result = tbl[["patient_id", "hr"]]
        assert isinstance(result, IdTable)
        assert not isinstance(result, TsTable)
        assert result.units == {"hr": "bpm"}

    def test_win_table_units(self) -> None:
        """Test WinTable accepts and propagates units."""
        df = pl.DataFrame(
            {
                "patient_id": [1],
                "start_time": [timedelta(hours=0)],
                "duration": [timedelta(hours=3)],
                "rate": [5.0],
            }
        )
        tbl = WinTable(
            df,
            id_vars=["patient_id"],
            index_var="start_time",
            interval=timedelta(hours=1),
            dur_var="duration",
            units={"rate": "mcg/kg/min"},
        )
        assert tbl.units == {"rate": "mcg/kg/min"}


def _ts_table(n: int = 3) -> TsTable:
    return TsTable(
        {
            "patient_id": [1] * n,
            "time": [timedelta(hours=h) for h in range(n)],
            "hr": [80.0 + h for h in range(n)],
            "map": [60.0] * n,
        },
        id_vars=["patient_id"],
        index_var="time",
        interval=timedelta(hours=1),
        units={"hr": "bpm", "map": "mmHg"},
    )


def _win_table() -> WinTable:
    return WinTable(
        {
            "patient_id": [1, 2],
            "start": [timedelta(hours=0), timedelta(hours=2)],
            "dur": [timedelta(hours=4), timedelta(hours=3)],
            "rate": [5.0, 2.5],
        },
        id_vars=["patient_id"],
        index_var="start",
        dur_var="dur",
        interval=timedelta(hours=1),
        units={"rate": "mcg/kg/min"},
    )


def _id_table() -> IdTable:
    return IdTable(
        {"patient_id": [1, 2], "hr": [80, 90]}, units={"hr": "bpm"}, bin_mode=BinMode.RIGHT
    )


_ID_HEADER = "IdTable · id_vars: patient_id · bin_mode: right · units: hr [bpm]"
_TS_HEADER = (
    "TsTable · id_vars: patient_id · index_var: time · interval: 1:00:00"
    " · bin_mode: left · units: hr [bpm], map [mmHg]"
)
_WIN_HEADER = (
    "WinTable · id_vars: patient_id · index_var: start · dur_var: dur · interval: 1:00:00"
    " · bin_mode: left · units: rate [mcg/kg/min]"
)
_PINNED = [
    pytest.param(_id_table, _ID_HEADER, id="IdTable"),
    pytest.param(_ts_table, _TS_HEADER, id="TsTable"),
    pytest.param(_win_table, _WIN_HEADER, id="WinTable"),
]


def _text_header(tbl: IdTable) -> str:
    return repr(tbl).split("\n", 1)[0]


def _html_header(tbl: IdTable) -> str:
    out = tbl._repr_html_()
    assert out.startswith("<div><div>")
    return out.removeprefix("<div><div>").split("</div>", 1)[0]


class TestRepr:
    """Text and Jupyter HTML reprs: a metadata header above Polars' own rendering."""

    @pytest.mark.parametrize(("make", "header"), _PINNED)
    def test_html_pinned(self, make: Callable[[], IdTable], header: str) -> None:
        tbl = make()
        name, rest = header.split(" · ", 1)
        expected = f"<div><div><b>{name}</b> · {rest}</div>{tbl.df._repr_html_()}</div>"
        assert tbl._repr_html_() == expected

    @pytest.mark.parametrize(("make", "header"), _PINNED)
    def test_text_pinned(self, make: Callable[[], IdTable], header: str) -> None:
        tbl = make()
        assert repr(tbl) == header + "\n" + repr(tbl.df)
        assert repr(tbl).count("shape:") == 1

    def test_units_capped(self) -> None:
        def header(n: int) -> str:
            cols = {f"c{i}": [1.0] for i in range(n)}
            units = {f"c{i}": f"u{i}" for i in range(n)}
            return _text_header(IdTable({"patient_id": [1], **cols}, units=units))

        shown = ", ".join(f"c{i} [u{i}]" for i in range(10))
        assert header(10) == f"IdTable · id_vars: patient_id · units: {shown}"
        assert header(60) == f"IdTable · id_vars: patient_id · units: {shown}, … (+50 more)"

    @pytest.mark.parametrize("make", [_id_table, _ts_table, _win_table])
    def test_text_and_html_header_match(self, make: Callable[[], IdTable]) -> None:
        tbl = make()
        html_header = _html_header(tbl).replace("<b>", "").replace("</b>", "")
        assert html.unescape(html_header) == _text_header(tbl)

    def test_optional_fields_omitted(self) -> None:
        tbl = IdTable({"patient_id": [1], "hr": [80]}, id_vars=["patient_id"])
        assert _text_header(tbl) == "IdTable · id_vars: patient_id"
        assert _html_header(tbl) == "<b>IdTable</b> · id_vars: patient_id"
        binned = IdTable({"patient_id": [1]}, bin_mode=BinMode.LEFT)
        assert _text_header(binned) == "IdTable · id_vars: patient_id · bin_mode: left"

    def test_html_escaping(self) -> None:
        tbl = IdTable(
            {"<script>alert(1)</script>": [1], "a&b": [2]},
            units={"a&b": "<b>µg</b>"},
        )
        out = tbl._repr_html_()
        assert "<script>" not in out
        assert "<b>µg" not in out
        assert "id_vars: &lt;script&gt;alert(1)&lt;/script&gt;" in out
        assert "units: a&amp;b [&lt;b&gt;µg&lt;/b&gt;]" in out
        assert _text_header(tbl) == (
            "IdTable · id_vars: <script>alert(1)</script> · units: a&b [<b>µg</b>]"
        )
        assert html.unescape(_html_header(tbl).replace("<b>", "").replace("</b>", "")) == (
            _text_header(tbl)
        )

    def test_empty_tables(self) -> None:
        ts = TsTable(
            pl.DataFrame(
                schema={"patient_id": pl.Int64, "time": pl.Duration("us"), "hr": pl.Float64}
            ),
            id_vars=["patient_id"],
            index_var="time",
            interval=timedelta(hours=1),
        )
        win = _win_table().filter(pl.col("patient_id") < 0)
        assert len(win) == 0
        ts_header = (
            "TsTable · id_vars: patient_id · index_var: time · interval: 1:00:00 · bin_mode: left"
        )
        for tbl, header in ((ts, ts_header), (win, _WIN_HEADER)):
            assert repr(tbl).startswith(header + "\n")
            name, rest = header.split(" · ", 1)
            assert _html_header(tbl) == f"<b>{name}</b> · {rest}"
        bare = IdTable(pl.DataFrame())
        assert repr(bare).startswith("IdTable\n")
        assert _html_header(bare) == "<b>IdTable</b>"

    def test_metadata_survives_operations(self) -> None:
        tbl = _ts_table(5)
        expected = _html_header(tbl)
        results = [
            tbl.filter(pl.col("hr") > 80),
            tbl.with_columns(pl.col("hr") * 2),
            tbl.sort("hr", descending=True),
            tbl.head(2),
            tbl.select(pl.all()),
            tbl.tail(2),
        ]
        for res in results:
            assert isinstance(res, TsTable)
            assert _html_header(res) == expected

        degraded = tbl[["patient_id", "hr"]]
        assert type(degraded) is IdTable
        assert _text_header(degraded) == "IdTable · id_vars: patient_id · units: hr [bpm]"
        assert "index_var" not in degraded._repr_html_()

        std = standardize_time_names(_win_table())
        assert "index_var: time · dur_var: duration" in _html_header(std)

    def test_polars_config_honoured(self) -> None:
        tbl = _ts_table(10)
        with pl.Config(tbl_rows=2):
            out = tbl._repr_html_()
            assert out == f"<div><div>{_html_header(tbl)}</div>{tbl.df._repr_html_()}</div>"
        assert "&hellip;" in out
        with pl.Config(tbl_hide_dataframe_shape=True):
            assert "shape:" not in repr(tbl)
            assert "shape:" not in tbl._repr_html_()

    def test_ipython_display_formatter(self) -> None:
        formatters = pytest.importorskip("IPython.core.formatters")
        tbl = _ts_table()
        # A standalone DisplayFormatter runs the notebook dispatch without starting
        # an InteractiveShell, which would write history.
        data, _ = formatters.DisplayFormatter().format(tbl)
        assert data["text/html"] == tbl._repr_html_()
        assert _html_header(tbl) in data["text/html"]
        assert data["text/plain"] == repr(tbl)

    def test_display_hooks_not_delegated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            pl.DataFrame, "_repr_markdown_", lambda self: "bare frame", raising=False
        )
        tbl = _ts_table()
        assert hasattr(tbl.df, "_repr_markdown_")
        assert not hasattr(tbl, "_repr_markdown_")
        assert tbl._ipython_key_completions_() == tbl.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
