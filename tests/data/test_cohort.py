"""Unit tests for ``pricu.data.cohort`` on synthetic data.

Covers ``clip_max_len``, ``clip_to_windows`` and ``expand_to_grid`` — the
composable windowing primitives. ``stay_windows`` and ``extract_ts`` need a
real source and are exercised by ``test_cohort_integration.py``.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl
import pytest

from pricu.core.tables import BinMode, IdTable, TsTable, WinTable
from pricu.data.cohort import clip_max_len, clip_to_windows, expand_to_grid

H = timedelta(hours=1)
DUR_US = pl.Duration("us")


def _windows(
    rows: list[tuple[int, timedelta, timedelta]],
    *,
    bin_mode: BinMode | None = None,
) -> IdTable:
    """rows of (sid, start, end) -> a window IdTable.

    When ``bin_mode`` is supplied the windows are tagged so that
    :func:`expand_to_grid` aligns its grid to that edge convention.
    """
    return IdTable(
        pl.DataFrame(
            {
                "sid": [r[0] for r in rows],
                "start": [r[1] for r in rows],
                "end": [r[2] for r in rows],
            },
            schema={"sid": pl.Int64, "start": DUR_US, "end": DUR_US},
        ),
        id_vars=["sid"],
        bin_mode=bin_mode,
        validate=False,
        _finalize=False,
    )


def _ts(
    rows: list[tuple[int, timedelta, float]],
    *,
    col: str = "hr",
    bin_mode: BinMode = BinMode.LEFT,
) -> TsTable:
    """rows of (sid, t, value) -> a TsTable."""
    return TsTable(
        pl.DataFrame(
            {
                "sid": [r[0] for r in rows],
                "index_var": [r[1] for r in rows],
                col: [r[2] for r in rows],
            },
            schema={"sid": pl.Int64, "index_var": DUR_US, col: pl.Float64},
        ),
        id_vars=["sid"],
        index_var="index_var",
        interval=H,
        bin_mode=bin_mode,
    )


# ---------------------------------------------------------------------------
# clip_max_len
# ---------------------------------------------------------------------------
class TestClipMaxLen:
    def test_caps_long_windows(self) -> None:
        win = _windows([(1, timedelta(0), 10 * H)])
        out = clip_max_len(win, 4 * H)
        assert out.df["end"].to_list() == [4 * H]

    def test_leaves_short_windows(self) -> None:
        win = _windows([(1, timedelta(0), 2 * H)])
        out = clip_max_len(win, 4 * H)
        assert out.df["end"].to_list() == [2 * H]

    def test_mixed(self) -> None:
        win = _windows([(1, timedelta(0), 10 * H), (2, timedelta(0), 1 * H)])
        out = clip_max_len(win, 4 * H)
        assert dict(zip(out.df["sid"], out.df["end"], strict=True)) == {1: 4 * H, 2: 1 * H}

    def test_nonzero_start(self) -> None:
        """The cap is relative to start, not to 0."""
        win = _windows([(1, 5 * H, 100 * H)])
        out = clip_max_len(win, 4 * H)
        assert out.df["end"].to_list() == [9 * H]  # start(5) + 4

    def test_zero_max_len(self) -> None:
        win = _windows([(1, 3 * H, 10 * H)])
        out = clip_max_len(win, timedelta(0))
        assert out.df["end"].to_list() == [3 * H]  # degenerate [start, start]

    def test_empty_windows(self) -> None:
        out = clip_max_len(_windows([]), 4 * H)
        assert out.df.height == 0

    def test_returns_idtable(self) -> None:
        out = clip_max_len(_windows([(1, timedelta(0), 10 * H)]), 4 * H)
        assert isinstance(out, IdTable)

    def test_reference_data(self) -> None:
        """reference='data' caps at min(observed index) + max_len."""
        win = _windows([(1, timedelta(0), 100 * H)])
        data = _ts([(1, 10 * H, 1.0), (1, 12 * H, 2.0)])  # first obs at 10h
        out = clip_max_len(win, 4 * H, reference="data", data=data)
        assert out.df["end"].to_list() == [14 * H]  # 10 + 4

    def test_reference_data_requires_data(self) -> None:
        with pytest.raises(ValueError, match="requires"):
            clip_max_len(_windows([(1, timedelta(0), H)]), H, reference="data")


# ---------------------------------------------------------------------------
# clip_to_windows
# ---------------------------------------------------------------------------
class TestClipToWindows:
    def test_keeps_in_window_rows(self) -> None:
        data = _ts([(1, timedelta(0), 1.0), (1, H, 2.0), (1, 2 * H, 3.0)])
        win = _windows([(1, timedelta(0), 3 * H)])
        assert clip_to_windows(data, win).df.height == 3

    def test_drops_out_of_window_rows(self) -> None:
        data = _ts([(1, timedelta(0), 1.0), (1, 5 * H, 2.0)])
        win = _windows([(1, timedelta(0), 2 * H)])
        out = clip_to_windows(data, win)
        assert out.df.height == 1
        assert out.df["index_var"].to_list() == [timedelta(0)]

    def test_boundary_inclusive(self) -> None:
        """Rows exactly at start and end are kept."""
        data = _ts([(1, timedelta(0), 1.0), (1, 2 * H, 2.0)])
        win = _windows([(1, timedelta(0), 2 * H)])
        assert clip_to_windows(data, win).df.height == 2

    def test_stay_absent_from_windows_dropped(self) -> None:
        data = _ts([(1, H, 1.0), (2, H, 2.0)])
        win = _windows([(1, timedelta(0), 3 * H)])  # no stay 2
        out = clip_to_windows(data, win)
        assert out.df["sid"].unique().to_list() == [1]

    def test_empty_data(self) -> None:
        out = clip_to_windows(_ts([]), _windows([(1, timedelta(0), 3 * H)]))
        assert out.df.height == 0

    def test_returns_tstable(self) -> None:
        out = clip_to_windows(_ts([(1, H, 1.0)]), _windows([(1, timedelta(0), 3 * H)]))
        assert isinstance(out, TsTable)
        assert "start" not in out.df.columns and "end" not in out.df.columns


# ---------------------------------------------------------------------------
# expand_to_grid
# ---------------------------------------------------------------------------
class TestExpandToGrid:
    def test_dense_grid_with_nulls(self) -> None:
        """Every (stay, step) cell exists; missing observations are null."""
        data = _ts([(1, timedelta(0), 1.0), (1, 2 * H, 3.0)])  # gap at 1h
        win = _windows([(1, timedelta(0), 2 * H)])
        out = expand_to_grid(data, win, clip=True)
        assert out.df.height == 3  # 0,1,2h
        assert out.df.sort("index_var")["hr"].to_list() == [1.0, None, 3.0]

    def test_clip_true_drops_out_of_window_obs(self) -> None:
        data = _ts([(1, timedelta(0), 1.0), (1, 5 * H, 9.0)])
        win = _windows([(1, timedelta(0), 2 * H)])
        out = expand_to_grid(data, win, clip=True)
        assert out.df.height == 3
        assert 9.0 not in out.df["hr"].to_list()

    def test_clip_false_keeps_out_of_window_obs(self) -> None:
        data = _ts([(1, timedelta(0), 1.0), (1, 5 * H, 9.0)])
        win = _windows([(1, timedelta(0), 2 * H)])
        out = expand_to_grid(data, win, clip=False)
        # grid extended to the observed max (5h) -> 0..5h
        assert out.df.height == 6
        assert 9.0 in out.df["hr"].to_list()

    def test_clip_monotonic_row_count(self) -> None:
        data = _ts([(1, timedelta(0), 1.0), (1, 8 * H, 9.0)])
        win = _windows([(1, timedelta(0), 2 * H)])
        assert (
            expand_to_grid(data, win, clip=True).df.height
            <= expand_to_grid(data, win, clip=False).df.height
        )

    def test_single_timestep_window(self) -> None:
        data = _ts([(1, timedelta(0), 1.0)])
        win = _windows([(1, timedelta(0), timedelta(0))])
        out = expand_to_grid(data, win, clip=True)
        assert out.df.height == 1

    def test_stay_in_windows_without_data(self) -> None:
        """A stay present in windows but absent from data -> full null grid."""
        data = _ts([(1, timedelta(0), 1.0)])
        win = _windows([(1, timedelta(0), H), (2, timedelta(0), 2 * H)])
        out = expand_to_grid(data, win, clip=True)
        s2 = out.df.filter(pl.col("sid") == 2)
        assert s2.height == 3 and s2["hr"].null_count() == 3

    def test_multi_stay_grid(self) -> None:
        data = _ts([(1, timedelta(0), 1.0), (2, timedelta(0), 2.0)])
        win = _windows([(1, timedelta(0), 2 * H), (2, timedelta(0), H)])
        out = expand_to_grid(data, win, clip=True)
        by = dict(out.df.group_by("sid").len().iter_rows())
        assert by == {1: 3, 2: 2}

    def test_wintable_input_is_expanded(self) -> None:
        """A WinTable passed as data is expanded before gridding."""
        wt = WinTable(
            pl.DataFrame(
                {"sid": [1], "index_var": [timedelta(0)], "d": [2 * H], "v": [7.0]},
                schema={"sid": pl.Int64, "index_var": DUR_US, "d": DUR_US, "v": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="index_var",
            interval=H,
            dur_var="d",
        )
        win = _windows([(1, timedelta(0), 2 * H)])
        out = expand_to_grid(wt, win, clip=True)
        assert isinstance(out, TsTable)
        assert out.df.height == 3

    @staticmethod
    def _overlapping_win(values: list[object], dtype: pl.DataType) -> WinTable:
        """Stay 1: [1h, +2h] and [2h, +2h] overlap on 2h and 3h; stay 2: [0h, +1h]."""
        return WinTable(
            pl.DataFrame(
                {
                    "sid": [1, 1, 2],
                    "index_var": [H, 2 * H, timedelta(0)],
                    "d": [2 * H, 2 * H, H],
                    "v": values,
                },
                schema={"sid": pl.Int64, "index_var": DUR_US, "d": DUR_US, "v": dtype},
            ),
            id_vars=["sid"],
            index_var="index_var",
            interval=H,
            dur_var="d",
        )

    @staticmethod
    def _stay1(out: TsTable) -> list[object]:
        return out.df.filter(pl.col("sid") == 1).sort("index_var")["v"].to_list()

    # Expected values are ricu's: merge(grid, expand(x, aggregate = NULL)) on
    # the same synthetic win_tbl gives, for stay 1 on the 0..5h grid,
    # numeric [NA, 10, 20, 20, 30, NA] (median), logical [NA, T, T, T, F, NA]
    # (any) and character [NA, inv, inv, inv, noninv, NA] (first).
    @pytest.mark.parametrize(
        ("values", "dtype", "expected"),
        [
            ([10.0, 30.0, 5.0], pl.Float64(), [None, 10.0, 20.0, 20.0, 30.0, None]),
            ([True, False, True], pl.Boolean(), [None, True, True, True, False, None]),
            (
                ["invasive", "noninvasive", "invasive"],
                pl.String(),
                [None, "invasive", "invasive", "invasive", "noninvasive", None],
            ),
        ],
        ids=["numeric-median", "logical-any", "character-first"],
    )
    def test_wintable_overlapping_windows_one_row_per_cell(
        self, values: list[object], dtype: pl.DataType, expected: list[object]
    ) -> None:
        """Overlapping windows are aggregated per (stay, step) like ricu's expand."""
        win = _windows([(1, timedelta(0), 5 * H), (2, timedelta(0), 5 * H)])
        out = expand_to_grid(self._overlapping_win(values, dtype), win, clip=True)
        assert out.df.height == 12  # exactly the grid: 2 stays x 6 steps
        assert out.df.select("sid", "index_var").is_duplicated().sum() == 0
        assert self._stay1(out) == expected

    def test_wintable_explicit_aggregate(self) -> None:
        win = _windows([(1, timedelta(0), 5 * H)])
        out = expand_to_grid(
            self._overlapping_win([10.0, 30.0, 5.0], pl.Float64()), win, clip=True, aggregate="max"
        )
        assert self._stay1(out) == [None, 10.0, 30.0, 30.0, 30.0, None]

    def test_wintable_aggregate_false_keeps_duplicates(self) -> None:
        """aggregate=False is plain expand(): overlaps duplicate grid cells."""
        win = _windows([(1, timedelta(0), 5 * H)])
        out = expand_to_grid(
            self._overlapping_win([10.0, 30.0, 5.0], pl.Float64()), win, clip=True, aggregate=False
        )
        assert out.df.height == 8  # 6 grid cells + 2 overlap duplicates

    def test_empty_windows(self) -> None:
        out = expand_to_grid(_ts([(1, H, 1.0)]), _windows([]), clip=True)
        assert out.df.height == 0

    def test_irregular_bin_mode_rejected(self) -> None:
        data = TsTable(
            pl.DataFrame(
                {"sid": [1], "index_var": [timedelta(0)], "hr": [1.0]},
                schema={"sid": pl.Int64, "index_var": DUR_US, "hr": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="index_var",
            interval=H,
            bin_mode=BinMode.IRREGULAR,
        )
        with pytest.raises(ValueError, match="regular grid"):
            expand_to_grid(data, _windows([(1, timedelta(0), H)]))

    def test_grid_is_gap_free(self) -> None:
        data = _ts([(1, timedelta(0), 1.0)])
        win = _windows([(1, timedelta(0), 5 * H)])
        out = expand_to_grid(data, win, clip=True)
        ts = out.df.sort("index_var")["index_var"]
        assert all(d == H for d in ts.diff().drop_nulls())

    def test_max_grid_span_caps_pathological_window(self) -> None:
        """A pathological window span is capped so the grid stays bounded."""
        data = _ts([(1, timedelta(0), 1.0)])
        win = _windows([(1, timedelta(0), timedelta(days=5000))])
        out = expand_to_grid(data, win, clip=True, max_grid_span=timedelta(days=10))
        assert out.df.height == 10 * 24 + 1  # capped, not 5000*24

    def test_max_grid_span_caps_clip_false_obs_outlier(self) -> None:
        """clip=False: a pathological observation timestamp can't explode the grid."""
        data = _ts([(1, timedelta(0), 1.0), (1, timedelta(days=9000), 2.0)])
        win = _windows([(1, timedelta(0), 3 * H)])
        out = expand_to_grid(data, win, clip=False, max_grid_span=timedelta(days=5))
        assert out.df.height == 5 * 24 + 1  # capped, not 9000*24

    def test_max_grid_span_none_disables_cap(self) -> None:
        data = _ts([(1, timedelta(0), 1.0)])
        win = _windows([(1, timedelta(0), 3 * H)])
        out = expand_to_grid(data, win, clip=True, max_grid_span=None)
        assert out.df.height == 4


# ---------------------------------------------------------------------------
# bin_mode = RIGHT support across the cohort pipeline
# ---------------------------------------------------------------------------
class TestBinModeRight:
    """Property tests for RIGHT-mode correctness in cohort helpers.

    These pin the contract: RIGHT-snapped data joins cleanly against a
    RIGHT-tagged windows table, mismatched modes raise loudly, and the
    LEFT-default path stays byte-identical when no bin_mode is supplied.
    """

    def test_clip_max_len_left_byte_identical_for_integer_max_len(self) -> None:
        """LEFT default + integer-multiple max_len: re-snap is a no-op."""
        win = _windows([(1, timedelta(0), 10 * H)])  # bin_mode=None -> LEFT default
        out_with = clip_max_len(win, 4 * H, interval=H)
        out_without = clip_max_len(win, 4 * H)  # no interval -> no re-snap
        assert out_with.df["end"].to_list() == out_without.df["end"].to_list() == [4 * H]

    def test_clip_max_len_left_floors_fractional_max_len(self) -> None:
        """LEFT-mode re-snap floors a fractional max_len."""
        win = _windows([(1, timedelta(0), 10 * H)], bin_mode=BinMode.LEFT)
        out = clip_max_len(win, timedelta(hours=3, minutes=30), interval=H)
        # floor((0 + 3h30m) / 1h) * 1h = 3h
        assert out.df["end"].to_list() == [3 * H]

    def test_clip_max_len_right_ceils_fractional_max_len(self) -> None:
        """RIGHT-mode re-snap ceils a fractional max_len."""
        win = _windows([(1, timedelta(0), 10 * H)], bin_mode=BinMode.RIGHT)
        out = clip_max_len(win, timedelta(hours=3, minutes=30), interval=H)
        # ceil((0 + 3h30m) / 1h) * 1h = 4h
        assert out.df["end"].to_list() == [4 * H]
        # bin_mode propagates through _rebuild
        assert out.bin_mode == BinMode.RIGHT

    def test_expand_to_grid_raises_on_mismatch(self) -> None:
        """windows.bin_mode != data.bin_mode must raise, not silently misjoin."""
        data = _ts([(1, H, 1.0)], bin_mode=BinMode.RIGHT)
        win = _windows([(1, timedelta(0), 2 * H)], bin_mode=BinMode.LEFT)
        with pytest.raises(ValueError, match="bin_mode"):
            expand_to_grid(data, win, clip=True)

    def test_expand_to_grid_raises_on_mismatch_reversed(self) -> None:
        data = _ts([(1, timedelta(0), 1.0)], bin_mode=BinMode.LEFT)
        win = _windows([(1, H, 2 * H)], bin_mode=BinMode.RIGHT)
        with pytest.raises(ValueError, match="bin_mode"):
            expand_to_grid(data, win, clip=True)

    def test_expand_to_grid_right_happy_path_no_nulls(self) -> None:
        """RIGHT-tagged windows + RIGHT data: every cell joins, zero nulls."""
        data = _ts(
            [(1, H, 1.0), (1, 2 * H, 2.0), (1, 3 * H, 3.0)],
            bin_mode=BinMode.RIGHT,
        )
        win = _windows([(1, H, 3 * H)], bin_mode=BinMode.RIGHT)
        out = expand_to_grid(data, win, clip=True)
        assert out.bin_mode == BinMode.RIGHT
        assert out.df.height == 3  # cells at 1h, 2h, 3h
        assert out.df["hr"].null_count() == 0
        # Grid timestamps are the RIGHT-snapped data timestamps.
        assert sorted(out.df["index_var"].to_list()) == [H, 2 * H, 3 * H]

    def test_expand_to_grid_default_windows_bin_mode_is_left(self) -> None:
        """Legacy windows built without a bin_mode tag default to LEFT."""
        # bin_mode=None on the windows; data is LEFT (the existing convention).
        data = _ts([(1, timedelta(0), 1.0)])  # bin_mode=BinMode.LEFT
        win = _windows([(1, timedelta(0), 2 * H)])  # bin_mode=None
        # Must succeed (no mismatch), proving the default-LEFT inference.
        out = expand_to_grid(data, win, clip=True)
        assert out.bin_mode == BinMode.LEFT

    def test_left_vs_right_same_data_same_observation_count(self) -> None:
        """Metamorphic: extracting the same observations under LEFT vs RIGHT
        yields the same number of non-null cells (just shifted by +interval)."""
        # Three observations at the same fractional time points, snapped twice.
        left_data = _ts(
            [(1, timedelta(0), 1.0), (1, H, 2.0), (1, 2 * H, 3.0)],
            bin_mode=BinMode.LEFT,
        )
        right_data = _ts(
            [(1, H, 1.0), (1, 2 * H, 2.0), (1, 3 * H, 3.0)],
            bin_mode=BinMode.RIGHT,
        )
        # Windows snapped consistently with each mode.
        left_win = _windows([(1, timedelta(0), 2 * H)], bin_mode=BinMode.LEFT)
        right_win = _windows([(1, H, 3 * H)], bin_mode=BinMode.RIGHT)

        left_out = expand_to_grid(left_data, left_win, clip=True)
        right_out = expand_to_grid(right_data, right_win, clip=True)

        # Both grids have the same height and same non-null observation count
        # (the join did not silently lose rows in either direction).
        assert left_out.df.height == right_out.df.height == 3
        assert left_out.df["hr"].null_count() == right_out.df["hr"].null_count() == 0
        # Values are preserved positionally (same sort order).
        assert (
            sorted(left_out.df["hr"].to_list())
            == sorted(right_out.df["hr"].to_list())
            == [1.0, 2.0, 3.0]
        )

    def test_clip_to_windows_does_not_check_bin_mode(self) -> None:
        """clip_to_windows is a pure filter; it does not require matched modes."""
        # Sanity: data RIGHT, windows None — clip_to_windows just filters by
        # range, so this must work (no bin_mode comparison here).
        data = _ts([(1, H, 1.0), (1, 2 * H, 2.0)], bin_mode=BinMode.RIGHT)
        win = _windows([(1, H, 2 * H)])
        out = clip_to_windows(data, win)
        assert out.df.height == 2


# ---------------------------------------------------------------------------
# Mixed id-column dtype across windows and data (Int64 in some tables,
# Float64 in others). Joins must coerce to a common dtype, not raise.
# ---------------------------------------------------------------------------
class TestMixedIdDtype:
    @staticmethod
    def _ts_float_id(rows: list[tuple[float, timedelta, float]]) -> TsTable:
        """A TsTable whose id column is Float64 (as some sources store it)."""
        return TsTable(
            pl.DataFrame(
                {
                    "sid": [r[0] for r in rows],
                    "index_var": [r[1] for r in rows],
                    "hr": [r[2] for r in rows],
                },
                schema={"sid": pl.Float64, "index_var": DUR_US, "hr": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="index_var",
            interval=H,
        )

    def test_expand_to_grid_clip_true_int_windows_float_data(self) -> None:
        """Int64 windows + Float64 data must join (coerced), not SchemaError."""
        data = self._ts_float_id([(1.0, timedelta(0), 5.0), (1.0, 2 * H, 7.0)])
        win = _windows([(1, timedelta(0), 2 * H)])  # sid is Int64
        out = expand_to_grid(data, win, clip=True)
        assert out.df.height == 3  # 0,1,2h
        assert out.df.sort("index_var")["hr"].to_list() == [5.0, None, 7.0]

    def test_expand_to_grid_clip_false_int_windows_float_data(self) -> None:
        data = self._ts_float_id([(1.0, timedelta(0), 5.0), (1.0, 4 * H, 9.0)])
        win = _windows([(1, timedelta(0), 2 * H)])
        out = expand_to_grid(data, win, clip=False)  # extends to obs max (4h)
        assert out.df.height == 5
        assert 9.0 in out.df["hr"].to_list()

    def test_clip_to_windows_int_windows_float_data(self) -> None:
        data = self._ts_float_id([(1.0, timedelta(0), 5.0), (1.0, 5 * H, 9.0)])
        win = _windows([(1, timedelta(0), 2 * H)])
        out = clip_to_windows(data, win)
        assert out.df.height == 1  # only the in-window row

    def test_clip_max_len_data_ref_int_windows_float_data(self) -> None:
        data = self._ts_float_id([(1.0, 10 * H, 1.0), (1.0, 12 * H, 2.0)])
        win = _windows([(1, timedelta(0), 100 * H)])
        out = clip_max_len(win, 4 * H, reference="data", data=data)
        assert out.df["end"].to_list() == [14 * H]  # first obs (10h) + 4h
