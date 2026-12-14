"""Unit and property tests for the cohort exclusion primitives.

Everything runs on synthetic frames, without data files or R. The property test
checks that sparse :func:`max_gap_per_stay` equals a brute-force dense
run-length encoding on randomized stays. The efficient pipeline relies on this
equivalence.
"""

from __future__ import annotations

import random
from datetime import timedelta

import polars as pl
import pytest

from pricu.core.tables import IdTable, TsTable
from pricu.data.exclusion import (
    Exclusion,
    apply_exclusions,
    count_obs_per_stay,
    max_gap_per_stay,
)

H = timedelta(hours=1)
FIVE_MIN = timedelta(minutes=5)


def _ts(rows: dict[str, list], interval: timedelta = H) -> TsTable:
    return TsTable(
        pl.DataFrame(rows), id_vars=["id"], index_var="time", interval=interval, validate=False
    )


def _win(rows: dict[str, list]) -> IdTable:
    return IdTable(pl.DataFrame(rows), id_vars=["id"], validate=False, _finalize=False)


def _dense_rle_gap(occupied_cells: set[int], c_max: int) -> int:
    """Brute-force longest run of empty cells over grid cells ``0..c_max``."""
    best = run = 0
    for c in range(c_max + 1):
        if c in occupied_cells:
            run = 0
        else:
            run += 1
            best = max(best, run)
    return best


# --------------------------------------------------------------------------- #
# count_obs_per_stay
# --------------------------------------------------------------------------- #


class TestCountObsPerStay:
    def test_counts_rows_per_stay(self) -> None:
        ts = _ts(
            {
                "id": [1, 1, 1, 2],
                "time": [0 * H, 1 * H, 2 * H, 0 * H],
                "hr": [80.0, 81.0, 82.0, 70.0],
            }
        )
        out = count_obs_per_stay(ts).df.sort("id")
        assert out.to_dicts() == [{"id": 1, "count": 3}, {"id": 2, "count": 1}]

    def test_counts_rows_not_nonnull(self) -> None:
        """R's ``.N`` counts merged rows, even ones where the value is null."""
        ts = _ts({"id": [1, 1], "time": [0 * H, 1 * H], "hr": [80.0, None]})
        out = count_obs_per_stay(ts).df
        assert out.filter(pl.col("id") == 1)["count"].item() == 2

    def test_custom_count_var(self) -> None:
        ts = _ts({"id": [1], "time": [0 * H], "hr": [80.0]})
        assert "n_obs" in count_obs_per_stay(ts, count_var="n_obs").df.columns

    def test_empty(self) -> None:
        ts = _ts({"id": [], "time": [], "hr": []})
        assert count_obs_per_stay(ts).df.height == 0


# --------------------------------------------------------------------------- #
# max_gap_per_stay — explicit cases
# --------------------------------------------------------------------------- #


class TestMaxGapExplicit:
    def test_interior_and_edge_runs(self) -> None:
        # Cover gaps at the window edges and between observations.
        ts = _ts(
            {"id": [1, 1, 2, 2], "time": [2 * H, 3 * H, 0 * H, 5 * H], "hr": [1.0, 1.0, 1.0, 1.0]}
        )
        win = _win({"id": [1, 2], "start": [0 * H, 0 * H], "end": [5 * H, 5 * H]})
        out = max_gap_per_stay(ts, win, interval=H).df.sort("id")
        assert out.to_dicts() == [{"id": 1, "max_gap": 2}, {"id": 2, "max_gap": 4}]

    def test_zero_obs_stay_gets_full_span(self) -> None:
        # With no observations, the gap spans the window, including both endpoints.
        ts = _ts({"id": [1], "time": [0 * H], "hr": [1.0]})
        win = _win({"id": [1, 3], "start": [0 * H, 0 * H], "end": [5 * H, 3 * H]})
        out = max_gap_per_stay(ts, win, interval=H).df.sort("id")
        assert out.filter(pl.col("id") == 3)["max_gap"].item() == 4

    def test_fully_dense_stay_has_zero_gap(self) -> None:
        ts = _ts({"id": [1] * 4, "time": [0 * H, 1 * H, 2 * H, 3 * H], "hr": [1.0, 1.0, 1.0, 1.0]})
        win = _win({"id": [1], "start": [0 * H], "end": [3 * H]})
        assert max_gap_per_stay(ts, win, interval=H).df["max_gap"].item() == 0

    def test_all_null_row_is_not_occupied(self) -> None:
        # A null-only row leaves its cell empty, so the gap spans the window.
        ts = _ts({"id": [1], "time": [2 * H], "hr": [None]})
        win = _win({"id": [1], "start": [0 * H], "end": [5 * H]})
        assert max_gap_per_stay(ts, win, interval=H).df["max_gap"].item() == 6

    def test_any_nonnull_across_wide_cols_counts(self) -> None:
        # In a wide table, any non-null data value makes the cell occupied.
        ts = TsTable(
            pl.DataFrame({"id": [1], "time": [2 * H], "hr": [None], "map": [65.0]}),
            id_vars=["id"],
            index_var="time",
            interval=H,
            validate=False,
        )
        win = _win({"id": [1], "start": [0 * H], "end": [5 * H]})
        # The longer of the leading and trailing gaps determines the result.
        assert max_gap_per_stay(ts, win, interval=H).df["max_gap"].item() == 3

    def test_observations_outside_window_are_clipped(self) -> None:
        # Ignore out-of-window observations when marking occupied cells.
        ts = _ts({"id": [1], "time": [10 * H], "hr": [1.0]})
        win = _win({"id": [1], "start": [0 * H], "end": [5 * H]})
        assert max_gap_per_stay(ts, win, interval=H).df["max_gap"].item() == 6

    def test_five_minute_interval(self) -> None:
        # Observations at both endpoints leave an interior gap measured in interval cells.
        ts = _ts(
            {"id": [1, 1], "time": [timedelta(0), timedelta(minutes=30)], "hr": [1.0, 1.0]},
            interval=FIVE_MIN,
        )
        win = _win({"id": [1], "start": [timedelta(0)], "end": [timedelta(minutes=30)]})
        assert max_gap_per_stay(ts, win, interval=FIVE_MIN).df["max_gap"].item() == 5


# --------------------------------------------------------------------------- #
# max_gap_per_stay — property test vs brute-force dense RLE
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("interval", [H, FIVE_MIN], ids=["1h", "5min"])
def test_max_gap_matches_dense_rle(interval: timedelta) -> None:
    """Randomized: sparse max_gap_per_stay == brute-force dense run-length."""
    rng = random.Random(20260607)
    n_stays = 60

    win_rows: dict[str, list] = {"id": [], "start": [], "end": []}
    ts_rows: dict[str, list] = {"id": [], "time": [], "hr": []}
    expected: dict[int, int] = {}

    for sid in range(1, n_stays + 1):
        c_max = rng.randint(0, 40)  # window spans cells 0..c_max
        win_rows["id"].append(sid)
        win_rows["start"].append(timedelta(0))
        win_rows["end"].append(c_max * interval)

        # Random occupied cells within 0..c_max (sometimes none).
        if rng.random() < 0.1:
            occ: set[int] = set()
        else:
            k = rng.randint(1, c_max + 1)
            occ = set(rng.sample(range(c_max + 1), k))
        for c in sorted(occ):
            ts_rows["id"].append(sid)
            ts_rows["time"].append(c * interval)
            ts_rows["hr"].append(1.0)
        expected[sid] = _dense_rle_gap(occ, c_max)

    ts = _ts(ts_rows, interval=interval)
    win = _win(win_rows)
    got = {
        r["id"]: r["max_gap"] for r in max_gap_per_stay(ts, win, interval=interval).df.to_dicts()
    }

    assert got == expected


# --------------------------------------------------------------------------- #
# apply_exclusions
# --------------------------------------------------------------------------- #


class TestApplyExclusions:
    def test_sequential_attrition_counts(self) -> None:
        win = _win({"id": [1, 2, 3, 4], "start": [timedelta(0)] * 4, "end": [H] * 4})
        # Later exclusions count only IDs still in the cohort as new removals.
        inc, attr = apply_exclusions(
            win,
            [
                Exclusion("excl1", pl.DataFrame({"id": [3]})),
                Exclusion("excl2", pl.DataFrame({"id": [2, 3]})),
            ],
        )
        assert sorted(inc.df["id"].to_list()) == [1, 4]
        assert attr.to_dicts() == [
            {"step": "excl1", "incl_n": 3, "excl_n_total": 1, "excl_n": 1},
            {"step": "excl2", "incl_n": 2, "excl_n_total": 2, "excl_n": 1},
        ]

    def test_duplicate_ids_in_excl_set_deduped(self) -> None:
        win = _win({"id": [1, 2, 3], "start": [timedelta(0)] * 3, "end": [H] * 3})
        inc, attr = apply_exclusions(win, [Exclusion("e", pl.DataFrame({"id": [2, 2, 2]}))])
        assert sorted(inc.df["id"].to_list()) == [1, 3]
        # Count distinct exclusion IDs, as R does with unique().
        assert attr.to_dicts() == [{"step": "e", "incl_n": 2, "excl_n_total": 1, "excl_n": 1}]

    def test_out_of_cohort_ids_counted_in_total_not_removed(self) -> None:
        win = _win({"id": [1, 2], "start": [timedelta(0)] * 2, "end": [H] * 2})
        # IDs outside the cohort count toward excl_n_total only.
        _, attr = apply_exclusions(win, [Exclusion("e", pl.DataFrame({"id": [99]}))])
        assert attr.to_dicts() == [{"step": "e", "incl_n": 2, "excl_n_total": 1, "excl_n": 0}]

    def test_empty_exclusions(self) -> None:
        win = _win({"id": [1, 2], "start": [timedelta(0)] * 2, "end": [H] * 2})
        inc, attr = apply_exclusions(win, [])
        assert sorted(inc.df["id"].to_list()) == [1, 2]
        assert attr.height == 0
        assert attr.columns == ["step", "incl_n", "excl_n_total", "excl_n"]

    def test_empty_cohort(self) -> None:
        """A typed empty cohort still counts a valid exclusion id in ``excl_n_total``."""
        win = IdTable(
            pl.DataFrame({"id": []}, schema={"id": pl.Int64}),
            id_vars=["id"],
            validate=False,
            _finalize=False,
        )
        inc, attr = apply_exclusions(win, [Exclusion("e", pl.DataFrame({"id": [1]}))])
        assert inc.df.height == 0
        assert attr.to_dicts() == [{"step": "e", "incl_n": 0, "excl_n_total": 1, "excl_n": 0}]

    def test_empty_untyped_cohort(self) -> None:
        """An untyped (Null dtype) empty cohort has no id type to cast to.

        Exclusion ids are cast to the cohort's id dtype and ids that cannot be cast
        are dropped, so nothing counts here.
        """
        win = _win({"id": [], "start": [], "end": []})
        inc, attr = apply_exclusions(win, [Exclusion("e", pl.DataFrame({"id": [1]}))])
        assert inc.df.height == 0
        assert attr.to_dicts() == [{"step": "e", "incl_n": 0, "excl_n_total": 0, "excl_n": 0}]

    def test_mixed_id_dtype_excl_set(self) -> None:
        """Exclusion ids stored as Float64 still match an Int64 cohort."""
        win = _win({"id": [1, 2, 3], "start": [timedelta(0)] * 3, "end": [H] * 3})
        inc, _ = apply_exclusions(win, [Exclusion("e", pl.DataFrame({"id": [2.0, 3.0]}))])
        assert sorted(inc.df["id"].to_list()) == [1]
