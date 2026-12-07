"""Unit + property tests for the cohort exclusion primitives.

No data files, no R: everything runs on synthetic frames. The headline test is
the metamorphic check that :func:`max_gap_per_stay` (sparse, no dense grid)
equals a brute-force dense run-length encoding across randomized stays — this
pins the sparse↔dense equivalence the efficient pipeline relies on.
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
        # s1: window [0,5h], obs 2h,3h -> [F,F,T,T,F,F] longest=2
        # s2: window [0,5h], obs 0h,5h -> [T,F,F,F,F,T] longest=4
        ts = _ts(
            {"id": [1, 1, 2, 2], "time": [2 * H, 3 * H, 0 * H, 5 * H], "hr": [1.0, 1.0, 1.0, 1.0]}
        )
        win = _win({"id": [1, 2], "start": [0 * H, 0 * H], "end": [5 * H, 5 * H]})
        out = max_gap_per_stay(ts, win, interval=H).df.sort("id")
        assert out.to_dicts() == [{"id": 1, "max_gap": 2}, {"id": 2, "max_gap": 4}]

    def test_zero_obs_stay_gets_full_span(self) -> None:
        # stay 3 has a window but no observations -> every cell empty = C+1
        ts = _ts({"id": [1], "time": [0 * H], "hr": [1.0]})
        win = _win({"id": [1, 3], "start": [0 * H, 0 * H], "end": [5 * H, 3 * H]})
        out = max_gap_per_stay(ts, win, interval=H).df.sort("id")
        assert out.filter(pl.col("id") == 3)["max_gap"].item() == 4  # cells 0..3

    def test_fully_dense_stay_has_zero_gap(self) -> None:
        ts = _ts({"id": [1] * 4, "time": [0 * H, 1 * H, 2 * H, 3 * H], "hr": [1.0, 1.0, 1.0, 1.0]})
        win = _win({"id": [1], "start": [0 * H], "end": [3 * H]})
        assert max_gap_per_stay(ts, win, interval=H).df["max_gap"].item() == 0

    def test_all_null_row_is_not_occupied(self) -> None:
        # A row exists at cell 2 but its only data var is null -> not occupied,
        # so the gap spans cells 0..5 entirely (C+1 = 6).
        ts = _ts({"id": [1], "time": [2 * H], "hr": [None]})
        win = _win({"id": [1], "start": [0 * H], "end": [5 * H]})
        assert max_gap_per_stay(ts, win, interval=H).df["max_gap"].item() == 6

    def test_any_nonnull_across_wide_cols_counts(self) -> None:
        # Wide table: cell 2 occupied because `map` is non-null though `hr` is null.
        ts = TsTable(
            pl.DataFrame({"id": [1], "time": [2 * H], "hr": [None], "map": [65.0]}),
            id_vars=["id"],
            index_var="time",
            interval=H,
            validate=False,
        )
        win = _win({"id": [1], "start": [0 * H], "end": [5 * H]})
        # occupied at cell 2 -> runs: leading 2, trailing 3 -> max 3
        assert max_gap_per_stay(ts, win, interval=H).df["max_gap"].item() == 3

    def test_observations_outside_window_are_clipped(self) -> None:
        # obs at cell 10 lies past end (cell 5) -> ignored; stay treated as empty.
        ts = _ts({"id": [1], "time": [10 * H], "hr": [1.0]})
        win = _win({"id": [1], "start": [0 * H], "end": [5 * H]})
        assert max_gap_per_stay(ts, win, interval=H).df["max_gap"].item() == 6

    def test_five_minute_interval(self) -> None:
        # window [0, 30min], obs at 0 and 30min -> 5 interior empty cells (5,10,..25)
        ts = _ts(
            {"id": [1, 1], "time": [timedelta(0), timedelta(minutes=30)], "hr": [1.0, 1.0]},
            interval=FIVE_MIN,
        )
        win = _win({"id": [1], "start": [timedelta(0)], "end": [timedelta(minutes=30)]})
        # C = 30/5 = 6 cells (0..6); occupied {0,6}; interior run = 5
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
        # excl1 drops {3}; excl2 raw {2,3} but 3 already gone -> new removal {2}.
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
        # raw set size is the *unique* set (R takes unique() of the id set)
        assert attr.to_dicts() == [{"step": "e", "incl_n": 2, "excl_n_total": 1, "excl_n": 1}]

    def test_out_of_cohort_ids_counted_in_total_not_removed(self) -> None:
        win = _win({"id": [1, 2], "start": [timedelta(0)] * 2, "end": [H] * 2})
        # 99 is not in the cohort: counts toward excl_n_total but removes nothing.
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
