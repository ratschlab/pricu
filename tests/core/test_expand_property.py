"""Tests for the vectorized ``WinTable.expand()``.

``WinTable.expand()`` uses Polars ``int_ranges`` + ``explode`` instead of a
per-row Python loop. This module checks it via:

* explicit golden cases (the canonical / edge behaviors),
* a differential test against a plain row-by-row loop, and
* metamorphic invariants that hold regardless of implementation.

On two adversarial inputs the vectorized version deliberately differs from the
loop: it drops rows with a null ``index_var`` (the loop crashes) and clamps a
negative end like ricu does. Dedicated tests cover both.
"""

from __future__ import annotations

import random
from datetime import timedelta

import polars as pl
import pytest

from pricu.core.tables import TsTable, WinTable

H = timedelta(hours=1)
MIN15 = timedelta(minutes=15)
DUR_US = pl.Duration("us")


# ---------------------------------------------------------------------------
# Oracle: a plain row-by-row loop. Keep it simple; do not optimize.
# ---------------------------------------------------------------------------
def _oracle_expand(wt: WinTable) -> pl.DataFrame:
    """Row-by-row ``WinTable.expand()``, returning a frame.

    It crashes on a null ``index_var`` and does not clamp a negative end, so
    the differential test only feeds it non-null, non-negative-end inputs.
    """
    rows: list[dict] = []
    for row in wt.df.iter_rows(named=True):
        start_time = row[wt.index_var]
        duration = row[wt.dur_var]
        if duration is None:
            continue
        end_time = start_time + duration
        current = start_time
        base_row = {k: v for k, v in row.items() if k != wt.dur_var}
        while current <= end_time:
            new_row = base_row.copy()
            new_row[wt.index_var] = current
            rows.append(new_row)
            current += wt.interval
    return pl.DataFrame(rows)


def _win(
    rows: list[tuple],
    *,
    interval: timedelta = H,
    cols: tuple[str, ...] = ("pid", "start", "dur"),
    units: dict[str, str] | None = None,
) -> WinTable:
    """Build a WinTable from (pid, start, dur[, payload...]) tuples."""
    schema: dict[str, pl.DataType] = {"pid": pl.Int64(), "start": DUR_US, "dur": DUR_US}
    for c in cols[3:]:
        schema[c] = pl.Float64()
    data = {c: [r[i] for r in rows] for i, c in enumerate(cols)}
    return WinTable(
        pl.DataFrame(data, schema={c: schema[c] for c in cols}),
        id_vars=["pid"],
        index_var="start",
        interval=interval,
        dur_var="dur",
        units=units,
        validate=False,
    )


# ---------------------------------------------------------------------------
# A.1 — core semantics
# ---------------------------------------------------------------------------
class TestExpandSemantics:
    def test_canonical_single_window(self) -> None:
        """1 stay, dur=3h, iv=1h -> 4 rows at 0/1/2/3h; dur dropped; TsTable."""
        out = _win([(1, timedelta(0), 3 * H)]).expand()
        assert isinstance(out, TsTable) and not isinstance(out, WinTable)
        assert "dur" not in out.df.columns
        assert out.df["start"].to_list() == [i * H for i in range(4)]

    def test_endpoint_inclusive(self) -> None:
        """The grid includes index+dur (R seq() includes max)."""
        out = _win([(1, timedelta(0), 2 * H)]).expand()
        assert out.df["start"].to_list() == [timedelta(0), H, 2 * H]

    def test_non_divisible_duration_floors(self) -> None:
        """dur=2.5h, iv=1h -> {0,1,2} (last step <= end, no overshoot)."""
        out = _win([(1, timedelta(0), timedelta(hours=2, minutes=30))]).expand()
        assert out.df["start"].to_list() == [timedelta(0), H, 2 * H]

    def test_zero_duration_single_step(self) -> None:
        """dur=0 -> exactly one row at the start."""
        out = _win([(1, 5 * H, timedelta(0))]).expand()
        assert out.df.height == 1
        assert out.df["start"].to_list() == [5 * H]

    def test_dur_equals_interval(self) -> None:
        out = _win([(1, timedelta(0), H)]).expand()
        assert out.df["start"].to_list() == [timedelta(0), H]

    def test_multi_window_distinct_lengths(self) -> None:
        """Per-row expansion: 3h->4, 0h->1, 1h->2 = 7 rows total."""
        out = _win([(1, timedelta(0), 3 * H), (2, 2 * H, timedelta(0)), (3, H, H)]).expand()
        assert out.df.height == 7
        by_pid = dict(out.df.group_by("pid").len().iter_rows())
        assert by_pid == {1: 4, 2: 1, 3: 2}

    def test_minute_interval(self) -> None:
        out = _win([(1, timedelta(0), H)], interval=MIN15).expand()
        assert out.df["start"].to_list() == [i * MIN15 for i in range(5)]

    def test_payload_replicated(self) -> None:
        """A data column's value is repeated across the window's steps."""
        out = _win(
            [(1, timedelta(0), 2 * H, 9.0), (2, timedelta(0), H, 4.0)],
            cols=("pid", "start", "dur", "rate"),
        ).expand()
        assert out.df.filter(pl.col("pid") == 1)["rate"].to_list() == [9.0, 9.0, 9.0]
        assert out.df.filter(pl.col("pid") == 2)["rate"].to_list() == [4.0, 4.0]


# ---------------------------------------------------------------------------
# B.1 — adversarial edges
# ---------------------------------------------------------------------------
class TestExpandEdgeCases:
    def test_start_after_end_dropped(self) -> None:
        """dur < 0 => end < start => the window contributes 0 rows."""
        out = _win([(1, 10 * H, -3 * H)]).expand()
        assert out.df.height == 0

    def test_negative_end_clamped_to_zero(self) -> None:
        """start=-5h, dur=2h => raw end -3h clamped to 0 => grid -5h..0h."""
        out = _win([(1, -5 * H, 2 * H)]).expand()
        assert out.df["start"].to_list() == [i * H for i in range(-5, 1)]

    def test_null_duration_row_dropped(self) -> None:
        out = _win([(1, timedelta(0), None), (2, timedelta(0), H)]).expand()
        assert out.df["pid"].to_list() == [2, 2]

    def test_null_index_row_dropped(self) -> None:
        """Null index_var rows are dropped (the oracle loop would crash on them)."""
        out = _win([(1, None, 2 * H), (2, timedelta(0), H)]).expand()
        assert out.df["pid"].unique().to_list() == [2]

    def test_empty_wintable(self) -> None:
        """Empty input -> empty TsTable with the right schema, dur dropped."""
        out = _win([]).expand()
        assert out.df.height == 0
        assert set(out.df.columns) == {"pid", "start"}
        assert isinstance(out, TsTable)

    def test_mixed_valid_and_invalid_rows(self) -> None:
        out = _win(
            [
                (1, timedelta(0), 2 * H),  # valid -> 3 rows
                (2, timedelta(0), None),  # null dur -> dropped
                (3, 5 * H, -H),  # start>end -> dropped
            ]
        ).expand()
        assert out.df["pid"].unique().to_list() == [1]
        assert out.df.height == 3

    def test_huge_span(self) -> None:
        """A multi-year window expands without a cap (caller bounds it)."""
        out = _win([(1, timedelta(0), timedelta(days=730))]).expand()
        assert out.df.height == 730 * 24 + 1


# ---------------------------------------------------------------------------
# Metadata preservation
# ---------------------------------------------------------------------------
class TestExpandPreservation:
    def test_units_preserved(self) -> None:
        out = _win(
            [(1, timedelta(0), H, 1.0)],
            cols=("pid", "start", "dur", "rate"),
            units={"rate": "mcg/kg/min"},
        ).expand()
        assert out.units == {"rate": "mcg/kg/min"}

    def test_interval_and_index_preserved(self) -> None:
        out = _win([(1, timedelta(0), H)], interval=MIN15).expand()
        assert out.interval == MIN15
        assert out.index_var == "start"

    def test_multi_id_vars(self) -> None:
        df = pl.DataFrame(
            {
                "src": ["a", "b"],
                "pid": [1, 2],
                "start": [timedelta(0), timedelta(0)],
                "dur": [H, H],
            },
            schema={"src": pl.String, "pid": pl.Int64, "start": DUR_US, "dur": DUR_US},
        )
        wt = WinTable(df, id_vars=["src", "pid"], index_var="start", interval=H, dur_var="dur")
        out = wt.expand()
        assert out.df.filter(pl.col("pid") == 1)["src"].to_list() == ["a", "a"]


# ---------------------------------------------------------------------------
# Differential: vectorized output == oracle loop, over a randomized corpus.
# Restricted to non-null, non-negative-end windows (the loop's valid domain);
# the two intentional differences are covered above.
# ---------------------------------------------------------------------------
class TestExpandDifferential:
    @pytest.mark.parametrize("seed", range(25))
    def test_matches_old_loop(self, seed: int) -> None:
        rng = random.Random(seed)
        n = rng.randint(0, 40)
        interval = rng.choice([H, MIN15])
        rows = [
            (
                rng.randint(1, 5),
                timedelta(hours=rng.randint(0, 200)),
                timedelta(hours=rng.randint(0, 72)),
            )
            for _ in range(n)
        ]
        wt = _win(rows, interval=interval)
        new = wt.expand().df.sort(["pid", "start"])
        old = _oracle_expand(wt)
        if old.height == 0:
            assert new.height == 0
            return
        old = old.sort(["pid", "start"]).select(new.columns)
        assert new.equals(old), f"seed={seed}"


# ---------------------------------------------------------------------------
# Metamorphic invariants (hold regardless of implementation)
# ---------------------------------------------------------------------------
class TestExpandMetamorphic:
    @pytest.mark.parametrize("seed", range(20))
    def test_row_count_formula(self, seed: int) -> None:
        """Total rows == sum of floor(dur/iv)+1 over valid windows."""
        rng = random.Random(seed + 100)
        rows = [
            (rng.randint(1, 4), timedelta(0), timedelta(hours=rng.randint(0, 50)))
            for _ in range(rng.randint(0, 30))
        ]
        wt = _win(rows)
        expected = sum(int(d.total_seconds() // 3600) + 1 for _, _, d in rows)
        assert wt.expand().df.height == expected

    @pytest.mark.parametrize("seed", range(20))
    def test_grid_is_gap_free_arithmetic(self, seed: int) -> None:
        """Within each window the index steps by exactly `interval`."""
        rng = random.Random(seed + 200)
        rows = [
            (i, timedelta(hours=rng.randint(0, 20)), timedelta(hours=rng.randint(0, 30)))
            for i in range(rng.randint(1, 8))
        ]
        out = _win(rows).expand()
        for pid in out.df["pid"].unique():
            ts = out.df.filter(pl.col("pid") == pid)["start"].sort()
            diffs = ts.diff().drop_nulls()
            assert all(d == H for d in diffs)

    @pytest.mark.parametrize("seed", range(15))
    def test_split_invariance(self, seed: int) -> None:
        """expand(concat(a,b)) == concat(expand(a), expand(b)) — row-local."""
        rng = random.Random(seed + 300)
        make = lambda: [  # noqa: E731
            (rng.randint(1, 5), timedelta(0), timedelta(hours=rng.randint(0, 20)))
            for _ in range(rng.randint(0, 15))
        ]
        rows_a, rows_b = make(), make()
        whole = _win(rows_a + rows_b).expand().df.sort(["pid", "start"])
        parts = pl.concat([_win(rows_a).expand().df, _win(rows_b).expand().df]).sort(
            ["pid", "start"]
        )
        assert whole.equals(parts)

    def test_schema_drops_dur_keeps_rest(self) -> None:
        out = _win([(1, timedelta(0), H, 1.0)], cols=("pid", "start", "dur", "rate")).expand()
        assert set(out.df.columns) == {"pid", "start", "rate"}
