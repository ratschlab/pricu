"""Performance / scaling tests for the windowing primitives (marker: ``perf``).

These tests guard against ``WinTable.expand()`` falling back to a per-row
Python path and against grid joins that multiply rows.

Run explicitly::

    pytest tests/perf -m perf -p no:xdist --no-cov

The absolute time limits are generous and only catch gross regressions; the
real checks are the relative speedup and the row counts.
"""

from __future__ import annotations

import random
import time
from datetime import timedelta

import polars as pl
import pytest

from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data.cohort import expand_to_grid

pytestmark = pytest.mark.perf

H = timedelta(hours=1)
DUR_US = pl.Duration("us")


def _expand_loop(wt: WinTable) -> pl.DataFrame:
    """A plain row-by-row expansion, used as a speed baseline."""
    rows: list[dict] = []
    for row in wt.df.iter_rows(named=True):
        start_time = row[wt.index_var]
        duration = row[wt.dur_var]
        if duration is None:
            continue
        end_time = start_time + duration
        current = start_time
        base = {k: v for k, v in row.items() if k != wt.dur_var}
        while current <= end_time:
            nr = base.copy()
            nr[wt.index_var] = current
            rows.append(nr)
            current += wt.interval
    return pl.DataFrame(rows)


def _big_wintable(n_stays: int, seed: int = 0) -> WinTable:
    rng = random.Random(seed)
    return WinTable(
        pl.DataFrame(
            {
                "sid": list(range(n_stays)),
                "start": [timedelta(0)] * n_stays,
                "dur": [timedelta(hours=rng.randint(1, 48)) for _ in range(n_stays)],
            },
            schema={"sid": pl.Int64, "start": DUR_US, "dur": DUR_US},
        ),
        id_vars=["sid"],
        index_var="start",
        interval=H,
        dur_var="dur",
    )


def test_expand_vectorized_beats_loop() -> None:
    """Vectorized expand() is correct and at least 5x faster than the loop."""
    wt = _big_wintable(20_000)

    t0 = time.perf_counter()
    new = wt.expand().df.sort(["sid", "start"])
    vec_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    old = _expand_loop(wt).sort(["sid", "start"]).select(new.columns)
    loop_time = time.perf_counter() - t0

    assert new.equals(old), "vectorized output diverged from the loop"
    assert vec_time < 3.0, f"vectorized expand too slow: {vec_time:.2f}s"
    assert vec_time < loop_time / 5, (
        f"expected >=5x speedup; vectorized={vec_time:.3f}s loop={loop_time:.3f}s"
    )


def test_expand_large_span_row_count() -> None:
    """A 2-year window per stay expands to the exact row count, fast."""
    n = 200
    wt = WinTable(
        pl.DataFrame(
            {
                "sid": list(range(n)),
                "start": [timedelta(0)] * n,
                "dur": [timedelta(days=730)] * n,
            },
            schema={"sid": pl.Int64, "start": DUR_US, "dur": DUR_US},
        ),
        id_vars=["sid"],
        index_var="start",
        interval=H,
        dur_var="dur",
    )
    t0 = time.perf_counter()
    out = wt.expand()
    elapsed = time.perf_counter() - t0
    assert out.df.height == n * (730 * 24 + 1)
    assert elapsed < 5.0, f"large-span expand too slow: {elapsed:.2f}s"


def test_expand_to_grid_join_does_not_explode() -> None:
    """The grid left-join is 1:<=1 — row count equals the grid size, not N^2.

    Feeds data with duplicate (id, time) keys; after the grid join the output
    must still have exactly one row per grid cell.
    """
    n_stays = 5_000
    steps = 24
    windows = IdTable(
        pl.DataFrame(
            {
                "sid": list(range(n_stays)),
                "start": [timedelta(0)] * n_stays,
                "end": [steps * H] * n_stays,
            },
            schema={"sid": pl.Int64, "start": DUR_US, "end": DUR_US},
        ),
        id_vars=["sid"],
        validate=False,
        _finalize=False,
    )
    # Data with duplicate (sid, time) rows — a naive join could multiply.
    sids = [s for s in range(n_stays) for _ in range(2)]
    raw = TsTable(
        pl.DataFrame(
            {
                "sid": sids,
                "index_var": [timedelta(0)] * len(sids),
                "hr": [60.0] * len(sids),
            },
            schema={"sid": pl.Int64, "index_var": DUR_US, "hr": pl.Float64},
        ),
        id_vars=["sid"],
        index_var="index_var",
        interval=H,
    ).df.unique(subset=["sid", "index_var"])
    data = TsTable(raw, id_vars=["sid"], index_var="index_var", interval=H)

    t0 = time.perf_counter()
    grid = expand_to_grid(data, windows, clip=True)
    elapsed = time.perf_counter() - t0

    assert grid.df.height == n_stays * (steps + 1)
    assert elapsed < 10.0, f"expand_to_grid too slow: {elapsed:.2f}s"
