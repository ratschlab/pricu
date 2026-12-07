"""``vaso60`` returns an empty result at the caller's interval, not the sub-concepts'.

The ``*60`` concepts load their ``*_rate`` / ``*_dur`` sub-concepts at their own
interval (1 min) and ``vaso60`` gets the caller's interval (e.g. 1 h). Every empty
result must carry the caller's interval, like the non-empty path does: an empty
table at 1 min would make ``extract_ts`` build a much larger, all-null 1 min grid
instead of the requested 1 h one.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl
import pytest

from pricu.core.tables import IdTable, TsTable
from pricu.data.callbacks import concept_callbacks as cc

M = timedelta(minutes=1)
H = timedelta(hours=1)
US_PER_MIN = 60_000_000


def _subs(
    rate_rows: list[tuple[int, int, float]], dur_rows: list[tuple[int, int, float]]
) -> dict[str, IdTable | TsTable]:
    def frame(rows: list, col: str, dtype: type[pl.DataType]) -> pl.DataFrame:
        return pl.DataFrame(
            rows, schema={"icustay_id": pl.Int64, "t": pl.Int64, col: dtype}, orient="row"
        ).with_columns((pl.col("t") * US_PER_MIN).cast(pl.Duration("us")))

    rate = frame(rate_rows, "epi_rate", pl.Float64)
    dur = frame(dur_rows, "epi_dur", pl.Float64)  # minutes, as the concept pipeline gives
    return {
        "epi_rate": TsTable(rate, id_vars=["icustay_id"], index_var="t", interval=M),
        "epi_dur": TsTable(dur, id_vars=["icustay_id"], index_var="t", interval=M),
    }


@pytest.mark.parametrize(
    ("case", "rate_rows", "dur_rows"),
    [
        # no duration > 0
        ("no_positive_duration", [(1, 0, 0.1), (1, 30, 0.2)], [(1, 0, 0.0)]),
        # positive durations, but no merged episode reaches 1 h
        ("no_episode_ge_1h", [(1, 0, 0.1)], [(1, 0, 20.0), (1, 200, 30.0)]),
        # a >= 1 h episode exists, but no rate row falls inside it
        ("no_rate_in_episode", [(1, 500, 0.1)], [(1, 0, 90.0)]),
    ],
)
def test_empty_result_keeps_caller_interval(case: str, rate_rows: list, dur_rows: list) -> None:
    out = cc.vaso60(_subs(rate_rows, dur_rows), interval=H, max_gap=5 * M)
    assert isinstance(out, TsTable), case
    assert out.df.height == 0, case
    assert out.interval == H, case
    assert out.df.columns == ["icustay_id", "t", "epi60"], case
    assert out.df.schema["epi60"] == pl.Float64, case


def test_empty_inputs_keep_caller_interval() -> None:
    """The early branch (an empty sub-concept) also returns the caller's interval."""
    out = cc.vaso60(_subs([], []), interval=H, max_gap=5 * M)
    assert isinstance(out, TsTable)
    assert out.df.height == 0
    assert out.interval == H


def test_non_empty_result_at_caller_interval() -> None:
    """Control: the non-empty path ends at the caller's interval."""
    out = cc.vaso60(_subs([(1, 10, 0.1), (1, 40, 0.2)], [(1, 0, 90.0)]), interval=H)
    assert out.df.height > 0
    assert out.interval == H
