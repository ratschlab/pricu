"""Rates without a recorded stop time at steps from half an hour to eight hours.

A recorded rate holds until the next record of the same infusion, for six hours at most, and the
last one for one hour. Every step with a record has a value, also where a step is longer than that.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import polars as pl
import pytest

from pricu.data.callbacks.eicu import eicu_rate_units
from pricu.data.callbacks.general import _expand_intervals_df
from pricu.data.callbacks.hirid import hirid_rate
from pricu.data.callbacks.mimic import mimic_rate_cv

Record = tuple[float, float]


def _table(infusions: dict[str, list[Record]], step: float) -> pl.DataFrame:
    """Records as ``(hour, rate)`` per infusion, on the grid of *step* hours as the loader does it."""
    rows = [(name, hour, rate) for name, records in infusions.items() for hour, rate in records]
    return pl.DataFrame(
        {
            "stay": [1] * len(rows),
            "time": [timedelta(hours=hour // step * step) for _, hour, _ in rows],
            "rate": [rate for *_, rate in rows],
            "infusion": [name for name, *_ in rows],
        },
        schema_overrides={"time": pl.Duration("us")},
    )


def _steps(df: pl.DataFrame, col: str = "rate") -> list[tuple[float, float]]:
    return sorted(
        zip((df["time"].dt.total_minutes() / 60).to_list(), df[col].to_list(), strict=True)
    )


ONE = {"a": [(0, 1), (3, 2), (5, 3), (9, 4)]}
LONG_GAP = {"a": [(1, 1), (20, 2)]}
SAME_STEP = {"a": [(0, 1), (0.25, 2), (0.5, 3), (1, 4)]}
TWO = {"a": [(0, 1), (8, 2)], "b": [(0, 10), (2, 20)]}


@pytest.mark.parametrize(
    ("infusions", "step", "want"),
    [
        (ONE, 1, [(0, 1), (1, 1), (2, 1), (3, 2), (4, 2), (5, 3), (6, 3), (7, 3), (8, 3), (9, 4)]),
        (ONE, 2, [(0, 1), (2, 2), (4, 3), (6, 3), (8, 4)]),
        (ONE, 4, [(0, 2), (4, 3), (8, 4)]),
        (ONE, 6, [(0, 3), (6, 4)]),
        (ONE, 8, [(0, 3), (8, 4)]),
        (LONG_GAP, 1, [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (20, 2)]),
        (LONG_GAP, 2, [(0, 1), (2, 1), (4, 1), (20, 2)]),
        (LONG_GAP, 4, [(0, 1), (20, 2)]),
        (LONG_GAP, 6, [(0, 1), (18, 2)]),
        (LONG_GAP, 8, [(0, 1), (16, 2)]),
        (SAME_STEP, 0.5, [(0, 2), (0.5, 3), (1, 4), (1.5, 4)]),
        (SAME_STEP, 1, [(0, 3), (1, 4)]),
        *((SAME_STEP, step, [(0, 4)]) for step in (2, 4, 6, 8)),
        (TWO, 1, [*((h, 1) for h in range(6)), (0, 10), (1, 10), (2, 20), (8, 2)]),
        (TWO, 2, [(0, 1), (2, 1), (4, 1), (8, 2), (0, 10), (2, 20)]),
        (TWO, 4, [(0, 1), (8, 2), (0, 20)]),
        (TWO, 6, [(0, 1), (6, 2), (0, 20)]),
        (TWO, 8, [(0, 1), (8, 2), (0, 20)]),
    ],
)
def test_every_step_with_a_record_has_a_rate(
    infusions: dict[str, list[Record]], step: float, want: list[tuple[float, float]]
) -> None:
    df = _table(infusions, step)
    got = _expand_intervals_df(df, "stay", "time", timedelta(hours=step), ["rate"], "infusion")
    assert _steps(got) == sorted(want)


@pytest.mark.parametrize("step", [1, 2, 4, 6, 8])
def test_callbacks_keep_a_single_record(step: int) -> None:
    df = _table({"a": [(9, 3)]}, step)
    at = 9 // step * step
    every: dict[str, Any] = {"id_var": "stay", "index_var": "time"}
    interval = timedelta(hours=step)

    mimic = mimic_rate_cv(df, val_var="rate", grp_var="infusion", interval=interval, **every)
    assert mimic is not None
    assert _steps(mimic) == [(at, 3)]

    unit = df.with_columns(unit=pl.lit("mcg"), drug=pl.lit("Vasopressin (units/min)"))
    hirid = hirid_rate(
        unit, val_var="rate", unit_var="unit", grp_var="infusion", interval=interval, **every
    )
    assert hirid is not None
    assert _steps(hirid) == [(at, pytest.approx(3 / (60 * step)))]

    eicu = eicu_rate_units(1, 1)(unit, val_var="rate", sub_var="drug", interval=interval, **every)
    assert eicu is not None
    assert _steps(eicu) == [(at, 3)]
