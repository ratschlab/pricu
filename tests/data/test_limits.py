"""Limits of the concepts: which values are left out. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from pricu.data.concepts import load_concept
from tests.data.synthetic import ADMIT, one_stay

H = timedelta(hours=1)
LAB = ("miiv_demo", "labevents")


@pytest.mark.parametrize(
    ("concept", "table", "item", "low", "high"),
    [
        ("alp", LAB, 50863, 0, 4_000),
        ("alt", LAB, 50861, 0, 50_000),
        ("ast", LAB, 50878, 0, 50_000),
        ("bnd", LAB, 51144, 0, 100),
        ("ck", LAB, 50910, 0, 1_000_000),
        ("crp", LAB, 50889, 0, 2_000),
        ("hbco", ("aumc", "numericitems"), 11690, 0, 100),
        ("hct", LAB, 51221, 10, 80),
        ("inr_pt", LAB, 51237, 0, 50),
        ("na", LAB, 50983, 90, 200),
        ("po2", LAB, 50821, 30, 600),
        ("pt", LAB, 51274, 0, 250),
        ("temp", ("miiv_demo", "chartevents"), 223762, 28, 44),
        ("tnt", LAB, 51003, 0, 100),
        ("tri", LAB, 51002, 0, 500),
        ("urine", ("miiv_demo", "outputevents"), 226559, 0, 7_000),
    ],
)
def test_values_outside_the_limits_are_left_out(
    concept: str, table: tuple[str, str], item: int, low: float, high: float
) -> None:
    values = [low - 0.01, float(low), float(high), high + 0.01]
    source, name = table
    rows: dict[str, list[Any]] = {"itemid": [item] * 4}
    if source == "aumc":
        rows |= {"measuredat": [3_600_000 * k for k in range(1, 5)], "value": values}
    else:
        column = "value" if name == "outputevents" else "valuenum"
        rows |= {"charttime": [ADMIT + k * H for k in range(1, 5)], column: values}
    out = load_concept(concept, one_stay(source, **{name: rows})).df
    assert out[concept].to_list() == values[1:3]


@pytest.mark.parametrize(
    ("height", "kept"), [(9.99, False), (10.0, True), (250.0, True), (250.01, False)]
)
def test_limits_of_the_height(height: float, kept: bool) -> None:
    rows: dict[str, list[Any]] = {
        "datetime": [ADMIT + H],
        "variableid": [10000450],
        "value": [height],
    }
    unit: dict[str, list[Any]] = {
        "source_table": ["Observation"],
        "id": [10000450],
        "unit": ["cm"],
    }
    env = one_stay("hirid", observations=rows, variables=unit)
    assert load_concept("height", env).df["height"].to_list() == [height] * kept
