"""The lower median, and the scores that use it. Synthetic tables only."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_concept_dict
from pricu.data.concepts import _ALL_AGG_FUNCTIONS, _build_agg_expr, load_concept
from tests.data.synthetic import synthetic_source

ADMIT = datetime(2150, 1, 1)
H = timedelta(hours=1)
ITEMS = {"egcs": 220739, "mgcs": 223901, "vgcs": 223900, "rass": 228096}


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([3.0, 4.0], 3.0),
        ([4.0, 3.0], 3.0),
        ([-1.0, -4.0], -4.0),
        ([1.0, 5.0, 3.0, 5.0], 3.0),
        ([5.0, 1.0, 4.0], 4.0),
        ([None, 4.0, 2.0], 2.0),
        ([2.0], 2.0),
        ([None, None], None),
    ],
)
def test_median_low_is_one_of_the_values(
    values: list[float | None], expected: float | None
) -> None:
    df = pl.DataFrame(
        {"id": [1] * len(values), "val": values}, schema_overrides={"val": pl.Float64}
    )
    assert df.group_by("id").agg(_build_agg_expr("val", "median_low"))["val"].to_list() == [
        expected
    ]


@pytest.mark.parametrize(
    ("values", "expected"),
    [([True, False], False), ([True, False, True], True), (["b", None, "a"], "a"), ([2, 1], 1)],
)
def test_median_low_of_other_types(values: list[Any], expected: object) -> None:
    df = pl.DataFrame({"id": [1] * len(values), "val": values})
    assert df.group_by("id").agg(_build_agg_expr("val", "median_low"))["val"].to_list() == [
        expected
    ]


def _names(aggregate: Any) -> set[str]:
    if isinstance(aggregate, list):
        return set().union(*map(_names, aggregate))
    return {aggregate} if isinstance(aggregate, str) else set()


def test_aggregates_of_the_dictionary() -> None:
    concepts = load_concept_dict()
    assert all(_names(c.aggregate) <= _ALL_AGG_FUNCTIONS for c in concepts.values())
    scores = {name for name, c in concepts.items() if c.aggregate == "median_low"}
    assert scores == {"egcs", "mgcs", "vgcs", "tgcs", "rass"}


def _stay(tube: bool = False, /, **values: list[float]) -> Any:
    """A MIMIC-IV stay with the values of each score in its first hour, with a tube on request."""
    ids: dict[str, list[Any]] = {"subject_id": [1], "hadm_id": [1], "stay_id": [1]}
    rows = [(ITEMS[name], v) for name, vals in values.items() for v in vals]
    return synthetic_source(
        "miiv_demo",
        admissions={
            "subject_id": [1],
            "hadm_id": [1],
            "admittime": [ADMIT],
            "dischtime": [ADMIT + 99 * H],
        },
        icustays={**ids, "intime": [ADMIT], "outtime": [ADMIT + 90 * H]},
        patients={"subject_id": [1]},
        chartevents={
            **{k: v * len(rows) for k, v in ids.items()},
            "charttime": [ADMIT + n * timedelta(minutes=5) for n in range(len(rows))],
            "itemid": [item for item, _ in rows],
            "valuenum": [v for _, v in rows],
            "value": ["No Response-ETT" if tube else None] * len(rows),
        },
    )


@pytest.mark.parametrize(
    ("concept", "values", "low", "median"),
    [("egcs", [4, 3], 3, 3.5), ("rass", [-1, -4], -4, -2.5), ("rass", [2, -4, 1, 1], 1, 1)],
)
def test_a_score_is_one_of_the_recorded_values(
    concept: str, values: list[float], low: float, median: float
) -> None:
    env = _stay(**{concept: values})
    assert load_concept(concept, env, interval=H).df[concept].to_list() == [low]
    named = load_concept(concept, env, interval=H, aggregate="median")
    assert named.df[concept].to_list() == [median]


@pytest.mark.parametrize("aggregate", [None, "median_low"])
def test_gcs_with_a_tube_is_15(aggregate: str | None) -> None:
    env = _stay(True, egcs=[2, 3], mgcs=[5], vgcs=[1, 1])
    assert load_concept("gcs", env, interval=H, aggregate=aggregate).df["gcs"].to_list() == [15]


def test_gcs_adds_the_lowest_components() -> None:
    env = _stay(egcs=[4, 3, 2], mgcs=[6, 5], vgcs=[5])
    assert load_concept("gcs", env, interval=H).df["gcs"].to_list() == [2 + 5 + 5]
