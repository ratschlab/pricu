"""Respiratory rate: which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta

from pricu.data.concepts import load_concept
from tests.data.synthetic import one_stay

H = timedelta(hours=1)


def test_nurse_charted_rate_on_eicu() -> None:
    env = one_stay(
        "eicu_demo",
        vitalperiodic={"observationoffset": [60], "respiration": [16]},
        nursecharting={
            "nursingchartoffset": [120],
            "nursingchartcelltypevalname": ["Respiratory Rate"],
            "nursingchartvalue": ["18"],
        },
    )
    out = load_concept("resp", env).df
    assert out["time"].to_list() == [H, 2 * H]
    assert out["resp"].to_list() == [16.0, 18.0]


def test_rate_from_the_ventilator_on_amsterdam() -> None:
    env = one_stay(
        "aumc",
        numericitems={
            "measuredat": [3_600_000, 7_200_000],
            "itemid": [8874, 8873],
            "value": [16.0, 18.0],
        },
    )
    out = load_concept("resp", env).df
    assert out["time"].to_list() == [H, 2 * H]
    assert out["resp"].to_list() == [16.0, 18.0]
