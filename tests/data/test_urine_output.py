"""Urine output: which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta

import pytest

from pricu.data.concepts import load_concept
from tests.data.synthetic import ADMIT, one_stay

H = timedelta(hours=1)


def test_every_way_of_urine_output_on_amsterdam() -> None:
    # catheter, suprapubic catheter, spontaneous, incontinence, UrineUP
    items = [8794, 8796, 8798, 8800, 8803]
    env = one_stay(
        "aumc",
        numericitems={
            "measuredat": [3_600_000 * (k + 1) for k in range(5)] + [18_000_000],
            "itemid": [*items, 8794],
            "value": [100.0] * 6,
        },
    )
    out = load_concept("urine", env).df
    assert out["time"].to_list() == [k * H for k in range(1, 6)]
    # amounts of one time step add up
    assert out["urine"].to_list() == [100.0] * 4 + [200.0]


@pytest.mark.parametrize("source", ["mimic_demo", "miiv_demo"])
def test_residual_of_tube_feeding_is_no_urine_on_mimic(source: str) -> None:
    env = one_stay(
        source,
        outputevents={
            "charttime": [ADMIT + H, ADMIT + 2 * H],
            "itemid": [226559, 227510],
            "value": [100.0, 60.0],
        },
    )
    out = load_concept("urine", env).df
    assert out["time"].to_list() == [H]
    assert out["urine"].to_list() == [100.0]
