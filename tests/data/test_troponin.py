"""Troponin T: which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta

from pricu.data.concepts import load_concept
from tests.data.synthetic import ADMIT, one_stay

H = timedelta(hours=1)


def test_both_assays_on_hirid() -> None:
    items = [24000806, 24000538]
    env = one_stay(
        "hirid",
        observations={
            "datetime": [ADMIT + H, ADMIT + 2 * H],
            "variableid": items,
            "value": [50.0, 50.0],
        },
        variables={"source_table": ["Observation"] * 2, "id": items, "unit": ["ng/l"] * 2},
    )
    out = load_concept("tnt", env).df
    assert out["time"].to_list() == [H, 2 * H]
    assert out["tnt"].n_unique() == 1
