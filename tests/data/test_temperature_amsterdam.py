"""Temperature on AmsterdamUMCdb: which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta

from pricu.data.concepts import load_concept
from tests.data.synthetic import one_stay


def test_every_core_or_body_site() -> None:
    # blood, bladder, esophagus, rectal, axillary, oral, ear
    items = [8658, 13952, 16110, 13058, 13060, 13061, 13062]
    env = one_stay(
        "aumc",
        numericitems={
            "measuredat": [3_600_000 * k for k in range(len(items))],
            "itemid": items,
            "value": [37.0] * len(items),
        },
    )
    out = load_concept("temp", env).df
    assert out["time"].to_list() == [timedelta(hours=k) for k in range(len(items))]
