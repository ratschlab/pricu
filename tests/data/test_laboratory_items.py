"""Laboratory values: which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from pricu.data.concepts import load_concept
from tests.data.synthetic import ADMIT, one_stay

H = timedelta(hours=1)


@pytest.mark.parametrize(
    ("concept", "items"),
    [("alb", (50862, 53085)), ("alp", (50863, 53086)), ("bili", (50885, 53089))],
)
def test_both_items_of_the_same_name_on_mimic_iv(concept: str, items: tuple[int, int]) -> None:
    times = [ADMIT + H, ADMIT + 2 * H]
    rows: dict[str, list[Any]] = {"charttime": times, "itemid": list(items), "valuenum": [3.0, 3.0]}
    env = one_stay("miiv_demo", labevents=rows)
    out = load_concept(concept, env).df
    assert out["time"].to_list() == [H, 2 * H]
