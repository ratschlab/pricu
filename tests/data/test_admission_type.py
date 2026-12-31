"""Type of the admission: which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta

import pytest

from pricu.data.concepts import load_concept
from tests.data.synthetic import ADMIT, one_stay


@pytest.mark.parametrize(
    ("item", "group", "kind"),
    [
        (9990002, 98, "med"),
        (9990002, 107, "surg"),
        (9990004, 190, "med"),
        (9990004, 199, "surg"),
        (9990004, 999, "other"),
    ],
)
def test_apache_group_on_hirid(item: int, group: int, kind: str) -> None:
    env = one_stay(
        "hirid",
        observations={
            "datetime": [ADMIT + timedelta(hours=1)],
            "variableid": [item],
            "value": [float(group)],
        },
        variables={"source_table": ["Observation"], "id": [item], "unit": [None]},
    )
    assert load_concept("adm", env).df["adm"].to_list() == [kind]
