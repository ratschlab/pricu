"""``weight`` is the mean of the weights recorded in the stay."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from pricu import load_concept
from tests.data.synthetic import synthetic_source

ADMIT = datetime(2150, 1, 1)
DAY = timedelta(days=1)


def test_admission_and_daily_weights_of_mimic_iv() -> None:
    rows = [
        (1, 226512, 0, 80.0),  # the weight at the admission and two daily ones
        (1, 224639, 1, 82.0),
        (1, 224639, 2, 90.0),
        (2, 224639, 1, 60.0),  # daily weights only
    ]
    env = synthetic_source(
        "miiv",
        icustays={
            "subject_id": [1, 2],
            "hadm_id": [1, 2],
            "stay_id": [1, 2],
            "intime": [ADMIT] * 2,
            "outtime": [ADMIT + 5 * DAY] * 2,
        },
        chartevents={
            "stay_id": [r[0] for r in rows],
            "itemid": [r[1] for r in rows],
            "charttime": [ADMIT + r[2] * DAY for r in rows],
            "valuenum": [r[3] for r in rows],
            "valueuom": ["kg"] * len(rows),
        },
    )
    weight = dict(load_concept("weight", env).df.select("stay_id", "weight").iter_rows())
    assert weight == pytest.approx({1: 84.0, 2: 60.0})
