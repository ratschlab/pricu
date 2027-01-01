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


@pytest.mark.parametrize("source", ["mimic", "mimic_demo"])
def test_weights_of_newborns_on_mimic_iii(source: str) -> None:
    rows = [
        (1, 3580, 0.5, "kg"),
        (2, 3693, 2.5, "gms"),  # in kg, whatever the label
        (3, 3723, 2.5, "kg"),  # the weight at birth, not in the stay
        (4, 3580, 0.29, "kg"),
        (4, 3693, 0.3, "gms"),
        # stay 5 has none, which stays so
    ]
    stays = [1, 2, 3, 4, 5]
    env = synthetic_source(
        source,
        patients={
            "subject_id": stays,
            "gender": ["F"] * 5,
            "dob": [ADMIT - DAY] * 5,
            "dod": [ADMIT + 365 * DAY] * 5,
        },
        admissions={
            "subject_id": stays,
            "hadm_id": stays,
            "admittime": [ADMIT] * 5,
            "dischtime": [ADMIT + 5 * DAY] * 5,
        },
        icustays={
            "subject_id": stays,
            "hadm_id": stays,
            "icustay_id": stays,
            "intime": [ADMIT] * 5,
            "outtime": [ADMIT + 5 * DAY] * 5,
        },
        chartevents={
            "subject_id": [r[0] for r in rows],
            "hadm_id": [r[0] for r in rows],
            "icustay_id": [r[0] for r in rows],
            "itemid": [r[1] for r in rows],
            "charttime": [ADMIT + DAY] * len(rows),
            "valuenum": [r[2] for r in rows],
            "valueuom": [r[3] for r in rows],
        },
    )
    weight = dict(load_concept("weight", env).df.select("icustay_id", "weight").iter_rows())
    assert weight == pytest.approx({1: 0.5, 2: 2.5, 4: 0.3})
