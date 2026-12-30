"""eICU names an infusion of norepinephrine by the drug or by its brand."""

from __future__ import annotations

import pytest

from pricu import load_concept
from tests.data.synthetic import synthetic_source

UNITS = ("mcg/min", "ml/hr", "mg/hr", "mcg/kg/min")
OTHER_TABLES = ("vitalperiodic", "vitalaperiodic", "admissiondrug", "medication")


@pytest.mark.parametrize(
    "concept", ["norepi", "norepi_rate", "norepi_dur", "norepi60", "norepi_ind", "sofa_cardio"]
)
def test_the_brand_name_gives_the_same_values(concept: str) -> None:
    n = 4  # records per infusion, one stay for each unit
    stays = [stay for stay in range(1, len(UNITS) + 1) for _ in range(n)]

    def load(drug: str) -> list[tuple[object, ...]]:
        env = synthetic_source(
            "eicu",
            patient={
                "patientunitstayid": [1, 2, 3, 4],
                "gender": ["Male"] * 4,
                "admissionweight": [80.0] * 4,
                "unitdischargeoffset": [2 * 1440] * 4,
            },
            infusiondrug={
                "patientunitstayid": stays,
                "infusionoffset": [60 * h for h in range(n)] * len(UNITS),
                "drugname": [f"{drug} ({UNITS[stay - 1]})" for stay in stays],
                "drugrate": ["0.5"] * len(stays),
            },
            **{t: {"patientunitstayid": []} for t in OTHER_TABLES},
        )
        return load_concept(concept, env).df.rows()

    values = load("Norepinephrine")
    assert {row[0] for row in values} == {1, 2, 3, 4}
    assert load("Levophed") == values
