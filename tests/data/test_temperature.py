"""Temperature: which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta

import pytest

from pricu.data.concepts import load_concept
from tests.data.synthetic import one_stay

H = timedelta(hours=1)


def test_nurse_charted_temperature_on_eicu() -> None:
    env = one_stay(
        "eicu_demo",
        vitalperiodic={"observationoffset": [60], "temperature": [37.0]},
        nursecharting={
            "nursingchartoffset": [120, 180],
            "nursingchartcelltypevalname": ["Temperature (C)", "Temperature (F)"],
            "nursingchartvalue": ["38.0", "102.2"],
        },
    )
    out = load_concept("temp", env).df
    assert out["time"].to_list() == [H, 2 * H, 3 * H]
    assert out["temp"].to_list() == pytest.approx([37.0, 38.0, 39.0])
