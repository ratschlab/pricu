"""``sofa_cardio`` in stays with and without a weight. Synthetic tables only."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_concept_cfg
from pricu.data.concepts import load_concept
from tests.data.synthetic import synthetic_source

DRUGS = ("dopa", "norepi", "dobu", "epi")
M = timedelta(minutes=1)
ADMIT = datetime(2100, 1, 1)
STAYS = [1, 2, 3, 4]  # female, male, unknown sex, and a female with a weight of 50 kg

# (stay, start and stop in minutes, dose, unit, per kg)
Dose = tuple[int, int, int, float, str, bool]


def _aumc(doses: list[Dose]) -> Any:
    """AmsterdamUMCdb with norepinephrine given as a dose per minute."""
    stay, start, stop, dose, unit, per_kg = (list(c) for c in zip(*doses, strict=True))
    return synthetic_source(
        "aumc",
        admissions={
            "patientid": STAYS,
            "admissionid": STAYS,
            "admittedat": [0] * 4,
            "dischargedat": [86_400_000] * 4,
            "gender": ["Vrouw", "Man", None, "Vrouw"],
            "weightgroup": [None, None, None, "59-"],
        },
        drugitems={
            "admissionid": stay,
            "orderid": list(range(len(doses))),
            "itemid": [7229] * len(doses),
            "start": [60_000 * t for t in start],
            "stop": [60_000 * t for t in stop],
            "dose": dose,
            "doseunit": unit,
            "doserateunit": ["min"] * len(doses),
            "doserateperkg": per_kg,
        },
        numericitems={"admissionid": []},
    )


def _hirid(dose: float, unit: str) -> Any:
    """HiRID with a dose of norepinephrine in each of three hours."""
    n = 3 * len(STAYS)
    return synthetic_source(
        "hirid",
        general={"patientid": STAYS, "admissiontime": [ADMIT] * 4, "sex": ["F", "M", None, "F"]},
        observations={
            "patientid": [4],
            "variableid": [10000400],
            "datetime": [ADMIT],
            "value": [50.0],
        },
        variables={"id": [10000400], "unit": ["kg"]},
        pharma={
            "patientid": [s for s in STAYS for _ in range(3)],
            "pharmaid": [1000462] * n,
            "infusionid": [s for s in STAYS for _ in range(3)],
            "givenat": [ADMIT + 60 * M * h for _ in STAYS for h in range(3)],
            "givendose": [dose] * n,
            "doseunit": [unit] * n,
        },
    )


def _eicu(weights: list[str | None]) -> Any:
    """eICU with norepinephrine in one stay without an admission weight: a rate per hour."""
    n = len(weights)
    return synthetic_source(
        "eicu",
        patient={
            "patientunitstayid": [1],
            "patienthealthsystemstayid": [1],
            "gender": ["Female"],
        },
        infusiondrug={
            "patientunitstayid": [1] * n,
            "infusionoffset": [60 * h for h in range(n)],
            "drugname": ["Norepinephrine (mcg/min)"] * n,
            "drugrate": ["6"] * n,
            "patientweight": weights,
        },
        vitalperiodic={"patientunitstayid": []},
        vitalaperiodic={"patientunitstayid": []},
    )


def _score(env: Any, **kwargs: Any) -> dict[int, int]:
    """Highest score of each stay with a row."""
    out = load_concept("sofa_cardio", env, **kwargs)
    return dict(out.df.group_by(out.id_vars).agg(pl.col("sofa_cardio").max()).iter_rows())


@pytest.mark.parametrize(
    ("dose", "points"),
    [
        (3.6, [3, 3, 3, 3]),
        (6.8, [3, 3, 3, 4]),
        (7.2, [4, 3, 3, 4]),
        (7.7, [4, 3, 4, 4]),
        (8.2, [4, 4, 4, 4]),
    ],
)
def test_assumed_weight_by_sex(dose: float, points: list[int]) -> None:
    env = _aumc([(s, 0, 120, dose, "µg", False) for s in STAYS])
    assert _score(env) == dict(zip(STAYS, points, strict=True))


def test_the_limit_is_that_of_the_rate_per_kg() -> None:
    env = _aumc([(s, 0, 120, 230.0, "µg", False) for s in STAYS])
    assert _score(env) == {2: 4}
    # the same for a rate that is per kg already
    env = _aumc([(s, 0, 120, 3.5, "µg", True) for s in STAYS])
    assert _score(env) == {}


def test_a_rate_per_kg_is_not_divided() -> None:
    env = _aumc([(s, 0, 120, 0.2, "µg", True) for s in STAYS])
    assert _score(env) == dict.fromkeys(STAYS, 4)


@pytest.mark.parametrize(("per_kg", "absolute"), [(0.05, 14.0), (0.2, 3.5)])
def test_rates_per_kg_and_absolute_in_one_hour(per_kg: float, absolute: float) -> None:
    env = _aumc([(1, 0, 90, per_kg, "µg", True), (1, 30, 120, absolute, "µg", False)])
    assert _score(env) == {1: 4}


@pytest.mark.parametrize(("dose", "unit"), [(7.2 * 60, "µg"), (7.2 * 60 / 1000, "mg")])
def test_units_of_hirid(dose: float, unit: str) -> None:
    df = load_concept("_norepi_rate", _hirid(dose, unit)).df
    rates = dict(df.select("patientid", "_norepi_rate").iter_rows())
    assert rates == pytest.approx(
        {s: 7.2 / kg for s, kg in zip(STAYS, (70, 80, 75, 50), strict=True)}
    )


def test_the_weight_recorded_with_an_infusion_counts_for_the_stay() -> None:
    env = _eicu(["50", None, None])
    out = load_concept("sofa_cardio", env).df
    assert set(out["sofa_cardio"]) == {4}
    part, rate = (load_concept(c, env).df for c in ("_norepi_rate", "norepi_rate"))
    assert part["_norepi_rate"].to_list() == pytest.approx([6 / 50] * 3)
    # the published rate uses the weight only where it is recorded
    assert rate["norepi_rate"].to_list() == pytest.approx([6 / 50])
    assert set(load_concept("sofa_cardio", _eicu([None] * 3)).df["sofa_cardio"]) == {3}


@pytest.mark.parametrize("aggregate", ["mean", "max", False])
def test_other_aggregations(aggregate: str | bool) -> None:
    env = _aumc([(s, 0, 120, 7.2, "µg", False) for s in STAYS])
    assert _score(env, aggregate=aggregate) == {1: 4, 2: 3, 3: 3, 4: 4}


@pytest.mark.parametrize("hours", [4, 8, 24])
def test_steps_of_more_than_an_hour(hours: int) -> None:
    env = _hirid(7.2 * 60, "µg")
    points = _score(env)
    assert max(points.values()) == 4
    assert _score(env, interval=timedelta(hours=hours)) == points


def test_the_rates_stay_missing_without_a_weight() -> None:
    env = _aumc([(s, 0, 120, 7.2, "µg", False) for s in STAYS])
    rate, part = (load_concept(c, env).df for c in ("norepi_rate", "_norepi_rate"))
    assert set(rate["admissionid"]) == {4}
    assert set(part["admissionid"]) == set(STAYS)
    known = part.filter(part["admissionid"] == 4).rename({"_norepi_rate": "norepi_rate"})
    assert rate.equals(known)


def test_parts_are_the_rates() -> None:
    """The same items, unit and limits; only the weight can be assumed."""
    kg_rate = "mimic_kg_rate"
    for drug in DRUGS:
        part, rate = (load_concept_cfg(f"{x}{drug}_rate") for x in ("_", ""))
        assert (part.min, part.max, part.unit) == (rate.min, rate.max, rate.unit)
        assert part.sources is not None and rate.sources is not None
        assert part.sources.keys() == rate.sources.keys()
        for source, items in rate.sources.items():
            assert len(items) == len(part.sources[source])
            for item, own in zip(items, part.sources[source], strict=True):
                callback = item.callback or ""
                if not source.startswith("mi"):
                    callback = f"with_assumed_weight({callback})"
                else:  # most rates of MIMIC are per kg
                    callback = callback.replace(kg_rate, f"with_assumed_weight({kg_rate})")
                assert own == item.model_copy(update={"callback": callback})
        gated = load_concept_cfg(f"_{drug}60")
        assert gated.concepts == [f"_{drug}_rate", f"{drug}_dur"]
        assert gated.callback == load_concept_cfg(f"{drug}60").callback == "vaso60"
