"""Indicator concepts: their type, and which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

from pricu.config.loader import load_concept_dict
from pricu.data.concepts import load_concept
from tests.data.synthetic import synthetic_source

ADMIT = datetime(2150, 1, 1)
H = timedelta(hours=1)


def _true_hours(concept: str, env: Any) -> list[int]:
    tbl = load_concept(concept, env, interval=H)
    assert tbl.df[concept].all()
    return sorted(int(t / H) for t in tbl.df[tbl.index_var])


def test_every_indicator_is_logical() -> None:
    concepts = load_concept_dict()
    number = [
        name
        for name, cfg in concepts.items()
        if name.endswith("_ind") and not cfg.is_recursive and cfg.class_ != "lgl_cncpt"
    ]
    assert not number


def _mimic(source: str, **tables: dict[str, list[Any]]) -> Any:
    """A MIMIC source with one stay. The other tables of the indicators are empty."""
    stay = "icustay_id" if source == "mimic_demo" else "stay_id"
    ids: dict[str, list[Any]] = {"subject_id": [1], "hadm_id": [1], stay: [1]}
    n = {name: len(next(iter(cols.values()))) for name, cols in tables.items()}
    filled = {
        name: {**{k: v * n[name] for k, v in ids.items()}, **cols} for name, cols in tables.items()
    }
    for name in ("inputevents_cv", "inputevents_mv", "inputevents", "chartevents"):
        filled.setdefault(name, {k: [] for k in ids})
    return synthetic_source(
        source,
        admissions={
            "subject_id": [1],
            "hadm_id": [1],
            "admittime": [ADMIT],
            "dischtime": [ADMIT + 99 * H],
        },
        icustays={**ids, "intime": [ADMIT], "outtime": [ADMIT + 90 * H]},
        patients={"subject_id": [1]},
        **filled,
    )


@pytest.mark.parametrize("concept", ["loop_diur", "loop_diur_ind"])
@pytest.mark.parametrize(
    ("source", "table"), [("mimic_demo", "inputevents_mv"), ("miiv_demo", "inputevents")]
)
def test_dose_without_a_rate_counts_as_loop_diuretic(concept: str, source: str, table: str) -> None:
    dose: dict[str, list[Any]] = {
        "starttime": [ADMIT + 2 * H],
        "endtime": [ADMIT + 2 * H + timedelta(minutes=1)],
        "itemid": [221794],
        "amount": [20.0],
        "amountuom": ["mg"],
    }
    tbl = load_concept(concept, _mimic(source, **{table: dose}), interval=H)
    assert tbl.df[tbl.index_var].to_list() == [2 * H]


@pytest.mark.parametrize(
    ("concept", "item"), [("inf_rbc_ind", 225168), ("plat_ind", 225170), ("ffp_ind", 220970)]
)
@pytest.mark.parametrize(
    ("source", "table"), [("mimic_demo", "inputevents_mv"), ("miiv_demo", "inputevents")]
)
def test_blood_product_counts_until_the_end_of_its_record(
    concept: str, item: int, source: str, table: str
) -> None:
    # The amounts of the first four differ, the ends of the others: before the start, equal, missing.
    ends: list[float | None] = [4.5, 11, 21, 31, 38, 50, None]
    records: dict[str, list[Any]] = {
        "starttime": [ADMIT + h * H for h in (2, 10, 20, 30, 40, 50, 60)],
        "endtime": [None if h is None else ADMIT + h * H for h in ends],
        "itemid": [item] * 7,
        "amount": [300.0, 0.0, None, -5.0, 300.0, 300.0, 300.0],
    }
    env = _mimic(source, **{table: records})
    assert _true_hours(concept, env) == [2, 3, 4, 50, 60]
    half = load_concept(concept, env, interval=H / 2)
    assert half.df[half.index_var].to_list()[:6] == [n * H / 2 for n in (4, 5, 6, 7, 8, 9)]


@pytest.mark.parametrize(
    ("source", "table"), [("mimic_demo", "inputevents_mv"), ("miiv_demo", "inputevents")]
)
def test_cryoprecipitate_is_no_plasma(source: str, table: str) -> None:
    records: dict[str, list[Any]] = {
        "starttime": [ADMIT + h * H for h in (2, 10, 20)],
        "endtime": [ADMIT + h * H for h in (2.5, 10.5, 20.5)],
        "itemid": [225171, 226371, 220970],
        "amount": [100.0] * 3,
    }
    assert _true_hours("ffp_ind", _mimic(source, **{table: records})) == [20]


@pytest.mark.parametrize(
    ("concept", "item"), [("inf_rbc_ind", 30001), ("plat_ind", 30006), ("ffp_ind", 30005)]
)
def test_blood_product_without_an_end_counts_in_its_hour(concept: str, item: int) -> None:
    rows: dict[str, list[Any]] = {
        "charttime": [ADMIT + h * H for h in (2, 5, 8, 11, 14)],
        "itemid": [item] * 5,
        "amount": [250.0, 0.0, None, 100.0, -5.0],
        "stopped": [None, "Stopped", "D/C'd", None, None],
    }
    assert _true_hours(concept, _mimic("mimic_demo", inputevents_cv=rows)) == [2, 11]


@pytest.mark.parametrize(
    ("concept", "drug", "labels"),
    [
        (
            "inf_rbc_ind",
            "Volume-Transfuse RBC",
            ["pRBCs", "Volume-Transfuse red blood cells", "Cell Saver"],
        ),
        ("plat_ind", "platelets", ["Platelets", "Volume-Transfuse platelet pheresis", "Platelets"]),
        ("ffp_ind", "ffp", ["FFP", "Volume-Transfuse plasma", "FFP"]),
    ],
)
def test_blood_products_of_eicu_count_above_0(concept: str, drug: str, labels: list[str]) -> None:
    env = synthetic_source(
        "eicu_demo",
        patient={"patientunitstayid": [1], "unitdischargeoffset": [6000]},
        infusiondrug={
            "patientunitstayid": [1] * 6,
            "infusionoffset": [300, 600, 660, 720, 780, 840],
            "drugname": [drug] * 6,
            "drugrate": ["1", "0", "0.0", "", None, "OFF"],
        },
        intakeoutput={
            "patientunitstayid": [1] * 6,
            "intakeoutputoffset": [0, 120, 180, 240, 270, 360],
            "celllabel": [*labels, *labels[:2], "Volume-Transfuse cryoprecipitate"],
            "cellvaluenumeric": [300.0, 300.0, 300.0, 0.0, -5.0, 300.0],
        },
    )
    assert _true_hours(concept, env) == [0, 2, 3, 5]


@pytest.mark.parametrize(
    ("concept", "drug"), [("inf_rbc_ind", 1000100), ("plat_ind", 1000201), ("ffp_ind", 1000050)]
)
def test_blood_product_counts_for_the_whole_infusion(concept: str, drug: int) -> None:
    # The first infusion has an amount and an end, the second no amount, the third no end. The last
    # two rows have no id of an infusion.
    rows: dict[str, list[Any]] = {
        "patientid": [1] * 9,
        "givenat": [ADMIT + h * H for h in (2, 4.5, 10, 12, 20, 22, 24, 30, 40)],
        "pharmaid": [drug] * 9,
        "infusionid": [1, 1, 2, 2, 3, 3, 3, None, None],
        "givendose": [None, 250.0, 0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 70.0],
        "recordstatus": [524, 776, 524, 776, 524, 520, 520, 524, 776],
    }
    general: dict[str, list[Any]] = {"patientid": [1], "admissiontime": [ADMIT]}
    env = synthetic_source("hirid", general=general, pharma=rows)
    assert _true_hours(concept, env) == [2, 3, 4, 22, 40]


@pytest.mark.parametrize(
    ("concept", "item"), [("inf_rbc_ind", 7366), ("plat_ind", 7369), ("ffp_ind", 7367)]
)
def test_blood_product_of_aumcdb_counts_until_its_stop(concept: str, item: int) -> None:
    ms = 3_600_000
    env = synthetic_source(
        "aumc",
        admissions={
            "patientid": [1],
            "admissionid": [1],
            "admittedat": [0],
            "dischargedat": [90 * ms],
        },
        drugitems={
            "admissionid": [1] * 4,
            "itemid": [item] * 4,
            "start": [h * ms for h in (2, 10, 20, 30)],
            "stop": [int(h * ms) for h in (4.5, 11, 21, 31)],
            "administered": [300.0, 0.0, None, -5.0],
        },
    )
    assert _true_hours(concept, env) == [2, 3, 4]


@pytest.mark.parametrize(
    ("concept", "drug"),
    [("inf_rbc_ind", 2046), ("plat_ind", 2088), ("plat_ind", 2048), ("ffp_ind", 2047)],
)
def test_blood_product_of_sicdb_counts_until_its_end(concept: str, drug: int) -> None:
    env = synthetic_source(
        "sic",
        cases={"caseid": [1], "patientid": [1], "icuoffset": [0], "timeofstay": [360000]},
        medication={
            "caseid": [1, 1],
            "patientid": [1, 1],
            "drugid": [drug, drug],
            "offset": [7200, 36000],
            "offsetdrugend": [16200, 37800],
            "amount": [300.0, 0.0],
        },
    )
    assert _true_hours(concept, env) == [2, 3, 4]
