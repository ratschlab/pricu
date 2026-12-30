"""How composite concepts load: rows, ids, unit and limits. Synthetic tables only."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

from pricu.core.tables import BinMode, IdTable, TsTable
from pricu.data.concepts import _resolve_rec_aggregate, load_concept, load_concepts
from tests.data.synthetic import synthetic_source

ADMIT = datetime(2150, 1, 1)
DAY = timedelta(days=1)
M = timedelta(minutes=1)
SBP, DBP, MAP, WEIGHT = 220050, 220051, 220052, 226512


def _miiv(chart: list[tuple[int, int, int, float]] | None = None, age: int = 118) -> Any:
    """MIMIC-IV with a patient of two admissions; the second one has two ICU stays.

    *chart* holds ``(stay, minute, item, value)`` rows, *age* is the age in the anchor year.
    """
    hadm, second = {1: 10, 2: 20, 3: 20}, ADMIT + 2 * 366 * DAY
    intime = {1: ADMIT, 2: second, 3: second + 5 * DAY}
    chart = chart or []
    return synthetic_source(
        "miiv_demo",
        patients={
            "subject_id": [100],
            "gender": ["F"],
            "anchor_age": [age],
            "anchor_year": [2150],
            "anchor_year_group": ["2008 - 2010"],
        },
        admissions={
            "subject_id": [100, 100],
            "hadm_id": [10, 20],
            "admittime": [ADMIT, second],
            "dischtime": [ADMIT + 3 * DAY, second + 9 * DAY],
        },
        icustays={
            "subject_id": [100] * 3,
            "hadm_id": list(hadm.values()),
            "stay_id": list(hadm),
            "intime": list(intime.values()),
            "outtime": [t + 2 * DAY for t in intime.values()],
        },
        chartevents={
            "subject_id": [100] * len(chart),
            "hadm_id": [hadm[r[0]] for r in chart],
            "stay_id": [r[0] for r in chart],
            "charttime": [intime[r[0]] + r[1] * M for r in chart],
            "itemid": [r[2] for r in chart],
            "valuenum": [float(r[3]) for r in chart],
        },
        # norepinephrine for two hours in the first two stays
        inputevents={
            "subject_id": [100] * 2,
            "hadm_id": [10, 20],
            "stay_id": [1, 2],
            "starttime": [ADMIT, second],
            "endtime": [ADMIT + 120 * M, second + 120 * M],
            "itemid": [221906] * 2,
            "linkorderid": [1, 2],
            "rate": [0.3] * 2,
            "rateuom": ["mcg/kg/min"] * 2,
            "patientweight": [80.0] * 2,
        },
    )


def _values(table: IdTable | TsTable, name: str) -> list[Any]:
    return table.df.sort(table.meta_vars())[name].to_list()


# -- one row per id and time step ---------------------------------------------


@pytest.mark.parametrize("aggregate", [None, False])
def test_repeated_measurements_give_one_row(aggregate: bool | None) -> None:
    rows = [
        (1, 10 * k, item, value + k)
        for item, value in ((SBP, 120.0), (DBP, 60.0), (MAP, 90.0))
        for k in range(3)
    ]
    out = load_concept("map", _miiv(rows), aggregate=aggregate)
    assert _values(out, "map") == [91.0]


def test_a_single_concept_keeps_its_rows_without_aggregation() -> None:
    out = load_concept("sbp", _miiv([(1, 0, SBP, 120), (1, 9, SBP, 130)]), aggregate=False)
    assert _values(out, "sbp") == [120.0, 130.0]


def test_aggregate_of_the_inputs() -> None:
    from pricu.config.loader import load_concept_cfg

    # one entry per input, also for the input that is not aggregated
    susp_inf = load_concept_cfg("susp_inf")
    for aggregate in (None, False):
        assert _resolve_rec_aggregate(susp_inf, aggregate, 0) == "sum"
        assert _resolve_rec_aggregate(susp_inf, aggregate, 1) is False
    # airway is text, so functions for numbers do not apply
    vent_ind = load_concept_cfg("vent_ind")
    airway, tv = ((vent_ind.concepts or []).index(c) for c in ("airway", "tv"))
    assert _resolve_rec_aggregate(vent_ind, "mean", airway) is None
    assert _resolve_rec_aggregate(vent_ind, "max", airway) == "max"
    assert _resolve_rec_aggregate(vent_ind, "mean", tv) == "mean"


# -- ids ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("id_type", "id_var", "ages"),
    [
        (None, "stay_id", [118.0, 120.0, 120.0]),
        ("hadm", "hadm_id", [118.0, 120.0]),
        ("patient", "subject_id", [119.0]),
    ],
)
def test_static_concept_has_the_requested_id(
    id_type: str | None, id_var: str, ages: list[float]
) -> None:
    out = load_concept("age", _miiv(), id_type=id_type)
    assert out.columns == [id_var, "age"]
    assert _values(out, "age") == ages


@pytest.mark.parametrize("id_type", ["icustay", "hadm"])
def test_inputs_without_items_add_no_id(id_type: str) -> None:
    env = synthetic_source(
        "eicu_demo",
        patient={
            "patientunitstayid": [1],
            "patienthealthsystemstayid": [10],
            "uniquepid": ["a"],
            "age": ["70"],
        },
    )
    out = load_concept("age", env, id_type=id_type)
    assert out.columns == [env.config.id_cfg[id_type].id, "age"]


@pytest.mark.parametrize(
    ("name", "values"), [("age", [118, 120, 120]), ("year", [2009, 2011, 2011])]
)
def test_static_concept_in_raw_mode(name: str, values: list[int]) -> None:
    out = load_concept(name, _miiv(), bin_mode=BinMode.RAW)
    assert out.columns == ["stay_id", name]
    assert _values(out, name) == values


# -- unit and limits ------------------------------------------------------------


def test_unit_of_a_composite_concept() -> None:
    env = _miiv([(1, 0, SBP, 120), (1, 0, DBP, 60)])
    assert load_concept("map", env).units == {"map": "mmHg"}
    assert load_concept("age", env).units == {"age": "years"}
    merged = load_concepts(["map", "age", "sbp"], env)
    assert merged.units == {"map": "mmHg", "age": "years", "sbp": "mmHg"}


@pytest.mark.parametrize(
    ("age", "kept"), [(117, [117, 119, 119]), (119, [119]), (-1, [1, 1]), (121, [])]
)
def test_limits_of_a_composite_concept(age: int, kept: list[int]) -> None:
    assert _values(load_concept("age", _miiv(age=age)), "age") == kept


def test_sofa_cardio_with_a_weight_and_no_other_value() -> None:
    env = _miiv([(3, 0, SBP, 120), (3, 0, WEIGHT, 80)])
    out = load_concept("sofa_cardio", env, patient_ids=[3])
    assert isinstance(out, TsTable)
    assert out.df.is_empty()


# -- text among the inputs ------------------------------------------------------


@pytest.mark.parametrize("aggregate", [None, False, "mean", "max"])
@pytest.mark.parametrize(("id_type", "ids"), [(None, [1, 2]), ("hadm", [10, 20])])
def test_sofa_cardio_without_a_weight(
    id_type: str | None, ids: list[int], aggregate: bool | str | None
) -> None:
    out = load_concept("sofa_cardio", _miiv(), id_type=id_type, aggregate=aggregate)
    assert sorted(set(out.df[out.id_vars[0]])) == ids
    assert set(out.df["sofa_cardio"]) == {4}
    assert not out.df.select(out.meta_vars()).is_duplicated().any()


def test_sofa_cardio_with_a_rate_per_kg_and_no_weight_in_the_source() -> None:
    """The rate in mcg/min is missing then, but the score does not need it."""
    env = synthetic_source(
        "eicu",
        patient={"patientunitstayid": [1, 2], "gender": ["Male"] * 2},
        infusiondrug={
            "patientunitstayid": [1, 1, 2, 2],
            "infusionoffset": [0, 120, 0, 120],
            "drugname": ["Norepinephrine (mcg/kg/min)"] * 2 + ["Dopamine (mcg/kg/min)"] * 2,
            "drugrate": ["0.3"] * 2 + ["4"] * 2,
        },
        **{t: {"patientunitstayid": []} for t in ("vitalperiodic", "vitalaperiodic")},
    )
    assert load_concept("norepi", env).df.is_empty()
    df = load_concept("sofa_cardio", env).df
    assert set(df.select("patientunitstayid", "sofa_cardio").iter_rows()) == {(1, 4), (2, 2)}
