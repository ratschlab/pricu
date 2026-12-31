"""Length of the ICU and the hospital stay, and added up per admission and patient."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu.data.concepts import load_concept, load_concepts
from pricu.data.id_windows import id_map
from tests.data.synthetic import synthetic_source

T0 = datetime(2150, 1, 1)
# (patient, admission, stay, start in hours, end in hours)
Stay = tuple[int, int, int, float, float | None]

ONE: list[Stay] = [(1, 10, 100, 0, 36)]
THREE: list[Stay] = [(1, 10, 100, 72, 84), (1, 10, 101, 0, 24), (1, 11, 102, 480, 528)]
EQUAL: list[Stay] = [(1, 10, 100, 0, 24), (1, 10, 101, 48, 72)]


def _time(hours: float | None) -> datetime | None:
    return None if hours is None else T0 + timedelta(hours=hours)


def _miiv(stays: list[Stay]) -> Any:
    admissions = sorted({(p, a) for p, a, *_ in stays})
    return synthetic_source(
        "miiv",
        patients={
            "subject_id": sorted({p for p, _ in admissions}),
            "anchor_year": [2150] * len({p for p, _ in admissions}),
            "anchor_age": [60] * len({p for p, _ in admissions}),
        },
        admissions={
            "subject_id": [p for p, _ in admissions],
            "hadm_id": [a for _, a in admissions],
            "admittime": [T0 - timedelta(hours=1)] * len(admissions),
            "dischtime": [T0 + timedelta(hours=600, seconds=30)] * len(admissions),
        },
        icustays={
            "subject_id": [s[0] for s in stays],
            "hadm_id": [s[1] for s in stays],
            "stay_id": [s[2] for s in stays],
            "intime": [_time(s[3]) for s in stays],
            "outtime": [_time(s[4]) for s in stays],
        },
    )


def _days(env: Any, id_type: str, **kwargs: Any) -> list[tuple[Any, ...]]:
    return load_concept("los_icu", env, id_type=id_type, **kwargs).df.rows()


def test_one_stay_is_the_same_at_every_level() -> None:
    env = _miiv(ONE)
    for id_type, id_ in (("icustay", 100), ("hadm", 10), ("patient", 1)):
        assert _days(env, id_type) == [(id_, 1.5)]


@pytest.mark.parametrize("aggregate", [None, False, "sum", "first", "last", "max", "median"])
def test_stays_keep_their_own_length(aggregate: Any) -> None:
    rows = _days(_miiv(THREE), "icustay", aggregate=aggregate)
    assert rows == [(100, 0.5), (101, 1.0), (102, 2.0)]


def test_several_stays_are_added_up() -> None:
    env = _miiv(THREE)
    assert _days(env, "hadm") == [(10, 1.5), (11, 2.0)]
    assert _days(env, "patient") == [(1, 3.5)]


def test_first_and_last_follow_the_start() -> None:
    env = _miiv(THREE)
    assert _days(env, "hadm", aggregate="first") == [(10, 1.0), (11, 2.0)]
    assert _days(env, "hadm", aggregate="last") == [(10, 0.5), (11, 2.0)]
    assert _days(env, "patient", aggregate=False) == [(1, 1.0), (1, 0.5), (1, 2.0)]


def test_stays_of_equal_length_both_count() -> None:
    env = _miiv(EQUAL)
    assert _days(env, "hadm") == [(10, 2.0)]
    assert _days(env, "patient") == [(1, 2.0)]


@pytest.mark.parametrize("second_end", [36, 38], ids=["same row", "other end"])
def test_stay_that_is_twice_in_the_table_counts_once(second_end: float) -> None:
    env = _miiv([*ONE, (1, 10, 100, 0, second_end), (1, 10, 101, 48, 60)])
    length = (36 + second_end) / 2 / 24
    assert _days(env, "icustay") == [(100, pytest.approx(length)), (101, 0.5)]
    for id_type, id_ in (("hadm", 10), ("patient", 1)):
        assert _days(env, id_type) == [(id_, pytest.approx(length + 0.5))]


def test_stay_without_an_end_has_no_length() -> None:
    env = _miiv([*ONE, (1, 10, 101, 48, None), (2, 20, 200, 0, None)])
    assert _days(env, "icustay") == [(100, 1.5)]
    assert _days(env, "hadm") == [(10, 1.5)]
    assert _days(env, "patient") == [(1, 1.5)]


def test_same_value_together_with_other_concepts() -> None:
    env = _miiv([*THREE, (2, 20, 200, 0, 36)])
    alone = load_concept("los_icu", env, id_type="patient").df
    both = load_concepts(["los_icu", "los_hosp"], env, id_type="patient").df
    assert both.select(alone.columns).equals(alone)
    some = load_concept("los_icu", env, id_type="patient", patient_ids=[2]).df
    assert some.equals(alone.filter(pl.col("subject_id") == 2))


def test_hospital_stay_with_several_icu_stays_counts_once() -> None:
    # Rounded from the start of the second ICU stay, the admission is a minute longer.
    env = _miiv([(1, 10, 100, 0, 10), (1, 10, 101, 20 + 20 / 3600, 30)])
    assert id_map(env, "hadm_id", "hadm_id", "start", "end").height == 2
    for id_type in ("hadm", "patient"):
        for aggregate in (None, False, "median"):
            los = load_concept("los_hosp", env, id_type=id_type, aggregate=aggregate).df
            assert los["los_hosp"].to_list() == [pytest.approx(601 / 24, abs=1 / 1440)]


def test_hospital_stays_are_added_up() -> None:
    env = _miiv([(1, 10, 100, 0, 10), (1, 11, 101, 0, 20), (2, 20, 200, 0, 36)])
    one = load_concept("los_hosp", env, id_type="hadm").df["los_hosp"].to_list()
    assert one == [pytest.approx(601 / 24, abs=1 / 1440)] * 3
    assert load_concept("los_hosp", env, id_type="icustay").df["los_hosp"].to_list() == one
    both = load_concept("los_hosp", env, id_type="patient").df
    assert both.rows() == [(1, pytest.approx(2 * one[0])), (2, one[2])]
