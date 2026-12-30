"""Vasopressor rates of CareVue and MetaVision. Synthetic tables only."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu.data.concepts import load_concept, load_concepts
from tests.data.synthetic import synthetic_source

START = datetime(2100, 1, 1)
H = timedelta(hours=1)


def _mimic(source: str, item: int, unit: str) -> Any:
    """Four hours of a drug in a stay with a weight of 80 kg."""
    ids = {"subject_id": [1], "hadm_id": [1], "icustay_id": [1]}
    return synthetic_source(
        source,
        patients={"subject_id": [1], "gender": ["M"]},
        admissions={
            "subject_id": [1],
            "hadm_id": [1],
            "admittime": [START],
            "dischtime": [START + 48 * H],
        },
        icustays={**ids, "intime": [START], "outtime": [START + 24 * H]},
        chartevents={
            **ids,
            "itemid": [762],
            "charttime": [START + H],
            "valuenum": [80.0],
            "valueuom": ["kg"],
        },
        inputevents_cv={
            **{k: v * 4 for k, v in ids.items()},
            "charttime": [START + i * H for i in range(1, 5)],
            "itemid": [item] * 4,
            "linkorderid": [1] * 4,
            "rate": [0.5] * 4,
            "rateuom": [unit] * 4,
        },
        inputevents_mv={"icustay_id": []},
    )


@pytest.mark.parametrize("source", ["mimic", "mimic_demo"])
@pytest.mark.parametrize(
    ("drug", "item", "unit"),
    [
        ("norepi", 30047, "mcgmin"),
        ("norepi", 30120, "mcgkgmin"),
        ("epi", 30044, "mcgmin"),
        ("epi", 30119, "mcgkgmin"),
    ],
)
def test_both_rates_of_a_drug_agree(source: str, drug: str, item: int, unit: str) -> None:
    df = load_concepts([drug, f"{drug}_rate"], _mimic(source, item, unit)).df
    assert len(df) >= 4
    assert df[drug].to_list() == pytest.approx([80 * r for r in df[f"{drug}_rate"]])


def _drugs(
    carevue: list[tuple[int, int, float, float]],
    metavision: list[tuple[int, int, float, float, float]],
) -> Any:
    """Two stays with ``(stay, item, hour, rate)`` and ``(stay, item, start, end, rate)``."""

    def table(rows: list[Any]) -> dict[str, list[Any]]:
        return {
            **{k: [r[0] for r in rows] for k in ("subject_id", "hadm_id", "icustay_id")},
            "itemid": [r[1] for r in rows],
            "rate": [r[-1] for r in rows],
            "rateuom": ["U/min" if r[1] == 30051 else "mcg/kg/min" for r in rows],
            "linkorderid": list(range(len(rows))),
        }

    ids = {k: [1, 2] for k in ("subject_id", "hadm_id", "icustay_id")}
    return synthetic_source(
        "mimic",
        icustays={**ids, "intime": [START] * 2, "outtime": [START + 24 * H] * 2},
        chartevents={"icustay_id": []},
        inputevents_cv={**table(carevue), "charttime": [START + r[2] * H for r in carevue]},
        inputevents_mv={
            **table(metavision),
            "starttime": [START + r[2] * H for r in metavision],
            "endtime": [START + r[3] * H for r in metavision],
        },
    )


def _norepi_equiv(env: Any, **kwargs: Any) -> list[tuple[int, float, Any]]:
    df = load_concept("norepi_equiv", env, **kwargs).df.sort("icustay_id", pl.nth(1))
    return [(i, t / H, pytest.approx(v)) for i, t, v in df.rows()]


def test_norepi_equiv_of_drugs_from_two_tables() -> None:
    """CareVue and MetaVision name the time of a rate differently."""
    env = _drugs(
        [(1, 30120, 1, 0.1), (1, 30051, 1, 0.02)],
        [(1, 221289, 1, 1.5, 0.2), (2, 221289, 2, 2.5, 0.1)],
    )
    assert _norepi_equiv(env) == [(1, 1, 0.35), (2, 2, 0.1)]


@pytest.mark.parametrize(
    ("aggregate", "norepi"), [(None, 0.3), (False, 0.3), ("max", 0.5), ("min", 0.1)]
)
def test_norepi_equiv_combines_the_rates_of_a_drug_first(aggregate: Any, norepi: float) -> None:
    """``aggregate`` is about the rows of one drug, the drugs are always added up."""
    env = _drugs(
        [], [(1, 221906, 1, 1.4, 0.1), (1, 221906, 1.5, 1.9, 0.5), (1, 221289, 1, 1.9, 0.2)]
    )
    assert _norepi_equiv(env, aggregate=aggregate) == [(1, 1, norepi + 0.2)]
