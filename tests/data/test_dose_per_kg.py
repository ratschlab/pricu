"""AmsterdamUMCdb has a column for doses per kg of body weight. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import polars as pl
import pytest

from pricu.data.callbacks import parse_callback
from pricu.data.concepts import load_concept
from tests.data.synthetic import synthetic_source

H = timedelta(hours=1)
MS = 3_600_000
ITEMS = {"norepi": 7229, "dopa": 7179, "dobu": 7178, "prop": 7480, "benzdia": 7165}


def _infusions(itemid: int, dose: float, per_kg: list[bool | None], hours: float = 0.5) -> Any:
    """An infusion starts every hour in two stays, one of 65 kg and one without a weight."""
    n = len(per_kg)
    return synthetic_source(
        "aumc",
        admissions={
            "patientid": [1, 2],
            "admissionid": [1, 2],
            "firstadmittedat": [0, 0],
            "admittedat": [0, 0],
            "dischargedat": [90 * MS] * 2,
            "weightgroup": ["60-69", None],
            "gender": ["Man", "Man"],
        },
        numericitems={"admissionid": []},
        drugitems={
            "admissionid": [1] * n + [2] * n,
            "itemid": [itemid] * 2 * n,
            "dose": [dose] * 2 * n,
            "doseunit": ["mg"] * 2 * n,
            "doserateunit": ["min"] * 2 * n,
            "doserateperkg": per_kg * 2,
            "start": [i * MS for i in range(n)] * 2,
            "stop": [i * MS + int(hours * MS) for i in range(n)] * 2,
        },
    )


@pytest.mark.parametrize("concept", ITEMS)
def test_dose_per_kg_is_multiplied_by_the_weight(concept: str) -> None:
    env = _infusions(ITEMS[concept], 0.001, [False, True, None])
    out = load_concept(concept, env).df.sort("admissionid", "time")
    assert out["admissionid"].to_list() == [1, 1, 1, 2, 2]
    # without a weight, the dose per kg is missing
    assert out["time"].to_list() == [0 * H, H, 2 * H, 0 * H, 2 * H]
    rates = out[concept].to_list()
    assert rates == pytest.approx([rates[0] * f for f in (1, 65, 1, 1, 1)])


@pytest.mark.parametrize("concept", ["norepi", "dopa", "dobu"])
def test_rate_and_rate_per_kg_agree(concept: str) -> None:
    env = _infusions(ITEMS[concept], 0.001, [False, True])
    absolute = load_concept(concept, env).df
    per_kg = load_concept(f"{concept}_rate", env).df
    both = absolute.filter(admissionid=1).join(per_kg, on=["admissionid", "time"])
    assert len(both) == 2
    expected = (both[f"{concept}_rate"] * 65).to_list()
    assert both[concept].to_list() == pytest.approx(expected)


@pytest.mark.parametrize(("concept", "score"), [("norepi", 4), ("dopa", 2), ("dobu", 2)])
def test_dose_per_kg_in_the_score(concept: str, score: int) -> None:
    """The score is the same with and without a weight."""
    env = _infusions(ITEMS[concept], 0.0003, [True], hours=2)
    out = load_concept("sofa_cardio", env).df
    assert set(out.select("admissionid", "sofa_cardio").iter_rows()) == {(1, score), (2, score)}


def test_a_source_without_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    from pricu.data import concepts

    def no_weight(name: str, *args: Any, **kwargs: Any) -> Any:
        raise concepts.ConceptUnavailableError(name)

    monkeypatch.setattr(concepts, "_load_concept", no_weight)
    env = _infusions(ITEMS["norepi"], 1.0, [False, True])
    df = env["drugitems"].df.with_columns(pl.col("start", "stop").cast(pl.Duration("ms")))
    fun = parse_callback("aumc_rate_expand")
    assert fun is not None
    args = {"id_var": "admissionid", "index_var": "start", "stop_var": "stop", "val_var": "dose"}
    args |= {"unit_var": "doseunit", "rate_uom": "doserateunit", "rel_weight": "doserateperkg"}
    out = fun(df, env=env, interval=H, **args)
    assert out is not None
    out = out.sort("admissionid")
    # only the first dose of each stay is not per kg
    assert out.select("admissionid", "start", "dose").rows() == [(1, 0 * H, 1.0), (2, 0 * H, 1.0)]
