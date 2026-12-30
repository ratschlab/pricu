"""How ``airway`` picks one level for a time step. Synthetic tables only."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_concept_cfg
from pricu.core.tables import BinMode
from pricu.data.concepts import load_concept
from tests.data.synthetic import synthetic_source

ADMIT = datetime(2150, 1, 1)
M = timedelta(minutes=1)
TRACH_TUBE, ETT, MASK, AIRWAY_TYPE = 224829, 224832, 227578, 223836
INTUBATION, VENTILATION, NON_INVASIVE = 224385, 225792, 225794
STAYS = {1: 0, 2: 100 * 60}  # minutes from the hospital admission to the ICU admission

Chart = Sequence[tuple[int, int, int, str]]
Procedures = Sequence[tuple[int, int, int | None, int]]


@pytest.fixture(params=["mimic_demo", "miiv_demo"])
def source(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _env(source: str, chart: Chart, procedures: Procedures) -> Any:
    """``(stay, minute, item, value)`` and ``(stay, start, end, item)``, minutes from ICU admission."""
    mimic3 = source == "mimic_demo"
    stay = "icustay_id" if mimic3 else "stay_id"

    def ids(stays: list[int]) -> dict[str, list[Any]]:
        return {"subject_id": [1] * len(stays), "hadm_id": [1] * len(stays), stay: stays}

    def at(stay: int, minute: int | None) -> datetime | None:
        return None if minute is None else ADMIT + (STAYS[stay] + minute) * M

    procedure_table = "procedureevents_mv" if mimic3 else "procedureevents"
    return synthetic_source(
        source,
        admissions={
            "subject_id": [1],
            "hadm_id": [1],
            "admittime": [ADMIT],
            "dischtime": [ADMIT + 20_000 * M],
        },
        icustays={
            **ids(list(STAYS)),
            "intime": [at(s, 0) for s in STAYS],
            "outtime": [at(s, 5_000) for s in STAYS],
        },
        chartevents={
            **ids([r[0] for r in chart]),
            "charttime": [at(r[0], r[1]) for r in chart],
            "itemid": [r[2] for r in chart],
            "value": [r[3] for r in chart],
        },
        labevents={**ids([])},
        **{
            procedure_table: {
                **ids([r[0] for r in procedures]),
                "starttime": [at(r[0], r[1]) for r in procedures],
                "endtime": [at(r[0], r[2]) for r in procedures],
                "itemid": [r[3] for r in procedures],
                "value": [1.0] * len(procedures),
            }
        },
    )


def _steps(env: Any, step: timedelta = 60 * M, **kwargs: Any) -> dict[tuple[int, int], str]:
    """The level per id and time step."""
    tbl = load_concept("airway", env, interval=step, **kwargs)
    rows = tbl.df.select(*tbl.id_vars, tbl.index_var, "airway").iter_rows()
    out = {(int(i), int(t / step)): level for i, t, level in rows}
    assert len(out) == len(tbl)
    return out


def _levels(source: str, chart: Chart, procedures: Procedures) -> list[str]:
    """The levels of the first stay from its first row on, ``-`` for an hour without one."""
    got = {t: v for (s, t), v in _steps(_env(source, chart, procedures)).items() if s == 1}
    return [got.get(t, "-") for t in range(min(got), max(got) + 1)]


# -- one level per hour --------------------------------------------------------


def test_charted_airway_decides_over_ventilation(source: str) -> None:
    chart = [(1, 60, ETT, "Standard"), (1, 120, MASK, "Pillows")]
    procedures = [(1, 0, 120, VENTILATION), (1, 0, 180, NON_INVASIVE)]
    assert _levels(source, chart, procedures) == ["other", "orotracheal", "mask", "other"]


def test_procedure_decides_over_ventilation(source: str) -> None:
    procedures = [(1, 0, 120, VENTILATION), (1, 0, 0, INTUBATION)]
    assert _levels(source, [], procedures) == ["orotracheal", "other", "other"]


def test_tracheostomy_decides_over_endotracheal_tube(source: str) -> None:
    # the hour with both, and the hour after it
    for minutes in ((10, 40), (40, 10)):
        chart = [
            (1, minutes[0], ETT, "Standard"),
            (1, minutes[1], TRACH_TUBE, "Standard"),
        ]
        assert _levels(source, chart, [(1, 0, 60, VENTILATION)]) == ["tracheostomy"] * 2


def test_no_airway_gives_no_row(source: str) -> None:
    chart = [(1, 60 * h, i, "Not applicable") for h, i in enumerate((TRACH_TUBE, ETT, MASK))]
    chart += [(1, 180, AIRWAY_TYPE, "None"), (1, 240, ETT, "Double Lumen")]
    assert _steps(_env(source, chart, [])) == {(1, 4): "orotracheal"}


def test_mapped_values_are_levels() -> None:
    cfg = load_concept_cfg("airway")
    for src, items in (cfg.sources or {}).items():
        for item in items:
            used = re.findall(r"(?:[`'] = |set_val\w*\()'([^']*)'", item.callback or "")
            assert used and set(used) <= set(cfg.levels or []), src


def test_ventilation_reads_the_tubes_of_its_source() -> None:
    sources = load_concept_cfg("airway").sources or {}
    for src in ("mimic", "mimic_demo", "miiv", "miiv_demo"):
        ids = [i for item in sources[src] for i in item.ids or []]
        assert ids[:2] == [TRACH_TUBE, ETT], src
        last = [item.callback for item in sources[src] if item.ids == [VENTILATION]]
        assert len(last) == 1 and f"('airway', {TRACH_TUBE}, {ETT})" in (last[0] or ""), src


# -- the tube of a ventilation ---------------------------------------------------


def test_ventilation_takes_the_last_tube_since_its_start(source: str) -> None:
    chart = [
        (1, 0, TRACH_TUBE, "Cuffed"),  # before the start
        (1, 180, ETT, "Standard"),
        (1, 300, TRACH_TUBE, "Perc Trach "),
        (1, 330, TRACH_TUBE, "Not applicable"),
        (1, 540, ETT, "Standard"),  # after the end
    ]
    assert _levels(source, chart, [(1, 60, 420, VENTILATION)]) == [
        "tracheostomy",
        "other",
        "other",
        "orotracheal",
        "orotracheal",
        "tracheostomy",
        "tracheostomy",
        "tracheostomy",
        "-",
        "orotracheal",
    ]


def test_non_invasive_ventilation_takes_no_tube(source: str) -> None:
    chart = [(1, 0, ETT, "Standard")]
    assert _levels(source, chart, [(1, 0, 60, NON_INVASIVE)]) == ["orotracheal", "other"]


def test_records_that_follow_each_other(source: str) -> None:
    chart = [(1, 0, ETT, "Standard")]
    procedures = [(1, 0, 59, VENTILATION), (1, 60, 120, VENTILATION)]
    assert _levels(source, chart, procedures) == ["orotracheal", "other", "other"]


@pytest.mark.parametrize("order", [1, -1])
def test_records_that_overlap(source: str, order: int) -> None:
    chart = [(1, 60, ETT, "Standard")]
    procedures = [(1, 0, 180, VENTILATION), (1, 120, 240, VENTILATION)][::order]
    assert _levels(source, chart, procedures) == [
        "other",
        "orotracheal",
        "orotracheal",
        "orotracheal",
        "other",
    ]


def test_missing_end_is_one_step(source: str) -> None:
    chart = [(1, 0, ETT, "Standard")]
    assert _levels(source, chart, [(1, 60, None, VENTILATION)]) == ["orotracheal", "other"]


def test_end_before_the_start_gives_no_row(source: str) -> None:
    chart = [(1, 0, ETT, "Standard")]
    assert _levels(source, chart, [(1, 120, 0, VENTILATION)]) == ["orotracheal"]


def test_no_tube_of_another_stay(source: str) -> None:
    env = _env(source, [(1, 0, ETT, "Standard")], [(2, 0, 60, VENTILATION)])
    assert _steps(env) == {(1, 0): "orotracheal", (2, 0): "other", (2, 1): "other"}


@pytest.mark.parametrize("minutes", [15, 240])
def test_other_time_steps(source: str, minutes: int) -> None:
    env = _env(source, [(1, minutes, ETT, "Standard")], [(1, 0, 3 * minutes, VENTILATION)])
    assert _steps(env, minutes * M) == {
        (1, 0): "other",
        (1, 1): "orotracheal",
        (1, 2): "orotracheal",
        (1, 3): "orotracheal",
    }


def test_other_id_type(source: str) -> None:
    env = _env(source, [(2, 60, ETT, "Standard")], [(2, 0, 120, VENTILATION)])
    assert _steps(env, id_type="hadm") == {
        (1, 100): "other",
        (1, 101): "orotracheal",
        (1, 102): "orotracheal",
    }


def test_steps_named_by_their_end(source: str) -> None:
    env = _env(source, [(1, 70, ETT, "Standard")], [(1, 30, 170, VENTILATION)])
    assert _steps(env, bin_mode=BinMode.RIGHT) == {
        (1, 1): "other",
        (1, 2): "orotracheal",
        (1, 3): "orotracheal",
    }


@pytest.mark.parametrize("tube", [ETT, TRACH_TUBE])
def test_ventilation_does_not_depend_on_the_level(source: str, tube: int) -> None:
    env = _env(source, [(1, 60, tube, "Standard")], [(1, 0, 120, VENTILATION)])
    vent = load_concept("vent_ind", env).df
    assert vent["vent_ind"].to_list() == [True] * 3


def test_no_tube_charted(source: str) -> None:
    assert _levels(source, [], [(1, 0, 60, VENTILATION)]) == ["other", "other"]


def test_ids_stored_as_floats(source: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from pricu.data import concepts

    env = _env(source, [(1, 0, ETT, "Standard")], [(1, 0, 60, VENTILATION)])
    load = concepts._load_concept

    def _load(*args: Any, **kwargs: Any) -> Any:
        tbl = load(*args, **kwargs)
        if "item_ids" not in kwargs:
            return tbl
        return concepts._rebuild_table(
            tbl, tbl.df.with_columns(pl.col(tbl.id_vars[0]).cast(pl.Float64))
        )

    monkeypatch.setattr(concepts, "_load_concept", _load)
    assert _steps(env) == {(1, 0): "orotracheal", (1, 1): "orotracheal"}
