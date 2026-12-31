"""Ventilation windows of different type in one time step: the one that started first wins."""

from __future__ import annotations

from datetime import datetime, timedelta
from itertools import permutations
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_concept_cfg
from pricu.config.models import ConceptClass, ItemConfig
from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data import concepts
from pricu.data.callbacks.hirid import hirid_urine, hirid_vent
from pricu.data.cohort import expand_to_grid
from pricu.data.concepts import expand_aggregated, load_concept, load_concepts
from tests.data.synthetic import synthetic_source

T0 = datetime(2150, 1, 1)
INV, NONINV = "invasive", "noninvasive"
# (start in minutes, length in minutes, type)
Window = tuple[int, int, str]


def _min(n: int) -> timedelta:
    return timedelta(minutes=n)


def _miiv(rows: list[Window]) -> Any:
    n = len(rows)
    items = {INV: 225792, NONINV: 225794}
    return synthetic_source(
        "miiv",
        icustays={"subject_id": [1], "hadm_id": [1], "stay_id": [1], "intime": [T0]},
        procedureevents={
            "subject_id": [1] * n,
            "hadm_id": [1] * n,
            "stay_id": [1] * n,
            "starttime": [T0 + _min(start) for start, _, _ in rows],
            "endtime": [T0 + _min(start + length) for start, length, _ in rows],
            "itemid": [items[kind] for _, _, kind in rows],
            "value": [1.0] * n,
        },
    )


def _aumc(rows: list[Window]) -> Any:
    n = len(rows)
    items = {INV: (9328, "Beademen"), NONINV: (10740, "Beademen non-invasief")}
    return synthetic_source(
        "aumc",
        admissions={"patientid": [1], "admissionid": [1], "admittedat": [0]},
        processitems={
            "admissionid": [1] * n,
            "itemid": [items[kind][0] for _, _, kind in rows],
            "item": [items[kind][1] for _, _, kind in rows],
            "start": [start * 60_000 for start, _, _ in rows],
            "stop": [(start + length) * 60_000 for start, length, _ in rows],
        },
    )


def _hirid(rows: list[tuple[int, float]]) -> Any:
    n = len(rows)
    return synthetic_source(
        "hirid",
        general={"patientid": [1], "admissiontime": [T0]},
        variables={"id": [15001552]},
        observations={
            "patientid": [1] * n,
            "variableid": [15001552] * n,
            "datetime": [T0 + _min(start) for start, _ in rows],
            "value": [code for _, code in rows],
        },
    )


def _by_hour(table: IdTable | TsTable) -> dict[int, str]:
    if isinstance(table, WinTable):
        table = expand_aggregated(table)
    assert isinstance(table, TsTable)
    hours = table.df[table.index_var].dt.total_hours()
    return dict(zip(hours, table.df["mech_vent"], strict=True))


def _hours(first: int, last: int, kind: str) -> dict[int, str]:
    return dict.fromkeys(range(first, last + 1), kind)


CASES: list[tuple[list[Window], dict[int, str]]] = [
    # the longer window started first
    ([(605, 300, INV), (640, 120, NONINV)], _hours(10, 15, INV)),
    ([(605, 300, NONINV), (640, 120, INV)], _hours(10, 15, NONINV)),
    # the shorter window started first
    ([(605, 120, INV), (640, 300, NONINV)], _hours(10, 12, INV) | _hours(13, 15, NONINV)),
    # one after the other within the hour
    ([(605, 10, NONINV), (640, 120, INV)], _hours(10, 10, NONINV) | _hours(11, 12, INV)),
    # same start: the shorter one
    ([(605, 120, NONINV), (605, 300, INV)], _hours(10, 12, NONINV) | _hours(13, 15, INV)),
]


@pytest.mark.parametrize("source", [_miiv, _aumc])
@pytest.mark.parametrize(("rows", "expected"), CASES)
def test_first_window_wins(source: Any, rows: list[Window], expected: dict[int, str]) -> None:
    for order in permutations(rows):
        assert _by_hour(load_concept("mech_vent", source(list(order)))) == expected


@pytest.mark.parametrize("source", [_miiv, _aumc])
@pytest.mark.parametrize("kinds", [(INV, NONINV), (NONINV, INV)])
def test_same_start_and_length_follow_the_source(source: Any, kinds: tuple[str, str]) -> None:
    # many ties in unsorted rows, which a sort without a fixed order would mix
    env = source([(60 * hour + 5, 20, kind) for hour in reversed(range(100)) for kind in kinds])
    assert _by_hour(load_concept("mech_vent", env)) == _hours(0, 99, kinds[0])


@pytest.mark.parametrize(
    ("concept_target", "item_target"), [("win_tbl", None), ("ts_tbl", "win_tbl")]
)
@pytest.mark.parametrize("kinds", [(INV, NONINV), (NONINV, INV)])
def test_windows_of_two_items(
    monkeypatch: pytest.MonkeyPatch,
    concept_target: str,
    item_target: str | None,
    kinds: tuple[str, str],
) -> None:
    # a concept of a user, one item for each type: the shorter window first within the hour,
    # whether the concept or its items ask for windows
    concept = load_concept_cfg("mech_vent")
    assert concept.sources is not None
    ids = {INV: 225792, NONINV: 225794}
    items = [
        concept.sources["miiv"][0].model_copy(update={"ids": [ids[kind]], "target": item_target})
        for kind in kinds
    ]
    concept = concept.model_copy(update={"target": concept_target, "sources": {"miiv": items}})
    monkeypatch.setattr(concepts, "load_concept_cfg", lambda name: concept)
    table = load_concept("mech_vent", _miiv([(605, 300, INV), (640, 120, NONINV)]))
    assert _by_hour(table) == _hours(10, 12, NONINV) | _hours(13, 15, INV)


def test_two_items_that_pass_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    # vent_window makes windows from the starts, with its own name for the duration
    item = ItemConfig.model_validate(
        {"class": "fun_itm", "callback": "fwd_concept('vent_window')", "val_var": "vent_window"}
    )
    concept = load_concept_cfg("mech_vent").model_copy(
        update={"class_": ConceptClass.LGL, "levels": None, "sources": {"mimic": [item, item]}}
    )
    monkeypatch.setattr(
        concepts, "load_concept_cfg", lambda n: concept if n == "passed_on" else load_concept_cfg(n)
    )
    stay = {"subject_id": [1], "hadm_id": [1], "icustay_id": [1]}
    env = synthetic_source(
        "mimic",
        icustays=stay | {"intime": [T0], "outtime": [T0 + timedelta(days=1)]},
        chartevents=stay | {"charttime": [T0 + _min(605)], "itemid": [220339], "value": ["5"]},
        procedureevents_mv=dict.fromkeys([*stay, "starttime", "itemid"], []),
    )
    table = load_concept("passed_on", env)
    assert isinstance(table, WinTable)
    hours = expand_aggregated(table).df[table.index_var].dt.total_hours().to_list()
    assert hours == list(range(10, 17))


def test_finer_interval_separates_the_starts() -> None:
    rows: list[Window] = [(605, 300, INV), (640, 120, NONINV)]
    table = load_concept("mech_vent", _miiv(rows), interval=_min(30))
    assert isinstance(table, WinTable)
    kinds = expand_aggregated(table).df["mech_vent"].to_list()
    assert kinds == [INV] * 11


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # each entry lasts until the next one, the last one for four hours
        ([(605, 4.0), (640, 1.0)], _hours(10, 10, NONINV) | _hours(11, 14, INV)),
        ([(605, 1.0), (640, 4.0), (650, 1.0)], _hours(10, 14, INV)),
    ],
)
def test_hirid_entries(rows: list[tuple[int, float]], expected: dict[int, str]) -> None:
    for order in permutations(rows):
        assert _by_hour(load_concept("mech_vent", _hirid(list(order)))) == expected


@pytest.mark.parametrize(
    ("codes", "expected", "tube"),
    [
        ((4.0, 1.0), _hours(10, 10, NONINV) | _hours(11, 14, INV), [True] * 5),
        ((1.0, 4.0), _hours(10, 10, INV) | _hours(11, 14, NONINV), [True] + [False] * 4),
    ],
)
def test_hirid_same_minute_follows_the_source(
    codes: tuple[float, float], expected: dict[int, str], tube: list[bool]
) -> None:
    # the last of the two entries is the one that lasts
    env = _hirid([(605, code) for code in codes])
    assert _by_hour(load_concept("mech_vent", env)) == expected
    table = load_concept("ett_gcs", env)
    assert isinstance(table, WinTable)
    assert expand_aggregated(table).df["ett_gcs"].to_list() == tube


def test_windows_of_several_items_as_in_ricu() -> None:
    # dex on MIMIC-III: MetaVision from 10:40 for five hours, CareVue from 10:05 for two
    stay = {"subject_id": [1], "hadm_id": [1], "icustay_id": [1]}
    env = synthetic_source(
        "mimic",
        icustays=stay | {"intime": [T0], "outtime": [T0 + timedelta(days=1)]},
        inputevents_mv=stay
        | {
            "starttime": [T0 + _min(640)],
            "endtime": [T0 + _min(940)],
            "itemid": [220950],
            "amount": [50.0],
            "amountuom": ["ml"],
            "rate": [10.0],
            "rateuom": ["mL/hour"],
        },
        inputevents_cv={name: ids * 2 for name, ids in stay.items()}
        | {
            "charttime": [T0 + _min(605), T0 + _min(665)],
            "itemid": [30016] * 2,
            "amount": [20.0] * 2,
            "amountuom": ["ml"] * 2,
            "linkorderid": [1] * 2,
        },
    )
    windows = load_concept("dex", env, aggregate="first")
    assert isinstance(windows, WinTable)
    table = expand_aggregated(windows, "first")
    hours = table.df[table.index_var].dt.total_hours()
    rates = dict(zip(hours, table.df["dex"], strict=True))
    assert rates == pytest.approx(
        dict.fromkeys([10, 11, 12], 20.0) | dict.fromkeys([13, 14, 15], 10.0)
    )


def _dex_carevue(infusions: list[list[tuple[int, float]]]) -> dict[int, float]:
    """``dex`` by hour, the first value, from (minute, ml) of each infusion."""
    rows = [(link, *dose) for link, doses in enumerate(infusions) for dose in doses]
    stay = {"subject_id": 1, "hadm_id": 1, "icustay_id": 1}
    env = synthetic_source(
        "mimic",
        icustays={name: [i] for name, i in stay.items()}
        | {"intime": [T0], "outtime": [T0 + timedelta(days=1)]},
        inputevents_mv=dict.fromkeys(stay, []),
        inputevents_cv={name: [i] * len(rows) for name, i in stay.items()}
        | {
            "charttime": [T0 + _min(start) for _, start, _ in rows],
            "itemid": [30016] * len(rows),
            "amount": [ml for _, _, ml in rows],
            "amountuom": ["ml"] * len(rows),
            "linkorderid": [link for link, _, _ in rows],
        },
    )
    windows = load_concept("dex", env, aggregate="first")
    assert isinstance(windows, WinTable)
    table = expand_aggregated(windows, "first")
    hours = table.df[table.index_var].dt.total_hours()
    return dict(zip(hours, table.df["dex"], strict=True))


# An infusion lasts one hour longer than the time between its first and its last dose.
LONG = [(605, 15.0), (725, 15.0)]  # 10 ml/h for three hours
SHORT = [(605, 20.0), (665, 20.0)]  # 20 ml/h for two hours
LATER = [(640, 20.0), (700, 20.0)]


@pytest.mark.parametrize("infusions", list(permutations([LONG, SHORT])))
def test_infusions_with_the_same_start(infusions: Any) -> None:
    expected = dict.fromkeys([10, 11, 12], 20.0) | {13: 10.0}
    assert _dex_carevue(list(infusions)) == pytest.approx(expected)


@pytest.mark.parametrize("infusions", list(permutations([LONG, LATER])))
def test_infusion_that_started_first(infusions: Any) -> None:
    assert _dex_carevue(list(infusions)) == pytest.approx(dict.fromkeys([10, 11, 12, 13], 10.0))


@pytest.mark.parametrize("absent", [None, 0, 2])
def test_items_without_a_duration(monkeypatch: pytest.MonkeyPatch, absent: int | None) -> None:
    # a window concept of a user, from two items that have a start only, and at the place
    # *absent* an item that has a duration, but no rows
    dex = load_concept_cfg("dex")
    assert dex.sources is not None
    item = dex.sources["mimic"][0].model_copy(update={"callback": None})
    start_only = item.model_copy(update={"dur_var": None, "target": "ts_tbl"})
    items = [start_only, start_only]
    if absent is not None:
        assert item.dur_var is not None
        items.insert(absent, item.model_copy(update={"ids": [0]}))
    concept = dex.model_copy(update={"sources": {"mimic": items}})
    monkeypatch.setattr(concepts, "load_concept_cfg", lambda name: concept)
    stay = {"subject_id": [1], "hadm_id": [1], "icustay_id": [1]}
    env = synthetic_source(
        "mimic",
        icustays=stay | {"intime": [T0], "outtime": [T0 + timedelta(days=1)]},
        inputevents_mv=stay
        | {
            "starttime": [T0 + _min(605)],
            "endtime": [T0 + _min(725)],
            "itemid": [220950],
            "rate": [10.0],
            "rateuom": ["ml/hr"],
        },
    )
    table = load_concept("dex", env)
    assert type(table) is TsTable
    assert table.df["dex"].to_list() == [10.0]


@pytest.mark.parametrize(("aggregate", "minutes"), [("first", 60), ("last", 120), (None, 120)])
@pytest.mark.parametrize("reverse", [True, False])
def test_durations_of_infusions_in_one_hour(
    aggregate: str | None, minutes: int, reverse: bool
) -> None:
    # In each hour a short infusion starts first, then a longer one. Many hours, since groups
    # without a fixed order could be right by chance.
    rows = [(60 * hour + start, stop) for hour in range(50) for start, stop in [(5, 60), (40, 120)]]
    rows = rows[::-1] if reverse else rows
    n = len(rows)
    stay = {"subject_id": 1, "hadm_id": 1, "icustay_id": 1}
    env = synthetic_source(
        "mimic",
        icustays={name: [i] for name, i in stay.items()}
        | {"intime": [T0], "outtime": [T0 + timedelta(days=4)]},
        inputevents_cv=dict.fromkeys([*stay, "charttime", "itemid", "rate", "linkorderid"], []),
        inputevents_mv={name: [i] * n for name, i in stay.items()}
        | {
            "starttime": [T0 + _min(start) for start, _ in rows],
            "endtime": [T0 + _min(start + stop) for start, stop in rows],
            "itemid": [221906] * n,
            "rate": [0.1] * n,
            "linkorderid": list(range(n)),
        },
    )
    table = load_concept("norepi_dur", env, aggregate=aggregate)
    assert table.df["norepi_dur"].to_list() == [minutes] * 50


@pytest.mark.parametrize("empty_first", [True, False])
def test_item_without_rows_keeps_the_types(
    monkeypatch: pytest.MonkeyPatch, empty_first: bool
) -> None:
    # a factor of a user: numbers from one table, text from another one that has no rows
    dex = load_concept_cfg("dex")
    assert dex.sources is not None
    base = dex.sources["mimic"][0]
    clear = {"dur_var": None, "callback": None, "target": "ts_tbl", "unit_var": None}
    number = base.model_copy(update=clear | {"val_var": "linkorderid"})
    text = base.model_copy(update=clear | {"val_var": "rateuom", "ids": [0]})
    concept = dex.model_copy(
        update={
            "target": "ts_tbl",
            "class_": ConceptClass.FCT,
            "levels": ["1", "2"],
            "unit": None,
            "min": None,
            "max": None,
            "sources": {"mimic": [text, number] if empty_first else [number, text]},
        }
    )
    monkeypatch.setattr(concepts, "load_concept_cfg", lambda name: concept)
    stay = {"subject_id": [1], "hadm_id": [1], "icustay_id": [1]}
    env = synthetic_source(
        "mimic",
        icustays=stay | {"intime": [T0], "outtime": [T0 + timedelta(days=1)]},
        inputevents_mv=stay
        | {
            "starttime": [T0 + _min(605)],
            "itemid": [220950],
            "linkorderid": [1],
            "rateuom": ["ml/hr"],
        },
    )
    assert load_concept("dex", env).df["dex"].to_list() == ["1"]


@pytest.mark.parametrize("callback", [hirid_vent, hirid_urine])
def test_hirid_ties_keep_the_row_order(callback: Any) -> None:
    # unsorted and with many ties, which a sort without a fixed order would mix
    n = 400
    df = pl.DataFrame(
        {
            "patientid": [i * 7 % 4 for i in range(n)],
            "datetime": [_min(i * 13 % 20) for i in range(n)],
            "value": [float(i * i % 101) for i in range(n)],
        }
    )
    args = {"val_var": "value", "index_var": "datetime", "id_var": "patientid"}
    by_stay = df.sort("patientid", "datetime", maintain_order=True)
    assert callback(df, **args)["value"].equals(callback(by_stay, **args)["value"])


@pytest.mark.parametrize("n_workers", [1, 3])
def test_merged_and_on_the_grid(n_workers: int) -> None:
    rows: list[Window] = [(640, 120, NONINV), (605, 300, INV)]
    merged = load_concepts(["mech_vent", "vent_window"], _miiv(rows), n_workers=n_workers)
    assert isinstance(merged, TsTable)
    assert _by_hour(merged) == _hours(10, 15, INV)

    alone = load_concepts(["mech_vent"], _miiv(rows), n_workers=n_workers)
    assert isinstance(alone, WinTable)
    windows = IdTable(
        pl.DataFrame({"stay_id": [1], "start": [_min(9 * 60)], "end": [_min(16 * 60)]}),
        id_vars=["stay_id"],
    )
    grid = _by_hour(expand_to_grid(alone, windows))
    assert grid == {9: None, 16: None} | _hours(10, 15, INV)
