"""The ``*60`` concepts give the ``*_rate`` of administrations of at least one hour."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu import BinMode, load_concept, load_concept_cfg, load_concepts
from pricu.data.concepts import load_rec_concept
from tests.data.synthetic import synthetic_source

ADMIT = datetime(2150, 1, 1)
M = timedelta(minutes=1)
H = timedelta(hours=1)
KG = 50.0
DRUGS = {"norepi": 1000462, "epi": 71, "dobu": 426}


def _hirid(*infusions: tuple[int, range, float], item: int = DRUGS["norepi"]) -> Any:
    """HiRID with infusions given as (stay, minutes of the records, dose per record in µg)."""
    rows = [
        (stay, number, ADMIT + minute * M, dose)
        for number, (stay, minutes, dose) in enumerate(infusions)
        for minute in minutes
    ]
    stays = sorted({stay for stay, *_ in infusions})
    n = len(stays)
    return synthetic_source(
        "hirid",
        general={"patientid": stays, "admissiontime": [ADMIT] * n, "sex": ["F"] * n},
        observations={
            "patientid": stays,
            "variableid": [10000400] * n,
            "datetime": [ADMIT] * n,
            "value": [KG] * n,
        },
        variables={"id": [10000400], "unit": ["kg"]},
        pharma={
            "patientid": [r[0] for r in rows],
            "pharmaid": [item] * len(rows),
            "infusionid": [r[1] for r in rows],
            "givenat": [r[2] for r in rows],
            "givendose": [r[3] for r in rows],
            "doseunit": ["µg"] * len(rows),
        },
    )


def _by_minute(tbl: Any, name: str) -> dict[tuple[int, int], float]:
    """Values by stay and minute."""
    df = tbl.df.select(tbl.id_vars[0], pl.col(tbl.index_var).dt.total_minutes(), name)
    return {(stay, minute): value for stay, minute, value in df.iter_rows()}


def _values(name: str, env: Any, **kwargs: Any) -> dict[tuple[int, int], float]:
    return _by_minute(load_concept(name, env, **kwargs), name)


@pytest.mark.parametrize(("drug", "item"), DRUGS.items())
def test_dose_records(drug: str, item: int) -> None:
    """A dose is the amount since the previous record, so records can be any time apart."""
    env = _hirid(
        (1, range(0, 180), 6.0),  # a record every minute
        (2, range(0, 180, 5), 30.0),  # the same rate with a record every five minutes
        (3, range(0, 60), 6.0),  # a record short of one hour
        item=item,
    )
    rate = 6.0 / KG
    assert _values(f"{drug}60", env) == pytest.approx(
        {(stay, hour): rate for stay in (1, 2) for hour in (0, 60, 120)}
    )
    assert {stay for stay, _ in _values(f"{drug}_rate", env)} == {1, 2, 3}


@pytest.mark.parametrize("bin_mode", [BinMode.LEFT, BinMode.RIGHT])
@pytest.mark.parametrize("interval", [5 * M, 30 * M, H])
def test_values_of_the_rate(bin_mode: BinMode, interval: timedelta) -> None:
    env = _hirid((1, range(50, 200), 6.0), (2, range(130, 380, 10), 45.0))
    kwargs: dict[str, Any] = {"interval": interval, "bin_mode": bin_mode}
    rate = _values("norepi_rate", env, **kwargs)
    given = _values("norepi60", env, **kwargs)
    # the rate is held for some time after the last record, the administration is not
    step = interval // M
    up = step - 1 if bin_mode == BinMode.RIGHT else 0
    ends = {stay: (last + up) // step * step for stay, last in {1: 199, 2: 370}.items()}
    assert given == {(stay, m): v for (stay, m), v in rate.items() if m <= ends[stay]}


@pytest.mark.parametrize("bin_mode", [BinMode.LEFT, BinMode.RIGHT])
@pytest.mark.parametrize("hours", [2, 6, 8, 24])
def test_steps_of_more_than_an_hour(bin_mode: BinMode, hours: int) -> None:
    """A long step holds the highest hourly rate in it, a drug does not disappear."""
    env = _hirid((1, range(30, 40 * 60, 15), 90.0), (1, range(41 * 60, 43 * 60, 15), 180.0))
    given = _values("norepi60", env, interval=hours * H, bin_mode=bin_mode)
    hourly = _values("norepi60", env, bin_mode=bin_mode)
    step = hours * 60
    up = step - 60 if bin_mode == BinMode.RIGHT else 0
    highest: dict[tuple[int, int], float] = {}
    for (stay, minute), value in hourly.items():
        key = (stay, (minute + up) // step * step)
        highest[key] = max(value, highest.get(key, 0.0))
    assert given == pytest.approx(highest)
    assert max(given.values()) == pytest.approx(180.0 * 4 / 60 / KG)


def test_one_hour_rule_uses_minutes() -> None:
    env = _hirid(
        (1, range(50, 111), 6.0),  # 60 minutes
        (2, range(50, 110), 6.0),  # 59 minutes, in two hours of the clock
        (3, range(0, 40), 6.0),  # two infusions with a break of five minutes
        (3, range(44, 90), 6.0),
        (4, range(0, 40), 6.0),  # and of more
        (4, range(46, 90), 6.0),
        (5, range(0, 21), 6.0),  # three infusions that together last long enough
        (5, range(24, 45), 6.0),
        (5, range(48, 69), 6.0),
    )
    assert {stay for stay, _ in _values("norepi60", env)} == {1, 3, 5}


@pytest.mark.parametrize(("bin_mode", "without"), [(BinMode.LEFT, 64), (BinMode.RIGHT, 68)])
def test_a_break_stays_a_break_in_short_time_steps(bin_mode: BinMode, without: int) -> None:
    """Windows widened to whole steps are not merged again."""
    env = _hirid((1, range(0, 64), 6.0), (1, range(69, 140), 6.0))
    given = _values("norepi60", env, interval=4 * M, bin_mode=bin_mode)
    assert {m for _, m in given if 56 <= m <= 76} == {56, 60, 64, 68, 72, 76} - {without}


def test_only_the_duration_is_loaded_by_the_minute() -> None:
    for drug in ("norepi", "epi", "dopa", "dobu"):
        given = load_concept_cfg(f"{drug}60")
        assert given.concepts == [f"{drug}_rate", f"{drug}_dur"]
        assert given.interval == {f"{drug}_dur": "00:01:00"}
        assert given.max_interval == "01:00:00"
        assert given.category == "medications"


@pytest.mark.parametrize("bin_mode", [BinMode.LEFT, BinMode.RIGHT])
def test_both_by_the_minute(bin_mode: BinMode) -> None:
    """As ricu defines it: the highest rate by the minute counts."""
    env = _hirid((1, range(50, 200, 10), 60.0), (1, range(195, 300, 10), 120.0))
    cfg = load_concept_cfg("norepi60").model_copy(
        update={"interval": "00:01:00", "max_interval": None}
    )
    given = _by_minute(load_rec_concept("norepi60", cfg, env, bin_mode=bin_mode), "norepi60")
    rate = _values("norepi_rate", env, interval=M, bin_mode=bin_mode)
    up = 59 if bin_mode == BinMode.RIGHT else 0
    highest: dict[tuple[int, int], float] = {}
    for (stay, minute), value in rate.items():
        if 50 <= minute <= 295:
            key = (stay, (minute + up) // 60 * 60)
            highest[key] = max(value, highest.get(key, 0.0))
    assert given == pytest.approx(highest)


@pytest.mark.parametrize(
    ("bin_mode", "first", "last"), [(BinMode.LEFT, 45, 4185), (BinMode.RIGHT, 90, 4230)]
)
def test_steps_below_a_minute(bin_mode: BinMode, first: int, last: int) -> None:
    """The steps in which the administration starts and ends belong to it."""
    env = _hirid((1, range(1, 71), 6.0))
    tbl = load_concept("norepi60", env, interval=timedelta(seconds=45), bin_mode=bin_mode)
    seconds = tbl.df[tbl.index_var].dt.total_seconds().to_list()
    assert seconds == list(range(first, last + 1, 45))


@pytest.mark.parametrize("interval", [4 * M, H, 8 * H])
def test_parallel_loading(interval: timedelta) -> None:
    names = ["norepi60", "norepi_rate", "norepi_dur"]
    env = _hirid((1, range(0, 64), 6.0), (1, range(69, 700), 6.0), (2, range(30, 300, 7), 45.0))
    serial = load_concepts(names, env, interval=interval, merge=False)
    parallel = load_concepts(names, env, interval=interval, merge=False, n_workers=3)
    for name in names:
        assert len(serial[name]) > 0
        assert parallel[name].df.equals(serial[name].df)
