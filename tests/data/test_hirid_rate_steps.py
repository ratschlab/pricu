"""Rates of infusions and single doses on HiRID, from synthetic tables."""

from __future__ import annotations

from datetime import datetime, timedelta
from random import Random
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_concept_dict
from pricu.core.tables import BinMode
from pricu.data.callbacks import parse_callback
from pricu.data.callbacks.general import (
    clip_upper_and_drop_zeros,
    combine_callbacks,
    ends_with_zero,
    takes_exact_time,
    transform_fun,
)
from pricu.data.concepts import load_concept
from tests.data.synthetic import synthetic_source

M = timedelta(minutes=1)
ADMIT = datetime(2100, 1, 1)
START, RUNNING, SINGLE, SINGLE_TOO, END = 524, 520, 780, 544, 776

# (minute, dose in µg, infusion, recordstatus)
Record = tuple[float, float | None, int | None, int]


def _hirid(
    records: list[Record], units: list[str | None] | None = None, stays: list[int] | None = None
) -> Any:
    """*stays*: the stay of each record, which is 1 by default. Stay 2 has no weight."""
    minute, dose, infusion, status = (list(c) for c in zip(*records, strict=True))
    n = len(records)
    return synthetic_source(
        "hirid",
        general={
            "patientid": [1, 2],
            "admissiontime": [ADMIT] * 2,
            "sex": ["F"] * 2,
            "age": [40] * 2,
        },
        observations={
            "patientid": [1],
            "variableid": [10000400],
            "datetime": [ADMIT],
            "value": [50.0],
        },
        variables={"id": [10000400], "unit": ["kg"]},
        pharma={
            "patientid": stays or [1] * n,
            "pharmaid": [1000462] * n,
            "infusionid": infusion,
            "givenat": [ADMIT + m * M for m in minute],
            "givendose": dose,
            "doseunit": units or ["µg"] * n,
            "recordstatus": status,
        },
    )


def _rates(
    records: list[Record],
    step: int,
    concept: str = "norepi",
    units: list[str | None] | None = None,
    **kwargs: Any,
) -> dict[float, float]:
    table = load_concept(concept, _hirid(records, units), interval=step * M, **kwargs)
    assert table.df[table.index_var].is_unique().all()
    return {t / M: v for t, v in table.df.select(table.index_var, concept).iter_rows()}


# 2 µg/min from minute 3 to 63, with records at different distances
STEADY: list[Record] = [
    (3, 0.0, 1, START),
    (13, 20.0, 1, RUNNING),
    (22, 18.0, 1, RUNNING),
    (57, 70.0, 1, RUNNING),
    (63, 12.0, 1, END),
]


@pytest.mark.parametrize("step", [1, 5, 7, 15, 30, 45, 60, 120, 480])
def test_rate_does_not_depend_on_the_step(step: int) -> None:
    rates = _rates(STEADY, step)
    assert list(rates) == list(range(3 // step * step, 63, step))
    assert list(rates.values()) == pytest.approx([2.0] * len(rates))
    per_kg = _rates(STEADY, step, "norepi_rate")
    assert list(per_kg.values()) == pytest.approx([2.0 / 50] * len(rates))


def test_a_step_with_two_rates_has_their_mean_over_time() -> None:
    records: list[Record] = [
        (0, 0.0, 1, START),
        (12, 12.0, 1, RUNNING),
        (20, 24.0, 1, END),
    ]
    # 1 µg/min until minute 12, then 3
    assert _rates(records, 5) == pytest.approx({0: 1, 5: 1, 10: (2 * 1 + 3 * 3) / 5, 15: 3})


def test_a_pause_does_not_lower_the_rate() -> None:
    records: list[Record] = [
        (0, 0.0, 1, START),
        (10, 10.0, 1, RUNNING),
        (20, 0.0, 1, RUNNING),
        (30, 30.0, 1, END),
    ]
    # 1 µg/min for 10 minutes, a pause and 3 µg/min for 10 minutes
    want = {0: 1, 10: 0, 20: 3}
    assert _rates(records, 10, "norepi_rate") == pytest.approx({t: r / 50 for t, r in want.items()})
    assert _rates(records, 60) == pytest.approx({0: 2})


def test_a_record_holds_back_to_the_one_before() -> None:
    # 1 µg/min over 9 hours, with no record in between
    records: list[Record] = [(0, 0.0, 1, START), (540, 540.0, 1, END)]
    assert _rates(records, 60) == pytest.approx(dict.fromkeys(range(0, 540, 60), 1.0))


@pytest.mark.parametrize("step", [1, 5, 15, 60, 120])
@pytest.mark.parametrize(
    ("infusion", "status"), [(1, SINGLE), (1, SINGLE_TOO), (None, RUNNING), (None, END)]
)
def test_single_doses_count_in_their_own_step(infusion: int | None, status: int, step: int) -> None:
    # the second one is not the amount since the first, also with the same infusion id
    records: list[Record] = [(14, 60.0, infusion, status), (310, 120.0, infusion, status)]
    want = {14 // step * step: 60 / step, 310 // step * step: 120 / step}
    # doses over the upper limit of the concept have its value
    assert _rates(records, step) == pytest.approx({t: min(r, 100) for t, r in want.items()})


def test_single_doses_of_one_step_add_up() -> None:
    records: list[Record] = [(0, 60.0, 1, SINGLE), (20, 120.0, 1, SINGLE), (40, 30.0, 2, SINGLE)]
    assert _rates(records, 60) == pytest.approx({0: 210 / 60})
    assert _rates(records, 30) == pytest.approx({0: 180 / 30, 30: 30 / 30})


def test_an_infusion_of_one_minute_is_a_single_dose() -> None:
    records: list[Record] = [(14, 0.0, 1, START), (15, 30.0, 1, END)]
    assert _rates(records, 60) == pytest.approx({0: 0.5})
    assert _rates(records, 5) == pytest.approx({15: 6})
    # not one minute of a longer infusion
    records = [(14, 0.0, 1, START), (15, 30.0, 1, RUNNING), (20, 5.0, 1, END)]
    assert _rates(records, 60) == pytest.approx({0: 35 / 6})


def test_a_dose_in_the_minute_of_the_start_counts_with_the_next_one() -> None:
    records: list[Record] = [
        (5, 0.0, 1, START),
        (5.5, 1.0, 1, RUNNING),
        (15, 19.0, 1, RUNNING),
        (25, 10.0, 1, END),
    ]
    assert _rates(records, 5) == pytest.approx({5: 2, 10: 2, 15: 1, 20: 1})


def test_a_record_without_another_one_is_a_single_dose() -> None:
    assert _rates([(10, 60.0, 1, RUNNING)], 10) == pytest.approx({10: 6})


@pytest.mark.parametrize("aggregate", ["mean", "max", "min"])
def test_rates_at_the_same_time_are_added_up(aggregate: str) -> None:
    # 1 µg/min until minute 10, and 3 from 5 to 15
    records: list[Record] = [
        (0, 0.0, 1, START),
        (5, 0.0, 2, START),
        (10, 10.0, 1, END),
        (15, 30.0, 2, END),
    ]
    assert _rates(records, 5, aggregate=aggregate) == pytest.approx({0: 1, 5: 4, 10: 3})
    # 40 µg over the 15 minutes in which one of them runs
    assert _rates(records, 60, aggregate=aggregate) == pytest.approx({0: 40 / 15})
    assert _rates(records, 60, "norepi_rate") == pytest.approx({0: 40 / 15 / 50})


def test_time_covered_by_several_infusions_counts_once() -> None:
    # 1 µg/min from minute 0 to 50, and within it 2 from 5 to 10 and 3 from 20 to 30
    records: list[Record] = [
        (0, 0.0, 1, START),
        (50, 50.0, 1, END),
        (5, 0.0, 2, START),
        (10, 10.0, 2, END),
        (20, 0.0, 3, START),
        (30, 30.0, 3, END),
    ]
    assert _rates(records, 60) == pytest.approx({0: 90 / 50})
    # a pump that stands still does not add to the time
    records += [(40, 0.0, 4, START), (60, 0.0, 4, END)]
    assert _rates(records, 60) == pytest.approx({0: 90 / 50})


def test_a_single_dose_is_added_to_the_infusion() -> None:
    records: list[Record] = [(0, 0.0, 1, START), (60, 120.0, 1, END), (20, 30.0, 2, SINGLE)]
    assert _rates(records, 60) == pytest.approx({0: 2 + 30 / 60})
    assert _rates(records, 20) == pytest.approx({0: 2, 20: 2 + 30 / 20, 40: 2})


def test_infusions_one_after_the_other_have_their_mean_over_time() -> None:
    records: list[Record] = [
        (0, 0.0, 1, START),
        (45, 45.0, 1, END),
        (45, 0.0, 2, START),
        (60, 75.0, 2, END),
    ]
    assert _rates(records, 60) == pytest.approx({0: (45 + 75) / 60})


def test_records_of_another_stay_do_not_count() -> None:
    records: list[Record] = [(0, 0.0, 1, START), (10, 10.0, 1, END)]
    later: list[Record] = [(20, 0.0, 1, START), (30, 30.0, 1, END)]
    env = _hirid([*records, *later], stays=[1, 1, 2, 2])
    df = load_concept("norepi", env, interval=10 * M).df
    assert list(df.select("patientid", "norepi").iter_rows()) == [(1, 1.0), (2, 3.0)]
    # the same infusion id at the same time
    env = _hirid([*records, (0, 0.0, 1, START), (10, 30.0, 1, END)], stays=[1, 1, 2, 2])
    df = load_concept("norepi", env, interval=10 * M).df
    assert list(df.select("patientid", "norepi").iter_rows()) == [(1, 1.0), (2, 3.0)]
    # an infusion of one hour in each stay, the weight of stay 2 is assumed
    records = [(0, 0.0, 1, START), (60, 60.0, 1, END)]
    later = [(20, 0.0, 1, START), (80, 180.0, 1, END)]
    env = _hirid([*records, *later], stays=[1, 1, 2, 2])
    scores = load_concept("sofa_cardio", env, interval=10 * M).df
    assert set(scores.select("patientid", "sofa_cardio").iter_rows()) == {(1, 3), (2, 3)}


@pytest.mark.parametrize("concept", ["norepi", "norepi_rate"])
def test_a_dose_in_another_unit_still_ends_the_time_before(concept: str) -> None:
    per = 50 if concept == "norepi_rate" else 1
    records: list[Record] = [
        (0, 0.0, 1, START),
        (10, 5.0, 1, RUNNING),
        (20, 20.0, 1, RUNNING),
        (30, 10.0, 1, END),
    ]
    cases: list[tuple[list[str | None], dict[int, float]]] = [
        ([None, "µg", "µg", "µg"], {0: 0.5, 10: 2, 20: 1}),
        (["µg", None, "µg", "µg"], {10: 2, 20: 1}),
        (["µg", "ml", "µg", "µg"], {10: 2, 20: 1}),
    ]
    for units, want in cases:
        rates = _rates(records, 10, concept, units)
        assert rates == pytest.approx({t: r / per for t, r in want.items()})


@pytest.mark.parametrize("step", [15, 60])
@pytest.mark.parametrize("concept", ["norepi", "norepi_rate"])
def test_no_rate_without_any_unit(concept: str, step: int) -> None:
    assert _rates([(0, 60.0, 1, SINGLE)], step, concept, [None]) == {}


@pytest.mark.parametrize("step", [30, 60])
def test_of_two_units_as_common_the_first_by_name_counts(step: int) -> None:
    records: list[Record] = [(0, 60.0, 1, SINGLE), (120, 60.0, 2, SINGLE)]
    for units, first in ((["mg", "µg"], 0), (["µg", "mg"], 120)):
        assert min(_rates(records, step, units=list(units))) == first


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_a_missing_dose_is_no_rate_of_zero(missing: float | None) -> None:
    records: list[Record] = [
        (0, 0.0, 1, START),
        (10, 10.0, 1, RUNNING),
        (20, missing, 1, RUNNING),
        (30, 20.0, 1, END),
    ]
    assert _rates(records, 10) == pytest.approx({0: 1, 20: 2})
    assert _rates(records, 45) == pytest.approx({0: 1.5})


def test_records_before_the_admission() -> None:
    records: list[Record] = [(-12, 0.0, 1, START), (-2.5, 9.0, 1, RUNNING), (8, 22.0, 1, END)]
    # times are read in whole minutes, so the second record is at minute -3
    assert _rates(records, 5) == pytest.approx({-15: 1, -10: 1, -5: (2 + 3 * 2) / 5, 0: 2, 5: 2})


def test_records_of_one_time_are_added_up() -> None:
    records: list[Record] = [(0, 0.0, 1, START), (10, 5.0, 1, RUNNING), (10, 15.0, 1, END)]
    assert _rates(records, 5) == pytest.approx({0: 2, 5: 2})


def test_steps_labelled_by_their_end() -> None:
    records: list[Record] = [(0, 0.0, 1, START), (10, 10.0, 1, RUNNING), (15, 15.0, 1, END)]
    rates = _rates(records, 5, bin_mode=BinMode.RIGHT)
    assert rates == pytest.approx({5: 1, 10: 1, 15: 3})
    rates = _rates([(12, 10.0, 1, SINGLE)], 5, bin_mode=BinMode.RIGHT)
    assert rates == pytest.approx({15: 2})


def test_times_that_are_not_rounded_have_one_row_per_record() -> None:
    records: list[Record] = [(3, 0.0, 1, START), (13, 20.0, 1, RUNNING), (22, 9.0, 1, END)]
    for step in (1, 5, 60):
        rates = _rates(records, step, bin_mode=BinMode.IRREGULAR)
        assert rates == pytest.approx({3: 2, 13: 1, 22: 0})
    rates = _rates([(12, 10.0, 1, SINGLE)], 5, bin_mode=BinMode.IRREGULAR)
    assert rates == pytest.approx({12: 2, 17: 0})


def test_times_that_are_not_rounded_keep_a_record_with_the_same_rate() -> None:
    records: list[Record] = [(0, 0.0, 1, START), (10, 20.0, 1, RUNNING), (30, 40.0, 1, END)]
    rates = _rates(records, 60, bin_mode=BinMode.IRREGULAR)
    assert rates == pytest.approx({0: 2, 10: 2, 30: 0})
    rates = _rates(records, 60, "norepi_rate", bin_mode=BinMode.IRREGULAR)
    assert rates == pytest.approx({0: 2 / 50, 10: 2 / 50, 30: 0})


def test_only_rates_that_end_with_a_zero_keep_it() -> None:
    clip = transform_fun(clip_upper_and_drop_zeros(3.0))
    df = pl.DataFrame({"v": [0.0, 2.0, 5.0]})

    def rates(df: pl.DataFrame, **kwargs: Any) -> pl.DataFrame:
        return df

    def values(callback: Any, bin_mode: BinMode) -> list[float | None]:
        out = combine_callbacks(callback, clip)(df, val_var="v", bin_mode=bin_mode)
        return list(out["v"])

    for bin_mode in BinMode:
        assert values(rates, bin_mode) == [None, 2, 3]
    marked = ends_with_zero(rates)
    assert values(marked, BinMode.IRREGULAR) == [0, 2, 3]
    assert values(marked, BinMode.LEFT) == values(marked, BinMode.RIGHT) == [None, 2, 3]


def test_times_that_are_not_rounded_add_up_what_runs_at_the_same_time() -> None:
    records: list[Record] = [
        (0, 0.0, 1, START),
        (20, 20.0, 1, END),
        (10, 0.0, 2, START),
        (30, 60.0, 2, END),
        (25, 50.0, 3, SINGLE),
    ]
    rates = _rates(records, 5, bin_mode=BinMode.IRREGULAR)
    assert rates == pytest.approx({0: 1, 10: 4, 20: 3, 25: 3 + 50 / 5, 30: 0})


@pytest.mark.parametrize("bin_mode", [BinMode.LEFT, BinMode.IRREGULAR])
def test_a_rate_at_a_limit_is_not_above_it(bin_mode: BinMode) -> None:
    # the parts of the hour add up to 300 µg, and sofa_cardio gives 4 points above 0.1 µg/kg/min
    records: list[Record] = [(0, 0.0, 1, START), (7, 29.0, 1, RUNNING), (60, 271.0, 1, END)]
    assert _rates(records, 60)[0] == 5.0
    halves: list[Record] = [(0, 0.0, 1, START), (60, 150.0, 1, END)]
    halves += [(0, 0.0, 2, START), (60, 150.0, 2, END)]
    assert _rates(halves, 60, bin_mode=bin_mode)[0] == 5.0
    score = load_concept("sofa_cardio", _hirid(records), interval=60 * M).df
    assert score["sofa_cardio"].max() == 3


@pytest.mark.parametrize("seed", range(6))
def test_any_infusions_agree_with_a_sum_by_the_minute(seed: int) -> None:
    rnd = Random(seed)
    records: list[Record] = []
    by_minute: dict[int, float] = {}
    for infusion in range(5):
        minutes = sorted(rnd.sample(range(-60, 180), rnd.randint(3, 6)))
        doses = [rnd.choice([0, 0, 1, 3, 7, 11, None]) for _ in minutes]
        records += [(m, d, infusion, RUNNING) for m, d in zip(minutes, doses, strict=True)]
        for i in range(1, len(minutes)):
            dose, start = doses[i], minutes[i - 1]
            if dose is None:
                continue
            total = dose + ((doses[0] or 0) if i == 1 else 0)
            for minute in range(start, minutes[i]):
                rate = total / (minutes[i] - start)
                by_minute[minute] = by_minute.get(minute, 0) + rate
    rnd.shuffle(records)
    for step in (1, 7, 45, 120):
        rates: dict[int, list[float]] = {}
        for minute, rate in by_minute.items():
            rates.setdefault(minute // step * step, []).append(rate)
        mean = {at: sum(r) / max(1, sum(x > 0 for x in r)) for at, r in rates.items()}
        # `norepi` has no steps without a rate above 0
        assert _rates(records, step) == pytest.approx({at: r for at, r in mean.items() if r})
    updates = _rates(records, 1, bin_mode=BinMode.IRREGULAR)
    for minute in range(-60, 180):
        last = max((at for at in updates if at <= minute), default=None)
        rate = 0 if last is None else updates[last]
        assert rate == pytest.approx(by_minute.get(minute, 0))


def test_a_callback_before_the_rate_keeps_the_exact_time() -> None:
    first = parse_callback("combine_callbacks(transform_fun(identity_callback), hirid_rate)")
    alone = parse_callback("with_assumed_weight(hirid_rate_kg)")
    other = parse_callback("combine_callbacks(transform_fun(identity_callback))")
    assert [takes_exact_time(f) for f in (first, alone, other)] == [True, True, False]


def test_all_rates_tell_single_doses_from_infusions() -> None:
    items = [
        (name, item)
        for name, concept in load_concept_dict().items()
        for item in (concept.sources or {}).get("hirid", [])
        if "hirid_rate" in (item.callback or "")
    ]
    assert items
    assert [name for name, item in items if item.status_var != "recordstatus"] == []
