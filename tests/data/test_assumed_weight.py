"""``with_assumed_weight``: rates per kg in stays without a weight. Synthetic tables only."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu.data.callbacks import parse_callback
from tests.data.synthetic import synthetic_source

H = timedelta(hours=1)
STAYS = [1, 2, 3, 4]  # female, male, unknown sex, and a female with a weight of 50 kg


def _aumc(unit: str = "µg", per_kg: bool = False) -> tuple[Any, pl.DataFrame, dict[str, Any]]:
    env = synthetic_source(
        "aumc",
        admissions={
            "patientid": STAYS,
            "admissionid": STAYS,
            "admittedat": [0] * 4,
            "dischargedat": [86_400_000] * 4,
            "gender": ["Vrouw", "Man", None, "Vrouw"],
            "weightgroup": [None, None, None, "59-"],
        },
    )
    df = pl.DataFrame(
        {"admissionid": STAYS, "start": [0 * H] * 4, "stop": [H / 2] * 4}
    ).with_columns(
        dose=pl.lit(8.4), doseunit=pl.lit(unit), doserateunit=pl.lit("min"), perkg=pl.lit(per_kg)
    )
    args = {"id_var": "admissionid", "index_var": "start", "stop_var": "stop", "val_var": "dose"}
    args |= {"unit_var": "doseunit", "rate_uom": "doserateunit", "rel_weight": "perkg"}
    return env, df, args


def _hirid(unit: str = "µg") -> tuple[Any, pl.DataFrame, dict[str, Any]]:
    env = synthetic_source(
        "hirid",
        general={
            "patientid": STAYS,
            "admissiontime": [datetime(2100, 1, 1)] * 4,
            "sex": ["F", "M", None, "F"],
        },
        observations={
            "patientid": [4],
            "variableid": [10000400],
            "datetime": [datetime(2100, 1, 1, 1)],
            "value": [50.0],
        },
        variables={"id": [10000400], "unit": ["kg"]},
    )
    df = pl.DataFrame({"patientid": STAYS, "givenat": [0 * H] * 4}).with_columns(
        dose=pl.lit(8.4 * 60), unit=pl.lit(unit), infusionid=pl.lit(1)
    )
    args = {"id_var": "patientid", "index_var": "givenat", "val_var": "dose", "unit_var": "unit"}
    return env, df, args | {"grp_var": "infusionid"}


def _eicu(
    unit: str = "mcg/min", recorded: tuple[int, str] | None = None
) -> tuple[Any, pl.DataFrame, dict[str, Any]]:
    """*recorded*: a stay and the weight recorded with another infusion of it."""
    stay, weight = recorded or (1, None)
    env = synthetic_source(
        "eicu",
        patient={
            "patientunitstayid": STAYS,
            "patienthealthsystemstayid": STAYS,
            "gender": ["Female", "Male", "Unknown", "Female"],
            "admissionweight": [None, None, None, 50.0],
        },
        infusiondrug={
            "patientunitstayid": [stay] * 2,
            "infusionoffset": [0, 60],
            "patientweight": [weight, None],
        },
    )
    df = pl.DataFrame({"patientunitstayid": STAYS, "infusionoffset": [0 * H] * 4}).with_columns(
        drugrate=pl.lit("8.4"), drugname=pl.lit(f"Drug ({unit})"), patientweight=pl.lit(None)
    )
    args = {"id_var": "patientunitstayid", "index_var": "infusionoffset", "val_var": "drugrate"}
    return env, df, args | {"sub_var": "drugname", "weight_var": "patientweight"}


def _sic() -> tuple[Any, pl.DataFrame, dict[str, Any]]:
    env = synthetic_source(
        "sic",
        cases={
            "caseid": STAYS,
            "patientid": STAYS,
            "icuoffset": [0] * 4,
            "timeofstay": [86_400] * 4,
            "sex": [736, 735, None, 736],
            "weightonadmission": [None, None, None, 50_000.0],
        },
    )
    df = pl.DataFrame({"caseid": STAYS, "offset": [0 * H] * 4, "end": [H / 2] * 4}).with_columns(
        rate=pl.lit(8.4e-6)
    )
    args = {"id_var": "caseid", "index_var": "offset", "stop_var": "end", "val_var": "rate"}
    return env, df, args


def _mimic() -> tuple[Any, pl.DataFrame, dict[str, Any]]:
    start = datetime(2100, 1, 1)
    env = synthetic_source(
        "mimic",
        patients={
            "subject_id": STAYS,
            "gender": ["F", "M", None, "F"],
            "dob": [datetime(2040, 1, 1)] * 4,
            "dod": [datetime(2101, 1, 1)] * 4,
        },
        admissions={
            "subject_id": STAYS,
            "hadm_id": STAYS,
            "admittime": [start] * 4,
            "dischtime": [start + 48 * H] * 4,
        },
        icustays={
            "subject_id": STAYS,
            "hadm_id": STAYS,
            "icustay_id": STAYS,
            "intime": [start] * 4,
            "outtime": [start + 24 * H] * 4,
        },
        chartevents={
            "subject_id": [4],
            "hadm_id": [4],
            "icustay_id": [4],
            "itemid": [762],
            "charttime": [start + H],
            "valuenum": [50.0],
            "valueuom": ["kg"],
        },
    )
    df = pl.DataFrame({"icustay_id": STAYS, "charttime": [0 * H] * 4}).with_columns(
        rate=pl.lit(8.4), rateuom=pl.lit("mcgmin")
    )
    args = {"id_var": "icustay_id", "index_var": "charttime", "val_var": "rate"}
    return env, df, args | {"unit_var": "rateuom"}


def _rates(callback: str, case: tuple[Any, pl.DataFrame, dict[str, Any]]) -> list[float | None]:
    env, df, args = case
    fun = parse_callback(callback)
    assert fun is not None
    out = fun(df, env=env, interval=H, **args)
    by_stay = dict(zip(out[args["id_var"]], out[args["val_var"]], strict=True))
    return [by_stay.get(s) for s in STAYS]


CASES = [
    pytest.param("aumc_rate_kg", _aumc, 1, id="aumc"),
    pytest.param("aumc_rate_kg", lambda: _aumc("mg"), 1000, id="aumc_mg"),
    pytest.param("hirid_rate_kg", _hirid, 1, id="hirid"),
    pytest.param("hirid_rate_kg", lambda: _hirid("mg"), 1000, id="hirid_mg"),
    pytest.param("eicu_rate_kg(ml_to_mcg = 32)", _eicu, 1, id="eicu"),
    pytest.param("sic_rate_kg", _sic, 1, id="sic"),
    pytest.param("mimic_kg_rate", _mimic, 1, id="mimic"),
]


@pytest.mark.parametrize(("callback", "case", "factor"), CASES)
def test_weight_by_sex_only_where_it_is_missing(callback: str, case: Any, factor: int) -> None:
    known = 8.4 / 50 * factor
    assert _rates(callback, case()) == [None, None, None, pytest.approx(known)]
    expected = [8.4 / w * factor for w in (70, 80, 75)]
    assert _rates(f"with_assumed_weight({callback})", case()) == pytest.approx([*expected, known])


@pytest.mark.parametrize(
    ("callback", "case"),
    [
        ("aumc_rate_kg", lambda: _aumc(per_kg=True)),
        ("eicu_rate_kg(ml_to_mcg = 32)", lambda: _eicu("mcg/kg/min")),
    ],
)
def test_a_rate_per_kg_is_not_divided(callback: str, case: Any) -> None:
    assert _rates(callback, case()) == pytest.approx([8.4] * 4)
    assert _rates(f"with_assumed_weight({callback})", case()) == pytest.approx([8.4] * 4)


def test_weight_of_another_infusion_before_the_weight_by_sex() -> None:
    callback = "eicu_rate_kg(ml_to_mcg = 32)"
    known = 8.4 / 50
    for stay, rates in (
        (1, [known, 8.4 / 80, 8.4 / 75, known]),
        (4, [8.4 / 70, 8.4 / 80, 8.4 / 75, known]),
    ):
        case = _eicu(recorded=(stay, "50"))
        assert _rates(f"with_assumed_weight({callback})", case) == pytest.approx(rates)
        # without the wrapper, the rate stays missing
        assert _rates(callback, case) == [None, None, None, pytest.approx(known)]


@pytest.mark.parametrize("callback", ["mimic_rate_cv", "miiv_rate_no_weight"])
def test_a_callback_that_would_ignore_the_weight(callback: str) -> None:
    with pytest.raises(ValueError, match="with_assumed_weight") as err:
        parse_callback(f"with_assumed_weight({callback})")
    assert "does not take a weight" in str(err.value.__cause__)


def test_ids_stored_as_floats() -> None:
    env, df, args = _eicu(recorded=(1, "50"))
    df = df.with_columns(pl.col("patientunitstayid").cast(pl.Float64))
    rates = _rates("with_assumed_weight(eicu_rate_kg(ml_to_mcg = 32))", (env, df, args))
    assert rates == pytest.approx([8.4 / 50, 8.4 / 80, 8.4 / 75, 8.4 / 50])


def test_a_source_without_sex(monkeypatch: pytest.MonkeyPatch) -> None:
    from pricu.data import concepts

    load = concepts._load_concept

    def no_sex(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sex":
            raise concepts.ConceptUnavailableError(name)
        return load(name, *args, **kwargs)

    monkeypatch.setattr(concepts, "_load_concept", no_sex)
    assert _rates("with_assumed_weight(sic_rate_kg)", _sic()) == pytest.approx(
        [8.4 / 75, 8.4 / 75, 8.4 / 75, 8.4 / 50]
    )
