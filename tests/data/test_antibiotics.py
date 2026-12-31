"""Antibiotics: which records count. Synthetic tables only."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from pricu.data.concepts import load_concept
from tests.data.synthetic import ADMIT, one_stay

H = timedelta(hours=1)
Table = dict[str, list[Any]]
# Tables that `abx_ind` reads, without rows where a test gives none
EMPTY: dict[str, dict[str, Table]] = {
    "mimic_demo": {
        "prescriptions": {"drug": []},
        "inputevents_mv": {"itemid": []},
        "inputevents_cv": {"itemid": []},
        "outputevents": {"itemid": []},
        "chartevents": {"itemid": []},
    },
    "eicu_demo": {
        "medication": {"drugname": []},
        "infusiondrug": {"drugname": []},
        "admissiondrug": {"drugname": []},
    },
    "miiv_demo": {"prescriptions": {"drug": []}, "inputevents": {"itemid": []}},
}


def _given(source: str, **tables: Table) -> bool:
    out = load_concept("abx_ind", one_stay(source, **{**EMPTY.get(source, {}), **tables})).df
    assert out["abx_ind"].all()
    return len(out) > 0


@pytest.mark.parametrize("source", ["mimic_demo", "miiv_demo"])
@pytest.mark.parametrize(
    ("drug", "counts"),
    [
        ("Vancomycin", True),
        ("CeftriaXONE", True),
        ("Meropenem", True),
        ("Imipenem-Cilastatin", True),
        ("Linezolid", True),
        ("Daptomycin", True),
        ("Isoniazid", True),
        ("Dapsone", True),
        ("Neomycin-Polymyxin-HC Otic Susp", True),
        ("Acetaminophen", False),
    ],
)
def test_prescribed_antibiotics_on_mimic(source: str, drug: str, counts: bool) -> None:
    time = "startdate" if source == "mimic_demo" else "starttime"
    rows: Table = {"drug": [drug], time: [ADMIT + H]}
    assert _given(source, prescriptions=rows) is counts


@pytest.mark.parametrize(
    ("table", "drug", "counts"),
    [
        ("medication", "CEFTRIAXONE 1 GM", True),
        ("medication", "MEROPENEM 1 G IV SOLR", True),
        ("medication", "NAFCILLIN", True),
        ("medication", "ACETAMINOPHEN 325 MG PO TABS", False),
        ("infusiondrug", "Meropenem/NS 500 mg/100ml 100 ml (ml/hr)", True),
        ("infusiondrug", "Nafcillin (mg/hr)", True),
        ("infusiondrug", "NS + ABX (ml/hr)", True),
        ("admissiondrug", "DOXYCYCLINE HYCLATE", True),
        ("admissiondrug", "PAROMOMYCIN SULFATE", True),
        ("admissiondrug", "AMLODIPINE BESILATE", False),
    ],
)
def test_antibiotics_on_eicu(table: str, drug: str, counts: bool) -> None:
    times = {
        "medication": ("drugstartoffset", "drugstopoffset"),
        "infusiondrug": ("infusionoffset",),
        "admissiondrug": ("drugoffset",),
    }
    rows: Table = {"drugname": [drug], **{t: [60] for t in times[table]}}
    assert _given("eicu_demo", **{table: rows}) is counts


@pytest.mark.parametrize(
    "item", [6917, 7123, 8127, 8230, 19775]
)  # the last two: isoniazid, dapsone
def test_antibiotics_on_amsterdam(item: int) -> None:
    rows: Table = {"itemid": [item], "start": [3_600_000], "stop": [3_660_000]}
    assert _given("aumc", drugitems=rows)


def test_every_strength_of_penicillin_on_hirid() -> None:
    rows: Table = {"pharmaid": [1000233], "givenat": [ADMIT + H]}
    assert _given("hirid", pharma=rows)


@pytest.mark.parametrize("item", [1577, 1451, 1401])  # cefuroxime, meropenem, metronidazole
def test_antibiotics_on_sicdb(item: int) -> None:
    rows: Table = {"drugid": [item], "offset": [3600], "offsetdrugend": [7200]}
    assert _given("sic", medication=rows)


@pytest.mark.parametrize(
    ("source", "table"), [("mimic_demo", "inputevents_mv"), ("miiv_demo", "inputevents")]
)
@pytest.mark.parametrize(
    ("item", "counts"),
    [(225798, True), (225837, False), (225869, False)],  # vancomycin, acyclovir, fluconazole
)
def test_antivirals_and_antifungals_do_not_count(
    source: str, table: str, item: int, counts: bool
) -> None:
    rows: Table = {"itemid": [item], "starttime": [ADMIT + H], "endtime": [ADMIT + 2 * H]}
    assert _given(source, **{table: rows}) is counts


@pytest.mark.parametrize(
    ("source", "table"), [("mimic_demo", "inputevents_mv"), ("miiv_demo", "inputevents")]
)
@pytest.mark.parametrize("item", [225838, 225844, 225896])  # Ambisome, atovaquone, quinine
def test_drugs_against_fungi_and_parasites_do_not_count(source: str, table: str, item: int) -> None:
    rows: Table = {"itemid": [item], "starttime": [ADMIT + H], "endtime": [ADMIT + 2 * H]}
    assert not _given(source, **{table: rows})


@pytest.mark.parametrize("item", [1000426, 1000760])
def test_mesalazine_and_topiramate_do_not_count_on_hirid(item: int) -> None:
    rows: Table = {"pharmaid": [item], "givenat": [ADMIT + H]}
    assert not _given("hirid", pharma=rows)
