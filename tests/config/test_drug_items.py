"""Items of the vasopressors and inotropes in the concept dictionary."""

from __future__ import annotations

import re
from itertools import combinations

import pytest

from pricu.config.loader import load_concept_cfg

DRUGS = {
    "norepi": ("norepi", "norepi_rate", "norepi_dur"),
    "epi": ("epi", "epi_rate", "epi_dur"),
    "dopa": ("dopa", "dopa_rate", "dopa_dur"),
    "dobu": ("dobu", "dobu_rate", "dobu_dur"),
    "adh": ("adh", "adh_rate"),
    "phn": ("phn_rate",),
    "milrin": ("milrin",),
}


def _items(drug: str) -> set[tuple[str, str | None, int | str]]:
    found = set()
    for concept in DRUGS[drug]:
        for source, items in (load_concept_cfg(concept).sources or {}).items():
            for item in items:
                found |= {(source, item.table, i) for i in item.ids or ()}
    return found


def test_no_item_belongs_to_two_drugs() -> None:
    items = {drug: _items(drug) for drug in DRUGS}
    assert all(items.values())
    for one, other in combinations(DRUGS, 2):
        assert not items[one] & items[other], (one, other)


@pytest.mark.parametrize("source", ["mimic", "mimic_demo"])
def test_other_drugs_of_mimic(source: str) -> None:
    others = {"dopa": 30125, "norepi": 46521}  # milrinone, isoproterenol
    for drug, item in others.items():
        assert item not in {i for src, _, i in _items(drug) if src == source}


@pytest.mark.parametrize("concept", DRUGS["epi"])
@pytest.mark.parametrize("source", ["eicu", "eicu_demo"])
def test_epidural_infusions_are_not_epinephrine(source: str, concept: str) -> None:
    (item,) = load_concept_cfg(concept).items_for_source(source)
    assert item.regex is not None
    pattern = re.compile(item.regex, re.IGNORECASE)
    for name in ("Epinephrine (mcg/min)", "Epinepherine (mcg/min)", "EPI (mcg/min)"):
        assert pattern.search(name)
    for name in ("Epidural (ml/hr)", "epidural; fentanyl (ml/hr)", "Epidural-Bupivacaine (ml/hr)"):
        assert not pattern.search(name)


@pytest.mark.parametrize("concept", DRUGS["norepi"])
@pytest.mark.parametrize("source", ["eicu", "eicu_demo"])
def test_levophed_is_norepinephrine(source: str, concept: str) -> None:
    (item,) = load_concept_cfg(concept).items_for_source(source)
    assert item.regex is not None
    pattern = re.compile(item.regex, re.IGNORECASE)
    for name in ("Norepinephrine (mcg/min)", "Levophed (mcg/min)", "levophed  (ml/hr)"):
        assert pattern.search(name)
    for name in ("Levothyroxine (mcg/hr)", "Epinephrine (mcg/min)"):
        assert not pattern.search(name)
