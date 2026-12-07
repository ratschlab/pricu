"""Unit tests: the R reference cache key ignores the concepts' ``omop`` metadata.

Synthetic, no data, no R. Not marked ``comparison``: they run in the default
unit gate. Adding or editing ``omop`` objects must leave every cache key (and so
every stored R reference) untouched; any other dictionary edit must change it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.comparison import conftest as cconf

_DICT: dict[str, Any] = {
    "hr": {
        "unit": ["bpm", "/min"],
        "description": "heart rate",
        "omopid": 4239408,
        "category": "vitals",
        "sources": {"mimic_demo": [{"ids": [211], "table": "chartevents"}]},
    },
    "temp": {"unit": ["C", "°C"], "description": "temperature", "category": "vitals"},
}
_OMOP = {"concept_id": 3027018, "vocabulary_id": "LOINC", "concept_code": "8867-4"}


def _dump(d: dict[str, Any], layout: tuple[bool, bool]) -> bytes:
    ascii_, sort = layout
    return (json.dumps(d, indent=4, ensure_ascii=ascii_, sort_keys=sort) + "\n").encode()


def _with_omop(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, spec in d.items():
        new: dict[str, Any] = {}
        for k, v in spec.items():
            new[k] = v
            if k == "description":
                new["omop"] = {**_OMOP, "match": "exact", "source": "ricu"}
        out[name] = new
    return out


@pytest.mark.parametrize("layout", cconf._CONCEPT_DICT_LAYOUTS)
def test_omop_does_not_change_hash_bytes(layout: tuple[bool, bool]) -> None:
    plain = _dump(_DICT, layout)
    with_omop = _dump(_with_omop(_DICT), layout)
    assert plain != with_omop
    assert cconf._concept_dict_hash_bytes(plain) == plain
    assert cconf._concept_dict_hash_bytes(with_omop) == plain


def test_other_edits_change_hash_bytes() -> None:
    layout = cconf._CONCEPT_DICT_LAYOUTS[0]
    edited = json.loads(json.dumps(_DICT))
    edited["hr"]["sources"]["mimic_demo"][0]["ids"] = [211, 220045]
    a = cconf._concept_dict_hash_bytes(_dump(_with_omop(_DICT), layout))
    b = cconf._concept_dict_hash_bytes(_dump(_with_omop(edited), layout))
    assert a != b


def test_unknown_layout_is_hashed_as_is() -> None:
    raw = json.dumps(_with_omop(_DICT), indent=2).encode()
    assert cconf._concept_dict_hash_bytes(raw) == raw


def test_omopid_alone_is_not_stripped() -> None:
    raw = _dump(_DICT, cconf._CONCEPT_DICT_LAYOUTS[0])
    assert b'"omopid"' in raw
    assert cconf._concept_dict_hash_bytes(raw) is raw
