"""Items that a concept reads, chosen by their entries in the reference table of the source."""

from __future__ import annotations

import pytest

from pricu.config.loader import load_concept_cfg


def _ids(concept: str, source: str) -> set[int | str]:
    found: set[int | str] = set()
    for item in load_concept_cfg(concept).items_for_source(source):
        found |= set(item.ids if isinstance(item.ids, list) else [item.ids] if item.ids else [])
    return found


# Each way of urine: catheters, voided, nephrostomies, stents, conduit
URINE_METAVISION = {*range(226557, 226562), *range(226563, 226568), 226584}


@pytest.mark.parametrize(
    ("concept", "source", "ids"),
    [
        ("adm", "hirid", {9990002, 9990004}),
        ("alb", "miiv", {50862, 53085}),
        ("alp", "miiv", {50863, 53086}),
        ("bili", "miiv", {50885, 53089}),
        ("fgn", "sic", {344, 345}),
        ("methb", "miiv", {50814, 52144}),
        ("resp", "aumc", {8873, 8874, 12266}),
        ("tnt", "hirid", {24000538, 24000806}),
        ("urine", "aumc", {8794, 8796, 8798, 8800, 8803, 10743, 10745, 19921, 19922}),
        ("urine", "miiv", URINE_METAVISION),
    ],
)
def test_items_are_exactly(concept: str, source: str, ids: set[int | str]) -> None:
    assert _ids(concept, source) == ids


@pytest.mark.parametrize(
    ("concept", "source", "ids"),
    [
        ("lact", "hirid", {24000485, 24000732}),  # venous blood
        ("temp", "aumc", {13058, 13060, 13061, 13062}),  # rectal, axillary, oral, ear
        ("temp", "aumc", {13059, 13063}),  # groin, skin
        ("temp", "mimic", {226329, 227632, 227634}),  # cardiac output monitor, cooling device
        ("temp", "miiv", {226329, 227632, 227634, 229236}),  # the same, and the brain
        ("temp", "mimic", {3652, 3654, 3655, 6643}),  # newborns: axillary, rectal, skin
        ("abx_ind", "aumc", {6917, 7123, 8127, 8230, 8231, 8549, 14236}),
        ("abx_ind", "sic", {1401, 1439, 1451, 1456, 1486, 1577, 1978, 2146}),
        ("abx_ind", "miiv", {229059, 229061, 229064, 229587}),
    ],
)
def test_items_include(concept: str, source: str, ids: set[int | str]) -> None:
    assert _ids(concept, source) >= ids


@pytest.mark.parametrize(
    ("concept", "source", "ids"),
    [
        ("abx_ind", "hirid", {1000426, 1000760}),  # mesalazine, topiramate
        ("abx_ind", "aumc", {8268, 9138}),  # decontamination of the gut
        ("abx_ind", "mimic", set(range(90001, 90032))),  # antibiograms
        ("abx_ind", "mimic", {225838, 225844, 225857, 225882, 225896}),  # Ambisome, parasites
        ("abx_ind", "miiv", {225838, 225844, 225857, 225882, 225896}),
        ("temp", "aumc", {8659, 8662, 11889}),  # peripheral, set for the blood gas analysis
        ("urine", "mimic", {40086, 227510}),  # a drain, the residual of tube feeding
    ],
)
def test_items_leave_out(concept: str, source: str, ids: set[int | str]) -> None:
    found = _ids(concept, source)
    assert found
    assert not found & ids
