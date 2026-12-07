"""Unit conversion for ``unt_cncpt`` concepts (R's ``align_units``).

The expected factors were checked against R's *units* 0.8.7 (udunits2), the
package CRAN ricu 0.6.3 uses, with ``units::install_unit("uur", "1 hour")``
and ``units::install_unit("dag", "1 day")`` as attaching AUMC does.
"""

from __future__ import annotations

import polars as pl
import pytest

from pricu.config.loader import load_src_cfg
from pricu.data.units import align_units, parse_unit_mapping, unit_conversion_factor

AUMC_UNITS = parse_unit_mapping([("uur", "1 hour"), ("dag", "1 day")])


@pytest.mark.parametrize(
    ("unit", "factor"),
    [
        ("ml/min", 60.0),
        ("mL/min", 60.0),
        ("ml/minute", 60.0),
        ("ml/minutes", 60.0),
        ("ml/hr", 1.0),
        ("mL/hr", 1.0),
        ("ml/h", 1.0),
        ("ml/hour", 1.0),
        ("mL/hour", 1.0),
        ("ml/hours", 1.0),
        ("ml / hr", 1.0),
        ("ml/sec", 3600.0),
        ("ml/secs", 3600.0),
        ("ml/s", 3600.0),
        ("ml/ms", 3_600_000.0),
        ("ml/day", 1 / 24),
        ("ml/d", 1 / 24),
        ("ml/week", 1 / 168),
        ("l/hr", 1000.0),
        ("L/min", 60_000.0),
        ("liter/hour", 1000.0),
        ("milliliter/hour", 1.0),
        ("cc/hr", 1.0),
        ("dl/hr", 100.0),
        ("cl/hr", 10.0),
        ("ul/hr", 1e-3),
        ("µl/hr", 1e-3),
    ],
)
def test_convertible_to_ml_per_hr(unit: str, factor: float) -> None:
    assert unit_conversion_factor(unit, "ml/hr") == pytest.approx(factor)


@pytest.mark.parametrize(
    "unit",
    [
        "ml/Hr",  # udunits symbols are case sensitive
        "ml/MIN",
        "ml/hrs",
        "ml/mins",
        "ml/m",  # metre
        "ml",
        "hr",
        "mg/min",
        "mcg/min",
        "ml/kg/min",
        "druppel/uur",
        "ml/uur",  # AUMC's uur is only known with the source's unit_mapping
        "NA/min",  # R's paste0(NA, "/min")
        "ml/NA",
        "",
        None,
    ],
)
def test_not_convertible_to_ml_per_hr(unit: str | None) -> None:
    assert unit_conversion_factor(unit, "ml/hr") is None


@pytest.mark.parametrize(
    ("unit", "factor"),
    [("ml/uur", 1.0), ("ml/dag", 1 / 24), ("ml/min", 60.0), ("druppel/uur", None)],
)
def test_source_unit_mapping(unit: str, factor: float | None) -> None:
    got = unit_conversion_factor(unit, "ml/hr", AUMC_UNITS)
    assert got == (pytest.approx(factor) if factor is not None else None)


@pytest.mark.parametrize(
    ("unit", "target", "factor"),
    [("ug/min", "mg/hr", 0.06), ("mg/min", "mg/hr", 60.0), ("g/hr", "mg/hr", 1000.0)],
)
def test_mass_rates(unit: str, target: str, factor: float) -> None:
    assert unit_conversion_factor(unit, target) == pytest.approx(factor)


def test_aumc_config_unit_mapping() -> None:
    cfg = load_src_cfg("aumc")
    assert [(m.symbol, m.definition) for m in cfg.unit_mapping] == [
        ("uur", "1 hour"),
        ("dag", "1 day"),
    ]
    assert load_src_cfg("mimic_demo").unit_mapping == []


def test_parse_unit_mapping_skips_invalid_entries() -> None:
    extra = parse_unit_mapping([("uur", "1 hour"), ("bad", "x hour"), ("odd", "2 furlong")])
    assert set(extra) == {"uur"}


def test_align_units_converts_and_removes() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "val": [1.0, 2.0, 3.0, 4.0, None, 6.0],
            "unit": ["ml/min", "ml/hr", "druppel/uur", None, "ml/hr", "ml/uur"],
        }
    )
    out = align_units(df, "val", "unit", "ml/hr", AUMC_UNITS)

    assert out["id"].to_list() == [1, 2, 6]
    assert out["val"].to_list() == pytest.approx([60.0, 2.0, 6.0])
    assert out["unit"].to_list() == ["ml/hr"] * 3


def test_align_units_without_convertible_rows() -> None:
    df = pl.DataFrame({"val": [1.0, 2.0], "unit": ["druppel/uur", None]})
    assert align_units(df, "val", "unit", "ml/hr").is_empty()
    assert align_units(df.drop("unit"), "val", None, "ml/hr").is_empty()
    assert align_units(df.clear(), "val", "unit", "ml/hr").is_empty()
