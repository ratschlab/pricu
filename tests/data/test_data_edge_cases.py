"""Edge cases of exclusion ids, AUMC / MIMIC unit strings and MEDS bin modes.

Covers exclusion id normalisation, the unit-string regexes of the AUMC / MIMIC
callbacks, and the MEDS export's rejection of ``BinMode.RAW``. Synthetic data only.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.core.tables import BinMode, IdTable
from pricu.data import meds as mx
from pricu.data.callbacks.aumc import aumc_rate_expand
from pricu.data.callbacks.mimic import _mimic_normalize_units
from pricu.data.exclusion import Exclusion, apply_exclusions

H = timedelta(hours=1)
DUR = pl.Duration("us")


# --- exclusion ids are normalised (cast) before they are deduplicated -------


def _cohort() -> IdTable:
    return IdTable(pl.DataFrame({"stay": [1, 2, 3], "x": [0, 0, 0]}), id_vars=["stay"])


def test_exclusion_spellings_collapsing_on_cast_count_one_stay_once() -> None:
    ex = Exclusion("dup", pl.DataFrame({"stay": ["1", "01"]}))
    included, att = apply_exclusions(_cohort(), [ex])
    row = att.row(0, named=True)
    assert sorted(included.df["stay"].to_list()) == [2, 3]
    assert row["incl_n"] == 2
    assert row["excl_n"] == 1  # Equivalent IDs exclude the same stay.
    assert row["excl_n_total"] == 1  # Count unique normalized IDs.


def test_exclusion_plain_duplicates_control() -> None:
    ex = Exclusion("dup", pl.DataFrame({"stay": [1, 1]}))
    _included, att = apply_exclusions(_cohort(), [ex])
    assert att.row(0, named=True)["excl_n"] == 1


def test_exclusion_float_spellings_collapsing_on_cast_count_once() -> None:
    ex = Exclusion("dup", pl.DataFrame({"stay": [1.0, 1.4, 2.0]}))
    included, att = apply_exclusions(_cohort(), [ex])
    row = att.row(0, named=True)
    assert included.df["stay"].to_list() == [3]
    assert (row["incl_n"], row["excl_n"], row["excl_n_total"]) == (1, 2, 2)


def test_exclusion_uncastable_ids_are_dropped_and_not_counted() -> None:
    # IDs that fail integer conversion cannot match a stay and do not count toward
    # the total. Valid IDs outside the cohort still count.
    ex = Exclusion("bad", pl.DataFrame({"stay": ["abc", "2", "99", "02"]}))
    included, att = apply_exclusions(_cohort(), [ex])
    row = att.row(0, named=True)
    assert sorted(included.df["stay"].to_list()) == [1, 3]
    assert (row["incl_n"], row["excl_n"], row["excl_n_total"]) == (2, 1, 2)


def test_exclusion_later_step_does_not_recount_removed_stays() -> None:
    steps = [
        Exclusion("a", pl.DataFrame({"stay": ["1", "01"]})),
        Exclusion("b", pl.DataFrame({"stay": ["01", "2"]})),
    ]
    _included, att = apply_exclusions(_cohort(), steps)
    assert att["excl_n"].to_list() == [1, 1]
    assert att["incl_n"].to_list() == [2, 1]


# --- unit strings: (unit|units|IE) / (unit|units|UNIT|UNITS|_U) -> U ----------
#
# Expected values come from R on these synthetic strings. ricu's aumc_rate_expand() and
# mimic_*_rate_no_weight() use sub(regex, "U", x, ignore.case = TRUE), a POSIX extended
# regex that replaces only the first leftmost-longest match. The MIMIC step applies only
# to strings matching the narrower guard grepl("(unit|units)", ignore.case = TRUE).

# (input unit, unit after aumc_rate_expand); "/min" is appended when missing.
AUMC_UNITS = [
    ("unit", "U/min"),
    ("units", "U/min"),
    ("Unit", "U/min"),
    ("Units", "U/min"),
    ("UNIT", "U/min"),
    ("UNITS", "U/min"),
    ("IE", "U/min"),
    ("ie", "U/min"),
    ("units/min", "U/min"),
    ("Units/min", "U/min"),
    ("UNITS/min", "U/min"),
    ("unit/min", "U/min"),
    ("Unit/min", "U/min"),
    ("UNIT/min", "U/min"),
    ("IE/min", "U/min"),
    ("milliunits/min", "milliU/min"),
    ("milliUnits", "milliU/min"),
    ("mIE", "mU/min"),
    ("munits/min", "mU/min"),
    ("_U/min", "_U/min"),  # "_U" is not an AUMC alternative
    ("units_U/min", "U_U/min"),  # only the first match is replaced
    ("IE units/min", "U units/min"),
    ("mg", "mg/min"),
]

MIMIC_UNITS = [
    ("units/min", "U/min"),
    ("Units/min", "U/min"),
    ("UNITS/min", "U/min"),
    ("unit/min", "U/min"),
    ("Unit/min", "U/min"),
    ("UNIT/min", "U/min"),
    ("units", "U"),
    ("Units", "U"),
    ("UNITS", "U"),
    ("unit", "U"),
    ("Unit", "U"),
    ("UNIT", "U"),
    ("milliunits/min", "milliU/min"),
    ("milliUnits/min", "milliU/min"),
    ("munits/min", "mU/min"),
    ("_U/min", "_U/min"),  # guard needs "unit(s)", so "_U" alone is untouched
    # "_U" (any case) is leftmost here and replaced before the later "units"
    ("dose_u units/min", "doseU units/min"),
    ("DOSE_U UNITS/min", "DOSEU UNITS/min"),
    ("units_U/min", "U_U/min"),  # only the first match is replaced
    ("unitsunits/min", "Uunits/min"),
    ("IE/min", "IE/min"),  # "IE" is not a MIMIC alternative
    ("mg/min", "mg/min"),
]


def test_aumc_rate_expand_unit_spellings_match_r() -> None:
    n = len(AUMC_UNITS)
    df = pl.DataFrame(
        {
            "id": [1] * n,
            "start": [timedelta(0)] * n,
            "stop": [timedelta(0)] * n,
            "val": [float(i) for i in range(n)],
            "unit": [u for u, _ in AUMC_UNITS],
            "rate": ["min"] * n,
        },
        schema_overrides={"start": DUR, "stop": DUR},
    )
    out = aumc_rate_expand(
        df,
        val_var="val",
        unit_var="unit",
        rate_uom="rate",
        stop_var="stop",
        interval=H,
        index_var="start",
        id_var="id",
    )
    assert out is not None
    got = dict(zip(out["val"].to_list(), out["unit"].to_list(), strict=True))
    assert got == {float(i): expected for i, (_, expected) in enumerate(AUMC_UNITS)}


def test_mimic_normalize_units_unit_spellings_match_r() -> None:
    df = pl.DataFrame({"val": [1.0] * len(MIMIC_UNITS), "unit": [u for u, _ in MIMIC_UNITS]})
    out = _mimic_normalize_units(df, "val", "unit")
    assert out["unit"].to_list() == [expected for _, expected in MIMIC_UNITS]


# --- MEDS export rejects BinMode.RAW ---------------------------------------------

_NO_ENV: Any = None  # Invalid bin modes are rejected before the source is used.


def test_meds_export_unknown_bin_mode_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a valid BinMode"):
        mx.export_meds(["hr"], _NO_ENV, tmp_path, bin_mode="weekly")  # type: ignore[arg-type]


@pytest.mark.parametrize("bin_mode", [BinMode.RAW, "raw"])
def test_meds_export_rejects_raw_bin_mode(tmp_path: Path, bin_mode: Any) -> None:
    with pytest.raises(ValueError, match=r"(?i)raw.*LEFT, RIGHT or IRREGULAR"):
        mx.export_meds(["hr"], _NO_ENV, tmp_path, bin_mode=bin_mode)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("bin_mode", [BinMode.LEFT, BinMode.RIGHT, BinMode.IRREGULAR])
def test_meds_export_other_bin_modes_pass_the_guard(tmp_path: Path, bin_mode: BinMode) -> None:
    # The accepted mode reaches source access, where the fake environment raises.
    with pytest.raises(AttributeError):
        mx.export_meds(["hr"], _NO_ENV, tmp_path, bin_mode=bin_mode)
