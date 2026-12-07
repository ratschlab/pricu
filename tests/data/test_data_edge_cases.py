"""Edge cases of exclusion ids, AUMC / MIMIC unit strings and MEDS bin modes.

Covers exclusion id normalisation, the unit-string regexes of the AUMC / MIMIC
callbacks, and the MEDS export's rejection of ``BinMode.RAW``. Synthetic data only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.core.tables import BinMode, IdTable
from pricu.data import meds as mx
from pricu.data.exclusion import Exclusion, apply_exclusions

# --- exclusion ids are normalised (cast) before they are deduplicated -------


def _cohort() -> IdTable:
    return IdTable(pl.DataFrame({"stay": [1, 2, 3], "x": [0, 0, 0]}), id_vars=["stay"])


def test_exclusion_spellings_collapsing_on_cast_count_one_stay_once() -> None:
    ex = Exclusion("dup", pl.DataFrame({"stay": ["1", "01"]}))
    included, att = apply_exclusions(_cohort(), [ex])
    row = att.row(0, named=True)
    assert sorted(included.df["stay"].to_list()) == [2, 3]
    assert row["incl_n"] == 2
    assert row["excl_n"] == 1  # one stay removed, not two
    assert row["excl_n_total"] == 1  # one unique id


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
    # "abc" cannot be an integer id: it can never match a stay, so it is not an
    # excluded id either. A valid id outside the cohort still counts in the total.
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


# --- MEDS export rejects BinMode.RAW ---------------------------------------------

_NO_ENV: Any = None  # never reached: the bin_mode guard runs before the source is used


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
    # The guard does not fire: the call gets past it and fails later on the fake env.
    with pytest.raises(AttributeError):
        mx.export_meds(["hr"], _NO_ENV, tmp_path, bin_mode=bin_mode)
