"""SICdb time frame: ICU-anchored stays, the patient timeline, durations.

SICdb times are seconds since the case's first admission to a ward. Stays
start at the ICU admission (``icuoffset``); ``offsetafterfirstadmission``
places each case on its patient's timeline. All tables are synthetic.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from pricu.config.loader import load_src_cfg
from pricu.data import id_windows as id_windows_mod
from pricu.data.adapters import SicAdapter
from pricu.data.callbacks.sic import sic_dur
from pricu.data.concepts import _change_id
from pricu.data.env import SourceEnv


def _mins(values: list[int | None]) -> list[timedelta | None]:
    return [None if v is None else timedelta(minutes=v) for v in values]


@pytest.fixture
def env(tmp_path: Path) -> SourceEnv:
    cases = pl.DataFrame(
        {
            "caseid": [10, 11, 20, 30, 31],
            "patientid": [1, 1, 2, 3, 3],
            "icuoffset": [600, 0, 90, 120, 60],
            "timeofstay": [7200, 3600, 30, 600, 900],
            "offsetofdeath": [None, 3000, None, 500, 830],
            # Case 30 lacks the offset (counts as 0); cases 30 and 31 share it.
            "offsetafterfirstadmission": [0, 86400, 0, None, 0],
        },
        schema_overrides={"offsetofdeath": pl.Int64, "offsetafterfirstadmission": pl.Int64},
    )
    (tmp_path / "sic").mkdir()
    cases.write_parquet(tmp_path / "sic" / "cases.parquet")
    id_windows_mod.clear_id_caches("sic")
    yield SourceEnv(load_src_cfg("sic"), data_dir=tmp_path)
    id_windows_mod.clear_id_caches("sic")


def test_id_windows(env: SourceEnv) -> None:
    win = id_windows_mod.id_windows(env).sort("caseid")
    assert win.columns == [
        "caseid",
        "caseid_start",
        "caseid_end",
        "patientid",
        "patientid_start",
        "patientid_end",
    ]
    assert win["caseid_start"].to_list() == _mins([0, 0, 0, 0, 0])
    # (timeofstay - icuoffset) / 60, rounded down: case 20 ends before its ICU
    # admission and keeps that negative end.
    assert win["caseid_end"].to_list() == _mins([110, 60, -1, 8, 14])
    # -(offset + icuoffset) / 60, rounded down.
    assert win["patientid_start"].to_list() == _mins([-10, -1440, -2, -2, -1])
    # Latest death over the patient's cases, on the patient's timeline.
    assert win["patientid_end"].to_list() == _mins([1480, 50, None, 11, 12])


def test_normalize_time_shifts_by_icu_admission(env: SourceEnv) -> None:
    adapter = SicAdapter(env.config)
    df = pl.DataFrame({"caseid": [10, 10, 10, 10, 20], "offset": [599, 600, 659, 0, 0]})
    out = adapter.normalize_time(df, ["offset"], "caseid", env)
    assert out.columns == ["caseid", "offset"]
    # floor((offset - icuoffset) / 60): one second before ICU admission is minute -1.
    assert out["offset"].to_list() == _mins([-1, 0, 0, -10, -2])


def test_tables_load_by_case(env: SourceEnv) -> None:
    adapter = SicAdapter(env.config)
    assert adapter.load_id_var(["id", "caseid", "patientid", "offset"]) == "caseid"
    assert adapter.load_id_var(["patientid", "offset"]) is None
    assert adapter.uses_id_windows_for_id_map


def test_origins(env: SourceEnv) -> None:
    adapter = SicAdapter(env.config)
    case = adapter.compute_origin(env, "caseid").sort("caseid")
    assert case["__origin__"].to_list() == [600, 0, 90, 120, 60]
    patient = adapter.compute_origin(env, "patientid").sort("patientid")
    assert patient["patientid"].to_list() == [1, 2, 3]
    assert patient["__origin__"].to_list() == [0, 0, 0]


def test_downgrade_to_patient(env: SourceEnv) -> None:
    df = pl.DataFrame(
        {"caseid": [11, 20, 10], "offset": _mins([5, 0, -1]), "val": [1.0, 2.0, 3.0]},
        schema_overrides={"offset": pl.Duration("us")},
    )
    adapter = SicAdapter(env.config)
    out = _change_id(df, "caseid", "patientid", ["offset"], env, adapter, env.config, "offset")
    assert out.columns == ["offset", "val", "patientid"]
    # Ordered by case; each time moves by the case's start on the patient timeline.
    assert out["patientid"].to_list() == [1, 1, 2]
    assert out["val"].to_list() == [3.0, 1.0, 2.0]
    assert out["offset"].to_list() == _mins([9, 1445, 2])


def test_sic_dur_merges_touching_segments() -> None:
    df = pl.DataFrame(
        {
            "caseid": [1, 1, 1, 1, 1, 2],
            "offset": _mins([10, 0, 15, 40, 60, 5]),
            "offsetdrugend": _mins([20, 10, 25, 50, None, 6]),
            "val": [None] * 6,
        },
        schema_overrides={
            "offset": pl.Duration("us"),
            "offsetdrugend": pl.Duration("us"),
            "val": pl.Duration("us"),
        },
    )
    out = sic_dur(df, val_var="val", stop_var="offsetdrugend", index_var="offset", id_var="caseid")
    assert out is not None
    assert out.columns == ["caseid", "offset", "val"]
    assert out["caseid"].to_list() == [1, 1, 1, 2]
    # Touching (10 -> 10) and overlapping (15 < 20) rows form one infusion; a
    # gap opens a new one; a missing end counts as the start.
    assert out["offset"].to_list() == _mins([0, 40, 60, 5])
    assert out["val"].to_list() == _mins([25, 10, 0, 1])


def test_id_windows_death_from_case_without_icu_offset(tmp_path: Path) -> None:
    # Case A reports the death but lacks icuoffset. Case B has icuoffset and no
    # death. The patient's end still comes from A's death.
    cases = pl.DataFrame(
        {
            "caseid": [1, 2],
            "patientid": [1, 1],
            "icuoffset": [None, 120],
            "timeofstay": [3000, 3000],
            "offsetofdeath": [5000, None],
            "offsetafterfirstadmission": [0, 0],
        },
        schema_overrides={
            "icuoffset": pl.Int64,
            "offsetofdeath": pl.Int64,
            "offsetafterfirstadmission": pl.Int64,
        },
    )
    (tmp_path / "sic").mkdir()
    cases.write_parquet(tmp_path / "sic" / "cases.parquet")
    id_windows_mod.clear_id_caches("sic")
    try:
        win = id_windows_mod.id_windows(SourceEnv(load_src_cfg("sic"), data_dir=tmp_path))
    finally:
        id_windows_mod.clear_id_caches("sic")
    win = win.sort("caseid")
    assert win["patientid_end"].to_list() == _mins([None, 81])


def _binned_sic_dur(interval_min: int) -> pl.DataFrame:
    # Rate segments 0-61 and 110-180 min of one stay, binned to the loading
    # interval's grid (rounded down) before the callback runs, as the loader does.
    starts, ends = [0, 110], [61, 180]
    df = pl.DataFrame(
        {
            "caseid": [1, 1],
            "offset": _mins([s // interval_min * interval_min for s in starts]),
            "offsetdrugend": _mins([e // interval_min * interval_min for e in ends]),
            "val": [None, None],
        },
        schema_overrides={
            "offset": pl.Duration("us"),
            "offsetdrugend": pl.Duration("us"),
            "val": pl.Duration("us"),
        },
    )
    out = sic_dur(df, val_var="val", stop_var="offsetdrugend", index_var="offset", id_var="caseid")
    assert out is not None
    return out


def test_sic_dur_merges_segments_that_touch_on_a_coarse_grid() -> None:
    # Hourly grid: the first segment ends at 60 and the second starts at 60, so
    # they touch and form one infusion.
    out = _binned_sic_dur(60)
    assert out["offset"].to_list() == _mins([0])
    assert out["val"].to_list() == _mins([180])


def test_sic_dur_keeps_segments_apart_on_a_fine_grid() -> None:
    # One-minute grid: a gap separates the segments, so they stay two infusions.
    out = _binned_sic_dur(1)
    assert out["offset"].to_list() == _mins([0, 110])
    assert out["val"].to_list() == _mins([61, 70])
