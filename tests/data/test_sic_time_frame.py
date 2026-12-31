"""SICdb time frame: ICU-anchored stays, the patient timeline, durations.

SICdb times are seconds since the case's first admission to a ward. Stays
start at the ICU admission (``icuoffset``); ``offsetafterfirstadmission``
places each case on its patient's timeline. All tables are synthetic.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from pricu.config.loader import load_src_cfg
from pricu.data import id_windows as id_windows_mod
from pricu.data.adapters import SicAdapter
from pricu.data.callbacks.sic import sic_death, sic_dur
from pricu.data.concepts import _change_id, load_concept
from pricu.data.env import SourceEnv
from pricu.data.paths import version_data_dir

VERSIONS = ["1.0.6", "1.0.8"]


@pytest.fixture(params=VERSIONS)
def version(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _sic_env(tmp_path: Path, version: str, cases: pl.DataFrame) -> SourceEnv:
    """The source of one SICdb version, holding only *cases*."""
    folder = version_data_dir("sic", version, tmp_path)
    folder.mkdir(parents=True)
    cases.write_parquet(folder / "cases.parquet")
    id_windows_mod.clear_id_caches("sic")
    return SourceEnv(load_src_cfg(f"sic@{version}"), data_dir=tmp_path)


def _mins(values: list[int | None]) -> list[timedelta | None]:
    return [None if v is None else timedelta(minutes=v) for v in values]


@pytest.fixture
def env(tmp_path: Path, version: str) -> Iterator[SourceEnv]:
    cases = pl.DataFrame(
        {
            "caseid": [10, 11, 20, 30, 31],
            "patientid": [1, 1, 2, 3, 3],
            "icuoffset": [600, 0, 90, 120, 60],
            "timeofstay": [7200, 3600, 30, 600, 900],
            "offsetofdeath": [None, 3000, None, 500, 830],
            # A missing offset counts as 0, so two cases of one patient share it.
            "offsetafterfirstadmission": [0, 86400, 0, None, 0],
            "heartsurgerybeginoffset": [None] * 5,
            "heartsurgeryendoffset": [None] * 5,
        },
        schema_overrides={
            "offsetofdeath": pl.Int64,
            "offsetafterfirstadmission": pl.Int64,
            "heartsurgerybeginoffset": pl.Int64,
            "heartsurgeryendoffset": pl.Int64,
        },
    )
    yield _sic_env(tmp_path, version, cases)
    id_windows_mod.clear_id_caches("sic")


def test_los_icu_is_the_length_of_the_icu_window(env: SourceEnv) -> None:
    """The time before the ICU does not count; case 20 ends before its ICU admission."""
    los = load_concept("los_icu", env).df
    days = dict(zip(los["caseid"].to_list(), los["los_icu"].to_list(), strict=True))
    minutes = {10: 110, 11: 60, 30: 8, 31: 14}
    assert days == pytest.approx({case: m / 1440 for case, m in minutes.items()})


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
    # Floor (timeofstay - icuoffset) / 60 and keep negative ICU-relative ends.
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
    # Floor (offset - icuoffset) / 60 so fractional minutes before admission stay negative.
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


@pytest.mark.parametrize(
    ("concept", "per_case", "per_patient"),
    [
        ("admission_id", [10, 11, 20, 30, 31], [10, 20, 30]),
        ("patient_id", [1, 1, 2, 3, 3], [1, 2, 3]),
        ("hospital_id", [1] * 5, [1] * 3),
    ],
)
def test_ids_as_values(
    env: SourceEnv, concept: str, per_case: list[int], per_patient: list[int]
) -> None:
    """The table is loaded by case, also for a patient. Per patient, the lowest value counts."""
    out = load_concept(concept, env)
    assert (out.id_vars, out.columns) == (["caseid"], ["caseid", concept])
    assert sorted(out.df.rows()) == list(zip([10, 11, 20, 30, 31], per_case, strict=True))
    out = load_concept(concept, env, id_type="patient")
    assert (out.id_vars, out.columns) == (["patientid"], ["patientid", concept])
    assert sorted(out.df.rows()) == list(zip([1, 2, 3], per_patient, strict=True))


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
    # Merge touching or overlapping segments and start a new infusion after a gap.
    # Use the start for a missing end.
    assert out["offset"].to_list() == _mins([0, 40, 60, 5])
    assert out["val"].to_list() == _mins([25, 10, 0, 1])


def test_id_windows_death_from_case_without_icu_offset(tmp_path: Path, version: str) -> None:
    # A case with a death sets the patient's end even when its ICU offset is missing.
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
    try:
        win = id_windows_mod.id_windows(_sic_env(tmp_path, version, cases))
    finally:
        id_windows_mod.clear_id_caches("sic")
    win = win.sort("caseid")
    assert win["patientid_end"].to_list() == _mins([None, 81])


def _binned_sic_dur(interval_min: int) -> pl.DataFrame:
    # Floor the rate segments to the loading grid before the callback, as the loader does.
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
    out: pl.DataFrame | None = sic_dur(
        df, val_var="val", stop_var="offsetdrugend", index_var="offset", id_var="caseid"
    )
    assert out is not None
    return out


def test_sic_dur_merges_segments_that_touch_on_a_coarse_grid() -> None:
    # Hourly binning makes the segments touch and form one infusion.
    out = _binned_sic_dur(60)
    assert out["offset"].to_list() == _mins([0])
    assert out["val"].to_list() == _mins([180])


def test_sic_dur_keeps_segments_apart_on_a_fine_grid() -> None:
    # Minute binning preserves the gap and keeps the infusions separate.
    out = _binned_sic_dur(1)
    assert out["offset"].to_list() == _mins([0, 110])
    assert out["val"].to_list() == _mins([61, 70])


H = 3600


def _death_env(tmp_path: Path, version: str) -> SourceEnv:
    # Times are raw seconds of the case's frame. Readmissions carry an offset from the
    # first admission. Every stay ends at timeofstay.
    cases = pl.DataFrame(
        {
            "caseid": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "patientid": [1, 2, 3, 3, 4, 5, 6, 7, 8],
            "icuoffset": [600, 0, 300, 0, 120, 0, 0, 0, 0],
            "timeofstay": [7200, 3600, 3600, 3600, 3000, 3600, 3600, 5400, 5430],
            "offsetofdeath": [
                7200 + 71 * H + 3570,  # just below the post-discharge cutoff
                3600 + 72 * H,  # exactly at the post-discharge cutoff
                3600 + 73 * H,  # readmission with death after the cutoff
                3600 + 71 * H,  # readmission with death before the cutoff
                2500,  # during the stay
                None,  # no death
                3600 + 71 * H,  # first admission with death before the cutoff
                5400 + 72 * H,  # exactly at the cutoff after a mid-hour discharge
                5430 + 72 * H - 10,  # just below the cutoff after a mid-minute discharge
            ],
            "offsetafterfirstadmission": [0, 0, 30 * 86400, 30 * 86400, 0, 0, 0, 0, 0],
        },
        schema_overrides={
            "icuoffset": pl.Int64,
            "offsetofdeath": pl.Int64,
            "offsetafterfirstadmission": pl.Int64,
        },
    )
    return _sic_env(tmp_path, version, cases)


def test_sic_death_within_72h_of_discharge(tmp_path: Path, version: str) -> None:
    env = _death_env(tmp_path, version)
    try:
        # Use raw death times for the cutoff because loading shifts and bins them.
        df = pl.DataFrame(
            {
                "caseid": [1, 2, 3, 4, 5, 6, 7, 8, 9],
                "offsetofdeath": _mins([0] * 9),
                "offsetafterfirstadmission": _mins([0] * 9),
                "timeofstay": [7200, 3600, 3600, 3600, 3000, 3600, 3600, 5400, 5430],
            },
            schema_overrides={"offsetofdeath": pl.Duration("us")},
        )
        out = sic_death(
            df,
            val_var="timeofstay",
            adm_time="offsetafterfirstadmission",
            index_var="offsetofdeath",
            id_var="caseid",
            env=env,
        )
    finally:
        id_windows_mod.clear_id_caches("sic")
    assert out is not None
    assert out["caseid"].to_list() == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert out["timeofstay"].to_list() == [
        True,
        False,
        False,
        True,
        True,
        False,
        True,
        False,
        True,
    ]


def test_sic_death_at_the_patient_level(tmp_path: Path, version: str) -> None:
    """True if the patient died within 72 hours of any stay, whichever case the row is from."""
    env = _death_env(tmp_path, version)
    try:
        df = pl.DataFrame(
            {
                "patientid": [1, 2, 3, 3, 5, 6],
                "offsetofdeath": _mins([10] * 6),
                "timeofstay": [7200, 3600, 3600, 3600, 3600, 3600],
            },
            schema_overrides={"offsetofdeath": pl.Duration("us")},
        )
        out = sic_death(
            df, val_var="timeofstay", index_var="offsetofdeath", id_var="patientid", env=env
        )
    finally:
        id_windows_mod.clear_id_caches("sic")
    assert out is not None
    assert out["patientid"].to_list() == [1, 2, 3, 3, 5, 6]
    assert out["timeofstay"].to_list() == [True, False, True, True, False, True]
