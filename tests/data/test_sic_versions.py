"""SICdb 1.0.6 and 1.0.8 on synthetic files: import, unknown cases, the patient timeline."""

from __future__ import annotations

import gzip
import logging
import struct
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, Any, cast

import polars as pl
import pytest

from pricu import attach_src, import_src, load_concepts
from pricu.config.loader import (
    SourceVersionError,
    SourceVersionWarning,
    load_concept_dict,
    load_src_cfg,
)
from pricu.config.models import ConceptClass, ConceptConfig, ItemClass, SourceConfig
from pricu.data import concepts as concepts_mod
from pricu.data.env import SourceEnv, clear_env_caches
from pricu.data.id_windows import id_windows
from pricu.data.marker import new_marker, write_marker
from pricu.data.meds import _stay_map
from pricu.data.paths import src_cfg_dir

KEYS = ["sic@1.0.6", "sic@1.0.8"]
NEW_COLUMNS: dict[str, dict[str, Any]] = {
    "cases": {
        "hospitaldischargeday": pl.Int64,
        "hospitalstaydays": pl.Int64,
        "admissionurgency": pl.Int64,
        "surgicaladmissiontype": pl.Int64,
    },
    "d_references": {
        "loinc_code": pl.String,
        "loinc_short": pl.String,
        "loinc_long": pl.String,
    },
}


@pytest.fixture(autouse=True)
def _fresh_caches() -> Iterator[None]:
    clear_env_caches("sic")
    yield
    clear_env_caches("sic")


def _cases(offsets: list[int]) -> list[dict[str, Any]]:
    """Two cases of patient 1 and one of patient 2; the second case of patient 1 ends in death."""
    ids = [(10, 1, None), (11, 1, 7200), (20, 2, None)]
    return [
        {
            "caseid": case,
            "patientid": patient,
            "icuoffset": 600,
            "timeofstay": 36600,
            "offsetofdeath": death,
            "offsetafterfirstadmission": offset,
            "hospitaldischargeday": 3,
            "hospitalstaydays": 9,
        }
        for (case, patient, death), offset in zip(ids, offsets, strict=True)
    ]


def _write_raw(folder: Path, cfg: SourceConfig, table: str, rows: list[dict[str, Any]]) -> None:
    """Write *rows* as the raw file of *table*, with all columns of its version."""
    cols = cfg.tables[table].cols
    data = {col.name: [row.get(key) for row in rows] for key, col in cols.items()}
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / f"{table}.csv.gz", "wb") as fh:
        pl.DataFrame(data).write_csv(cast(IO[bytes], fh))


def _raw_source(
    key: str, root: Path, tables: dict[str, list[dict[str, Any]]], files_of: str
) -> SourceConfig:
    """The config of *key* for *tables*, with raw files in the columns of *files_of*."""
    full = load_src_cfg(key)
    cfg = full.model_copy(update={"tables": {n: full.tables[n] for n in tables}})
    folder = src_cfg_dir(cfg, root)
    for name, rows in tables.items():
        _write_raw(folder, load_src_cfg(files_of), name, rows)
    write_marker(folder, new_marker(cfg, "raw"))
    return cfg


def _import(key: str, root: Path, tables: dict[str, list[dict[str, Any]]]) -> SourceEnv:
    """Import and attach synthetic *tables* as *key*."""
    cfg = _raw_source(key, root, tables, files_of=key)
    with pytest.warns(SourceVersionWarning):  # samples, not the full tables
        import_src(cfg, data_dir=root, verbose=False, allow_row_count_mismatch=True)
    return attach_src(cfg, data_dir=root)


REFERENCES = [
    {"referenceglobalid": 1, "referencevalue": "a", "loinc_code": "718-7", "loinc_short": "x"},
    {"referenceglobalid": 2, "referencevalue": "b", "loinc_code": "2345", "loinc_long": "y"},
]


@pytest.mark.parametrize("key", KEYS)
def test_new_columns_are_imported_for_1_0_8_only(key: str, tmp_path: Path) -> None:
    env = _import(key, tmp_path, {"cases": _cases([0, 86400, 0]), "d_references": REFERENCES})
    for table, new in NEW_COLUMNS.items():
        schema = env[table].schema
        if key == "sic@1.0.8":
            assert {name: schema[name] for name in new} == new
        else:
            assert not set(new) & set(schema)
    if key == "sic@1.0.8":
        assert env["d_references"].df["loinc_code"].to_list() == ["718-7", "2345"]
        assert env["cases"].df["hospitalstaydays"].to_list() == [9, 9, 9]


def test_1_0_6_files_do_not_import_as_1_0_8(tmp_path: Path) -> None:
    cfg = _raw_source("sic@1.0.8", tmp_path, {"cases": _cases([0, 0, 0])}, files_of="sic@1.0.6")
    with pytest.raises(SourceVersionError, match="HospitalDischargeDay"):
        import_src(cfg, data_dir=tmp_path, verbose=False, allow_row_count_mismatch=True)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("id_type", ["icustay", "patient"])
def test_rows_of_unknown_cases_are_dropped(key: str, id_type: str, tmp_path: Path) -> None:
    glucose = [
        {"id": i, "caseid": case, "laboratoryid": 348, "offset": 4200, "laboratoryvalue": 100.0}
        for i, case in enumerate([10, 20, 99])
    ]
    env = _import(key, tmp_path, {"cases": _cases([0, 86400, 0]), "laboratory": glucose})
    out = load_concepts(["glu"], env, id_type=id_type)
    ids = out.df[out.id_vars[0]].to_list()
    assert ids == ([10, 20] if id_type == "icustay" else [1, 2])


def test_offset_moves_the_patient_timeline_only(tmp_path: Path) -> None:
    """Synthetic cases that differ only in the offset of a readmission."""
    stay, patient, origins, death = {}, {}, {}, {}
    for key, offset in zip(KEYS, [0, 86400], strict=True):
        env = _import(key, tmp_path, {"cases": _cases([0, offset, 0])})
        win = id_windows(env).sort("caseid")
        stay[key] = win.select("caseid", "caseid_start", "caseid_end")
        patient[key] = win["patientid_start"].to_list()
        stays, _ = _stay_map(env, "caseid", "patientid", datetime(2000, 1, 1), None)
        origins[key] = stays["origin"].to_list()
        death[key] = load_concepts(["death_icu"], env, id_type="icustay").df

    old, new = KEYS
    day, zero = timedelta(days=1), timedelta(0)
    assert stay[old].equals(stay[new])
    assert death[old].height == 1
    assert death[old].equals(death[new])
    assert [a - b for a, b in zip(patient[old], patient[new], strict=True)] == [zero, day, zero]
    assert [b - a for a, b in zip(origins[old], origins[new], strict=True)] == [zero, day, zero]


def _float_h(case: int, item: int, hour: int, val: float, width: int) -> dict[str, Any]:
    raw = struct.pack(f"<{width}f", val, *[0.0] * (width - 1)).hex()
    row = {"id": hour, "caseid": case, "dataid": item, "offset": 600 + hour * 3600}
    return {**row, "val": val, "cnt": 1, "rawdata": f"0x{raw}"}


def _lab(n: int, item: int, value: float | None) -> dict[str, Any]:
    return {
        "id": n,
        "caseid": 10,
        "laboratoryid": item,
        "offset": 4200,
        "laboratoryvalue": value,
    }


def test_new_items_of_1_0_8(tmp_path: Path) -> None:
    """The items of 1.0.8 load, and a RASS of 0 is a value, not a gap."""
    rows = [_float_h(10, 3123, h, v, 1) for h, v in enumerate([-2.0, 0.0, 1.0])]
    rows += [_float_h(10, 3144, h, v, 60) for h, v in enumerate([4.0, 6.0], start=1)]
    rows += [_float_h(10, 3143, 3, 15.0, 60)]  # high flow is the total gas flow, not oxygen
    rows += [_float_h(10, 2283, 1, 40.0, 60), _float_h(10, 3142, 2, 50.0, 60)]
    lab = [_lab(1, 3128, 1.2)]
    tables = {"cases": _cases([0, 86400, 0]), "data_float_h": rows, "laboratory": lab}
    env = _import("sic@1.0.8", tmp_path, tables)
    rass = load_concepts(["rass"], env, id_type="icustay").df
    assert rass["rass"].to_list() == [-2.0, 0.0, 1.0]
    flow = load_concepts(["supp_o2_vent"], env, id_type="icustay").df
    assert flow["supp_o2_vent"].to_list() == [4.0, 6.0]
    inr = load_concepts(["inr_pt"], env, id_type="icustay").df
    assert inr["inr_pt"].to_list() == [1.2]
    fio2 = load_concepts(["fio2"], env, id_type="icustay").df
    assert fio2["fio2"].to_list() == [40.0, 50.0]


@pytest.mark.parametrize("key", KEYS)
def test_etco2_is_read_from_the_signals(key: str, tmp_path: Path) -> None:
    tables = {"cases": _cases([0, 86400, 0]), "data_float_h": [_float_h(10, 716, 1, 36.0, 60)]}
    env = _import(key, tmp_path, tables)
    assert load_concepts(["etco2"], env, id_type="icustay").df["etco2"].to_list() == [36.0]


@pytest.mark.parametrize("key", KEYS)
def test_units_of_laboratory_items(key: str, tmp_path: Path) -> None:
    """CRP changes from mg/dl to mg/L, an absolute cell count becomes a share of ``wbc``."""
    units = {341: "mg/dl", 295: "G/L", 301: "G/L"}
    refs = [
        {"referenceglobalid": i, "referencevalue": str(i), "referenceunit": u}
        for i, u in units.items()
    ]
    tables = {
        "cases": _cases([0, 86400, 0]),
        "d_references": refs,
        "laboratory": [_lab(1, 341, 5.0), _lab(2, 295, 0.5), _lab(3, 301, 10.0)],
    }
    env = _import(key, tmp_path, tables)
    assert load_concepts(["crp"], env, id_type="icustay").df["crp"].to_list() == [50.0]
    assert load_concepts(["basos"], env, id_type="icustay").df["basos"].to_list() == [5.0]


@pytest.mark.parametrize("key", KEYS)
def test_admission_type_from_the_referring_unit(key: str, tmp_path: Path) -> None:
    cases = _cases([0, 86400, 0])
    for case, unit in zip(cases, (742, 748, 743), strict=True):
        case["referringunit"] = unit
    env = _import(key, tmp_path, {"cases": cases})
    adm = load_concepts(["adm"], env, id_type="icustay").df.sort("caseid")
    assert adm["adm"].to_list() == ["surg", "med", "other"]


@pytest.mark.parametrize("key", KEYS)
def test_death_loads_at_the_patient_level(key: str, tmp_path: Path) -> None:
    """It loads next to other concepts, one row for the patient who died."""
    cases = _cases([0, 86400, 0])
    for case in cases:
        case["ageonadmission"] = 60
    env = _import(key, tmp_path, {"cases": cases})
    out = load_concepts(["age", "death", "death_icu"], env, id_type="patient", merge=False)
    assert sorted(out["age"].df["patientid"].to_list()) == [1, 2]
    for name in ("death", "death_icu"):
        assert out[name].df.select("patientid", name).rows() == [(1, True)]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize(("unit", "warns"), [("mmol/L", False), ("mg/dl", True), (None, False)])
def test_unexpected_units_are_reported(
    key: str,
    unit: str | None,
    warns: bool,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The unit in the reference table is checked against the units of the concept."""
    tables = {
        "cases": _cases([0, 86400, 0]),
        "d_references": [
            {"referenceglobalid": 465, "referencevalue": "Lactate", "referenceunit": unit}
        ],
        "laboratory": [_lab(1, 465, 2.0)],
    }
    env = _import(key, tmp_path, tables)
    with caplog.at_level(logging.WARNING, logger="pricu"):
        out = load_concepts(["lact"], env, id_type="icustay").df
    assert out.columns == ["caseid", "time", "lact"]
    assert out["lact"].to_list() == [2.0]
    assert any("not all units" in r.getMessage() for r in caplog.records) is warns


@pytest.mark.parametrize("key", KEYS)
def test_numeric_items_are_loaded_with_their_unit(key: str) -> None:
    family, version = key.split("@")
    without = [
        name
        for name, cncpt in load_concept_dict().items()
        if cncpt.class_ == ConceptClass.NUM
        for item in cncpt.items_for_source(family, version)
        if item.table in ("laboratory", "data_float_h") and item.class_ != ItemClass.SIC
    ]
    assert without == []


@pytest.mark.parametrize(("other", "value"), [("mg/dl", None), ("None", 2.0)])
@pytest.mark.parametrize("key", KEYS)
def test_units_of_missing_values_are_not_reported(
    key: str, other: str, value: float | None, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Rows without a value do not count, nor does the text ``None`` for "no unit"."""
    refs = [
        {"referenceglobalid": i, "referencevalue": "Lactate", "referenceunit": u}
        for i, u in ((657, "mmol/L"), (465, other))
    ]
    tables = {
        "cases": _cases([0, 86400, 0]),
        "d_references": refs,
        "laboratory": [_lab(1, 657, 2.0), _lab(2, 465, value)],
    }
    env = _import(key, tmp_path, tables)
    with caplog.at_level(logging.WARNING, logger="pricu"):
        out = load_concepts(["lact"], env, id_type="icustay").df
    assert out["lact"].to_list() == [2.0]
    assert not [r for r in caplog.records if "unit" in r.getMessage()]


@pytest.mark.parametrize("key", KEYS)
def test_units_of_yes_no_concepts_are_not_checked(
    key: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    units = [(1, "a", "ml"), (2, "b", "mg")]
    refs = [{"referenceglobalid": i, "referencevalue": n, "referenceunit": u} for i, n, u in units]
    rows = [_float_h(10, 1, 1, 1.0, 60), _float_h(10, 2, 1, 1.0, 60)]
    tables = {"cases": _cases([0, 86400, 0]), "d_references": refs, "data_float_h": rows}
    env = _import(key, tmp_path, tables)
    item = {"ids": [1, 2], "table": "data_float_h", "sub_var": "dataid", "class": "sic_itm"}
    sources = {"sic": [{**item, "callback": "transform_fun(set_val(TRUE))"}]}
    flag = ConceptConfig.model_validate(
        {"name": "flag", "description": "", "class": "lgl_cncpt", "sources": sources}
    )
    monkeypatch.setattr(concepts_mod, "load_concept_cfg", lambda name, *a, **k: flag)
    with caplog.at_level(logging.WARNING, logger="pricu"):
        out = concepts_mod.load_concept("flag", env)
    assert out.df["flag"].to_list() == [True]
    assert not [r for r in caplog.records if "unit" in r.getMessage()]


@pytest.mark.parametrize("key", KEYS)
def test_row_count_of_the_minute_table_is_checked(key: str, tmp_path: Path) -> None:
    tables = {"cases": _cases([0, 86400, 0]), "data_float_h": [_float_h(10, 708, 1, 80.0, 60)]}
    _import(key, tmp_path, tables)
    with pytest.raises(SourceVersionError, match="data_float_m.* has 1 input rows"):
        import_src(key, tables=["data_float_m"], data_dir=tmp_path, verbose=False)


def test_new_items_are_not_offered_for_1_0_6() -> None:
    concepts = load_concept_dict()
    for name in ("rass", "inr_pt", "supp_o2_vent"):
        assert concepts[name].has_items("sic", "1.0.8")
        assert not concepts[name].has_items("sic", "1.0.6")


def test_sicdb_has_no_prothrombin_time_in_seconds() -> None:
    """The item that ricu uses for ``pt`` is the thrombin time."""
    assert not any(src.startswith("sic") for src in load_concept_dict()["pt"].sources or {})


def test_high_flow_oxygen_only_adds_to_fio2() -> None:
    """The list for 1.0.8 replaces the plain one, so it must repeat its items."""
    concept = load_concept_dict()["fio2"]
    old, new = (
        {(i.table, n) for i in concept.items_for_source("sic", v) for n in i.ids or []}
        for v in ("1.0.6", "1.0.8")
    )
    assert new - old == {("data_float_h", 3140), ("data_float_h", 3142)}
    assert old < new
