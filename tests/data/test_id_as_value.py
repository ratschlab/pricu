"""Concepts whose value is an ID of the source, such as ``admission_id``.

The ID column identifies the rows, and a change of the ID level replaces it. The value has a
column of its own, so every table has the requested ID and the value, at each level.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_concept_cfg, load_src_cfg
from pricu.config.models import ItemConfig
from pricu.core.tables import BinMode, IdTable
from pricu.data import concepts
from pricu.data import id_windows as id_windows_mod
from pricu.data.adapters import get_adapter
from pricu.data.concepts import _change_id, load_concept, load_concepts, load_item
from pricu.data.env import SourceEnv
from pricu.data.paths import version_data_dir

DAY = timedelta(days=1)
T0 = datetime(2150, 1, 1)


@pytest.fixture
def env(tmp_path: Path) -> SourceEnv:
    """Patient 1 has admission 10 with two stays and admission 11 without one, patient 2 has 20."""
    tables = {
        "patients": pl.DataFrame(
            {"subject_id": [1, 2], "anchor_age": [60, 70], "anchor_year": [2150, 2150]}
        ).with_columns(dod=pl.lit(None, pl.Datetime("us"))),
        "admissions": pl.DataFrame(
            {
                "subject_id": [1, 1, 2],
                "hadm_id": [11, 10, 20],
                "admittime": [T0 + 30 * DAY, T0, T0 + 5 * DAY],
                "dischtime": [T0 + 33 * DAY, T0 + 9 * DAY, T0 + 8 * DAY],
            }
        ).with_columns(
            pl.lit(None, pl.Datetime("us")).alias(c)
            for c in ("deathtime", "edregtime", "edouttime")
        ),
        "icustays": pl.DataFrame(
            {
                "subject_id": [1, 1, 2],
                "hadm_id": [10, 10, 20],
                "stay_id": [100, 101, 200],
                "intime": [T0 + DAY, T0 + 5 * DAY, T0 + 6 * DAY],
                "outtime": [T0 + 3 * DAY, T0 + 7 * DAY, T0 + 7 * DAY],
            }
        ),
    }
    folder = version_data_dir("miiv", "3.1", tmp_path)
    folder.mkdir(parents=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")
    id_windows_mod.clear_id_caches("miiv")
    return SourceEnv(load_src_cfg("miiv@3.1"), data_dir=tmp_path)


PER_LEVEL = {
    ("patient_id", "icustay"): [(100, 1), (101, 1), (200, 2)],
    ("patient_id", "hadm"): [(10, 1), (11, 1), (20, 2)],
    ("patient_id", "patient"): [(1, 1), (2, 2)],
    # These two items read the ICU stays, so an admission without one has no row.
    ("hospital_id", "icustay"): [(100, 1), (101, 1), (200, 1)],
    ("hospital_id", "hadm"): [(10, 1), (20, 1)],
    ("hospital_id", "patient"): [(1, 1), (2, 1)],
    ("metavision", "icustay"): [(100, True), (101, True), (200, True)],
    ("metavision", "hadm"): [(10, True), (20, True)],
    ("admission_id", "icustay"): [(100, 10), (101, 10), (200, 20)],
    ("admission_id", "hadm"): [(10, 10), (11, 11), (20, 20)],
    ("admission_id", "patient"): [(1, 10), (2, 20)],
}
ID_COLUMNS = {"icustay": "stay_id", "hadm": "hadm_id", "patient": "subject_id"}


@pytest.mark.parametrize(("concept", "level"), PER_LEVEL)
def test_id_and_value_at_each_level(env: SourceEnv, concept: str, level: str) -> None:
    out = load_concept(concept, env, id_type=level)
    assert out.id_vars == [ID_COLUMNS[level]]
    assert out.columns == [ID_COLUMNS[level], concept]
    assert sorted(out.df.rows()) == PER_LEVEL[concept, level]


def _item(env: SourceEnv, id_var: str, bin_mode: BinMode = BinMode.LEFT, **item: Any) -> IdTable:
    cfg = ItemConfig.model_validate({"class": "col_itm", "table": "admissions", **item})
    adapter = get_adapter("miiv", env.config)
    target = "ts_tbl" if "index_var" in item else "id_tbl"
    return load_item(cfg, env, adapter, id_var, bin_mode=bin_mode, target=target)


def test_own_id_of_the_table_at_each_level(env: SourceEnv) -> None:
    """Every stay gets the ID of its admission. An admission without a stay has no row."""
    rows = {
        "stay_id": [(100, 10), (101, 10), (200, 20)],
        "hadm_id": [(10, 10), (11, 11), (20, 20)],
        "subject_id": [(1, 10), (1, 11), (2, 20)],
    }
    for id_var, expected in rows.items():
        out = _item(env, id_var, val_var="hadm_id")
        assert out.id_vars == [id_var]
        assert sorted(out.df.select(id_var, "val_var").rows()) == expected


def test_time_series_at_a_finer_level(env: SourceEnv) -> None:
    """With a time, a row goes to the stay that ends next, and the time moves with it."""
    out = _item(env, "stay_id", val_var="hadm_id", index_var="admittime").df
    rows = sorted(out.select("stay_id", "val_var", "index_var").rows())
    assert rows == [(100, 10, -DAY), (200, 20, -DAY)]


def test_source_times_without_a_change_of_the_level(env: SourceEnv) -> None:
    out = _item(env, "stay_id", BinMode.RAW, val_var="hadm_id")
    assert out.id_vars == ["hadm_id"]
    assert sorted(out.df.select("hadm_id", "val_var").rows()) == [(10, 10), (11, 11), (20, 20)]


def test_callback_changes_the_value_only(env: SourceEnv) -> None:
    out = _item(env, "hadm_id", val_var="hadm_id", callback="transform_fun(set_val(1))").df
    assert sorted(out.select("hadm_id", "val_var").rows()) == [(10, 1), (11, 1), (20, 1)]


def test_rows_chosen_by_the_id_that_is_the_value(env: SourceEnv) -> None:
    chosen: dict[str, Any] = {"class": "sel_itm", "sub_var": "hadm_id", "ids": [10]}
    out = _item(env, "hadm_id", val_var="hadm_id", **chosen).df
    assert out.select("hadm_id", "val_var").rows() == [(10, 10)]


def test_another_value_keeps_its_column(env: SourceEnv) -> None:
    out = _item(env, "stay_id", val_var="dischtime").df
    assert sorted(out.columns) == ["dischtime", "stay_id"]
    rows = sorted(out.select("stay_id", "dischtime").rows())
    assert rows == [(100, 8 * DAY), (101, 4 * DAY), (200, 2 * DAY)]


def test_several_concepts_and_chosen_stays(env: SourceEnv) -> None:
    """The ID column is there to merge on and to select the stays."""
    names = ["patient_id", "hospital_id"]
    out = load_concepts(names, env, id_type="icustay", patient_ids=[100, 200])
    assert out.columns == ["stay_id", *names]
    assert sorted(out.df.rows()) == [(100, 1, 1), (200, 2, 1)]


def test_new_id_replaces_a_column_of_its_name(env: SourceEnv) -> None:
    """The windows of the source decide. A stay without an admission has no row."""
    df = pl.DataFrame({"stay_id": [200, 101, 999, 100], "hadm_id": [20, 10, 99, 11]})
    adapter = get_adapter("miiv", env.config)
    out = _change_id(df, "stay_id", "hadm_id", [], env, adapter, env.config)
    assert out.columns == ["hadm_id"]
    assert sorted(out["hadm_id"].to_list()) == [10, 10, 20]


def test_id_with_the_name_of_the_concept(env: SourceEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ID is the value then, since a table cannot have two columns of one name."""
    cfg = load_concept_cfg("patient_id").model_copy(update={"name": "subject_id"})
    monkeypatch.setattr(concepts, "load_concept_cfg", lambda _: cfg)
    per_patient = load_concept("subject_id", env, id_type="patient")
    assert (per_patient.id_vars, per_patient.columns) == (["subject_id"], ["subject_id"])
    assert sorted(per_patient.df["subject_id"].to_list()) == [1, 2]
    per_stay = load_concept("subject_id", env, id_type="icustay")
    assert sorted(per_stay.df.rows()) == PER_LEVEL["patient_id", "icustay"]
    # Another value cannot take the place of the ID.
    other = load_concept_cfg("hospital_id").model_copy(update={"name": "stay_id"})
    monkeypatch.setattr(concepts, "load_concept_cfg", lambda _: other)
    with pytest.raises(pl.exceptions.DuplicateError):
        load_concept("stay_id", env, id_type="icustay")
