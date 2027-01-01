"""Check MEDS export schemas, layout and event conservation on demo sources.

Assertions use counts, schemas and whether values are equal, so that a failure
prints no values. The output goes to ``tmp_path``.
With ``PRICU_TEST_DATA`` set, run the integration tests with::

    pytest -m integration tests/data/test_meds_integration.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from pricu.core.tables import WinTable
from pricu.data import meds as mx
from pricu.data.concepts import load_concepts, resolve_id_var
from pricu.data.env import attach_src
from pricu.data.importer import import_src
from tests.import_support import (
    ImportFailed,
    ImportOutcomes,
    discover_sources,
    has_raw_files,
    link_raw_files,
    resolve_import,
)

_TEST_DATA_DIR = os.environ.get("PRICU_TEST_DATA")
_DEMOS = ("mimic_demo", "eicu_demo", "miiv_demo")

# Cover numeric, logical and string series, including false values, plus numeric
# and logical windows, factor and numeric static concepts, lengths of stay, death and a score.
_IDS = ["patient_id", "admission_id", "hospital_id"]
_CONCEPTS = [
    *_IDS,
    "hr",
    "sex",
    "age",
    "adm",
    "los_icu",
    "los_hosp",
    "death",
    "dex",
    "ett_gcs",
    "avpu",
    "samp",
    "sofa",
    "norepi_dur",
]


def _available() -> list[str]:
    return discover_sources(_TEST_DATA_DIR, _DEMOS)


_AVAILABLE = _available()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(_TEST_DATA_DIR is None, reason="PRICU_TEST_DATA not set"),
    pytest.mark.skipif(len(_AVAILABLE) == 0, reason="No demo datasets in PRICU_TEST_DATA"),
]


@pytest.fixture(scope="module")
def imported(tmp_path_factory: pytest.TempPathFactory) -> ImportOutcomes:
    assert _TEST_DATA_DIR is not None
    out: ImportOutcomes = {}
    for name in _AVAILABLE:
        if not has_raw_files(_TEST_DATA_DIR, name):
            continue  # absent dataset: _get skips it
        tmp = tmp_path_factory.mktemp(f"meds_{name}")
        link_raw_files(_TEST_DATA_DIR, name, tmp)
        try:
            import_src(name, data_dir=tmp, verbose=False)
        except Exception as exc:  # noqa: BLE001
            # Keep only the exception type. _get reports the failure for this source.
            out[name] = ImportFailed(type(exc).__name__)
            continue
        out[name] = tmp
    return out


@pytest.fixture(scope="module")
def exports(
    imported: ImportOutcomes, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, tuple[mx.MedsExportReport, Path] | ImportFailed]:
    out: dict[str, tuple[mx.MedsExportReport, Path] | ImportFailed] = {}
    for name, outcome in imported.items():
        if isinstance(outcome, ImportFailed):
            out[name] = outcome
            continue
        env = attach_src(name, data_dir=outcome)
        root = tmp_path_factory.mktemp(f"meds_out_{name}")
        rep = mx.export_meds(
            _CONCEPTS, env, root, subjects_per_shard=500, created_at=datetime(2026, 1, 1)
        )
        out[name] = (rep, root)
    return out


def _get(exports: dict, name: str) -> tuple[mx.MedsExportReport, Path]:
    """Export of a source: skips if the dataset is absent, fails if its import failed."""
    return resolve_import(exports, name)  # type: ignore[no-any-return]


def _data(root: Path, cols: list[str]) -> pl.DataFrame:
    files = sorted((root / "data").rglob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=cols) for f in files])


@pytest.mark.parametrize("source", _AVAILABLE)
def test_valid_meds(source: str, exports: dict) -> None:
    rep, root = _get(exports, source)
    assert rep.validation is not None
    assert rep.validation.ok, rep.validation.errors
    try:
        import meds  # noqa: F401
    except ImportError:
        strict = mx.validate_meds(root)
    else:
        strict = mx.validate_meds(root, strict=True)
    assert strict.ok, strict.errors
    assert rep.n_events > 0 and rep.n_subjects > 0 and len(rep.shards) >= 1
    assert not (root / "metadata" / "subject_splits.parquet").exists()  # no splits by default


@pytest.mark.parametrize("source", _AVAILABLE)
def test_conservation(source: str, exports: dict, imported: ImportOutcomes) -> None:
    """Check that retained rows export as events, with a start and end for each window."""
    rep, _root = _get(exports, source)
    data_dir = imported[source]
    assert isinstance(data_dir, Path)  # _get above skipped or failed otherwise
    env = attach_src(source, data_dir=data_dir)
    loaded = load_concepts(_CONCEPTS, env, merge=False)
    assert isinstance(loaded, dict)
    assert set(loaded) == set(_CONCEPTS) - set(rep.skipped)
    for name, tbl in loaded.items():
        kept = tbl.df.height - sum(rep.dropped.get(name, {}).values())
        expected = 2 * kept if isinstance(tbl, WinTable) else kept
        assert rep.events.get(name, 0) == expected, name
    if "death" in loaded:
        assert rep.events.get("MEDS_DEATH", 0) == rep.events.get("death", 0)


@pytest.mark.parametrize("source", _AVAILABLE)
def test_ids_are_exact(source: str, exports: dict, imported: ImportOutcomes) -> None:
    """Every ID of the export equals the loaded one, and only IDs are in the int64 column."""
    rep, root = _get(exports, source)
    data_dir = imported[source]
    assert isinstance(data_dir, Path)  # _get above skipped or failed otherwise
    df = _data(root, ["code", "stay_id", "numeric_value", "integer_value"])
    assert not set(_IDS) & set(rep.skipped)
    codes = [f"PRICU//{n}" for n in _IDS]
    assert set(df.filter(pl.col("integer_value").is_not_null())["code"]) == set(codes)
    loaded = load_concepts(_IDS, attach_src(source, data_dir=data_dir), merge=False)
    assert isinstance(loaded, dict)
    for name, code in zip(_IDS, codes, strict=True):
        tbl = loaded[name]
        want = tbl.df.select(pl.col(tbl.id_vars[0]).alias("stay_id"), integer_value=name)
        got = df.filter(pl.col("code") == code)
        n_numeric = got["numeric_value"].count()
        assert n_numeric == 0, name
        same = got.select("stay_id", "integer_value").sort("stay_id").equals(want.sort("stay_id"))
        assert same, name


@pytest.mark.parametrize("source", _AVAILABLE)
def test_subjects_and_codes(source: str, exports: dict, imported: ImportOutcomes) -> None:
    rep, root = _get(exports, source)
    data_dir = imported[source]
    assert isinstance(data_dir, Path)  # _get above skipped or failed otherwise
    env = attach_src(source, data_dir=data_dir)
    cfg = env.config
    subject = min(cfg.id_cfg.values(), key=lambda lv: lv.position).id
    stays, _absolute = mx._stay_map(
        env, resolve_id_var(cfg, None), subject, datetime(2000, 1, 1), None
    )
    # every stay has an ICU admission event, so every subject is exported
    assert rep.n_subjects == stays["subject_id"].n_unique()
    df = _data(root, ["subject_id", "code"])
    assert df["subject_id"].n_unique() == rep.n_subjects
    codes = pl.read_parquet(root / "metadata" / "codes.parquet")
    assert set(df["code"].unique().to_list()) <= set(codes["code"].to_list())
    exported = json.loads((root / "metadata" / "dataset.json").read_text())["pricu"]["concepts"]
    assert {f"PRICU//{c}" for c in exported} <= set(codes["code"].to_list())


@pytest.mark.parametrize("source", _AVAILABLE)
def test_outcomes_not_before_known(source: str, exports: dict, imported: ImportOutcomes) -> None:
    """One MEDS_DEATH per subject, after its ICU stays; lengths of stay at their discharge."""
    _rep, root = _get(exports, source)
    df = _data(root, ["subject_id", "time", "code", "stay_id"])
    death = df.filter(pl.col("code") == "MEDS_DEATH")
    assert death.height > 0 and death["subject_id"].is_unique().all()
    pricu_death = df.filter(pl.col("code") == "PRICU//death").select("subject_id", "time")
    assert pricu_death.sort("subject_id").equals(
        death.select("subject_id", "time").sort("subject_id")
    )
    after = df.join(death.select("subject_id", pl.col("time").alias("t_death")), on="subject_id")
    stay_codes = ["PRICU//ICU_ADMISSION", "PRICU//ICU_DISCHARGE", "PRICU//death"]
    stay_after = after.filter(
        pl.col("code").is_in(stay_codes) & (pl.col("time") > pl.col("t_death"))
    )
    assert stay_after.height == 0
    data_dir = imported[source]
    assert isinstance(data_dir, Path)  # _get above skipped or failed otherwise
    env = attach_src(source, data_dir=data_dir)
    cfg = env.config
    subject = min(cfg.id_cfg.values(), key=lambda lv: lv.position).id
    stays, _absolute = mx._stay_map(
        env, resolve_id_var(cfg, None), subject, datetime(2000, 1, 1), None
    )
    for code, col in (("PRICU//los_hosp", "hosp_discharge"), ("PRICU//los_icu", "icu_discharge")):
        los = df.filter(pl.col("code") == code).join(stays, on="stay_id")
        assert los.height > 0, code
        assert (los["time"] == los[col]).all(), code


def test_mimic_demo_real_dates(exports: dict) -> None:
    _rep, root = _get(exports, "mimic_demo")
    t = _data(root, ["time"])["time"].drop_nulls()
    assert t.min().year >= 2100 and t.max().year <= 2220  # type: ignore[union-attr]
    meta = json.loads((root / "metadata" / "dataset.json").read_text())["pricu"]
    assert meta["time_anchor"] is None and meta["subject_id"] == "subject_id"


def test_eicu_demo_synthetic_anchor(exports: dict) -> None:
    _rep, root = _get(exports, "eicu_demo")
    meta = json.loads((root / "metadata" / "dataset.json").read_text())["pricu"]
    assert meta["time"] == "synthetic" and meta["time_anchor"] == "2000-01-01T00:00:00"
    assert meta["subject_id"] == "patienthealthsystemstayid"
    adm = _data(root, ["time", "code"]).filter(pl.col("code") == "PRICU//ICU_ADMISSION")["time"]
    # ICU admission = anchor + time since hospital admission. Hospital admission
    # normally precedes the ICU stay.
    assert (adm >= datetime(2000, 1, 1)).mean() > 0.99  # type: ignore[operator]
