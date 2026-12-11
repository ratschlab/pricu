"""Edge cases of ``extract_ts``, ``import_src``, the MEDS export retry and code validation."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pricu.data.cohort as cohort_mod
import pricu.data.concepts as concepts_mod
from pricu.config.models import ColSpec, ColumnConfig, IdLevelConfig, SourceConfig, TableConfig
from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data import meds as mx
from pricu.data.callbacks.general import list_split
from pricu.data.cohort import extract_ts
from pricu.data.env import _registry
from pricu.data.importer import import_src
from tests.data.test_meds_export import DICT, _cfg, _export, toy  # noqa: F401

H = timedelta(hours=1)
DUR = pl.Duration("us")
ENV: Any = None  # the loader and window functions are replaced, so no source is needed


# --- extract_ts: static vs time-series concepts ------------------------------


def _hr_ts() -> TsTable:
    return TsTable(
        pl.DataFrame(
            {"sid": [1, 1], "t": [timedelta(0), H], "hr": [80.0, 90.0]},
            schema={"sid": pl.Int64, "t": DUR, "hr": pl.Float64},
        ),
        id_vars=["sid"],
        index_var="t",
        interval=H,
    )


def _patch_loader(monkeypatch: pytest.MonkeyPatch, tables: dict[str, Any]) -> None:
    windows = IdTable(
        pl.DataFrame(
            {"sid": [1], "start": [timedelta(0)], "end": [H]},
            schema={"sid": pl.Int64, "start": DUR, "end": DUR},
        ),
        id_vars=["sid"],
        validate=False,
        _finalize=False,
    )
    monkeypatch.setattr(concepts_mod, "_load_concept", lambda name, env, **kw: tables[name])
    monkeypatch.setattr(cohort_mod, "stay_windows", lambda env, **kw: windows)


def test_extract_ts_rejects_static_concept_in_dynamic_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A static concept next to a time series is named, not merged in silently."""
    static = IdTable(pl.DataFrame({"sid": [1], "age": [60.0]}), id_vars=["sid"])
    _patch_loader(monkeypatch, {"hr": _hr_ts(), "age": static})
    with pytest.raises(ValueError, match=r"time-series concepts; \['age'\] are static"):
        extract_ts(["hr", "age"], ENV, id_type="icustay")


def test_extract_ts_rejects_time_series_in_static_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mirror check: a time series passed as `static` is named."""
    static = IdTable(pl.DataFrame({"sid": [1], "age": [60.0]}), id_vars=["sid"])
    _patch_loader(monkeypatch, {"hr": _hr_ts(), "hr2": _hr_ts(), "age": static})
    with pytest.raises(ValueError, match=r"static \(id_tbl\) concepts; \['hr2'\] are time series"):
        extract_ts(["hr"], ENV, id_type="icustay", static=["age", "hr2"])


def test_extract_ts_empty_dynamic_concept_is_not_static(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A time-series concept without rows for the cohort keeps its kind."""
    empty = TsTable(
        pl.DataFrame(
            {"sid": [], "t": [], "spo2": []},
            schema={"sid": pl.Int64, "t": DUR, "spo2": pl.Float64},
        ),
        id_vars=["sid"],
        index_var="t",
        interval=H,
    )
    static = IdTable(pl.DataFrame({"sid": [1], "age": [60.0]}), id_vars=["sid"])
    _patch_loader(monkeypatch, {"hr": _hr_ts(), "spo2": empty, "age": static})
    dyn, sta = extract_ts(["hr", "spo2"], ENV, id_type="icustay", static=["age"])
    assert dyn.columns[-2:] == ["hr", "spo2"]
    assert dyn.df["spo2"].null_count() == dyn.height
    assert sta.df["age"].to_list() == [60.0]


def test_extract_ts_window_and_ts_with_different_time_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Window + time-series concepts with different source time names give one public-time grid."""

    def ts(name: str, index: str, rows: list[tuple[float, float]]) -> TsTable:
        df = pl.DataFrame(
            {
                "sid": [1] * len(rows),
                index: [timedelta(hours=h) for h, _ in rows],
                name: [v for _, v in rows],
            },
            schema={"sid": pl.Int64, index: DUR, name: pl.Float64},
        )
        return TsTable(df, id_vars=["sid"], index_var=index, interval=H)

    win = WinTable(
        pl.DataFrame(
            {
                "sid": [1, 1],
                "st": [timedelta(0), timedelta(hours=1)],
                "dur": [timedelta(hours=2), timedelta(hours=1)],
                "dex": [10.0, 20.0],
            },
            schema={"sid": pl.Int64, "st": DUR, "dur": DUR, "dex": pl.Float64},
        ),
        id_vars=["sid"],
        index_var="st",
        interval=H,
        dur_var="dur",
    )
    static = IdTable(pl.DataFrame({"sid": [1], "age": [60.0]}), id_vars=["sid"])
    tables = {
        "hr": ts("hr", "t", [(0, 80.0), (2, 90.0)]),
        "map": ts("map", "ct", [(1, 70.0), (4, 75.0)]),
        "dex": win,
        "age": static,
    }
    _patch_loader(monkeypatch, tables)
    dyn, sta = extract_ts(["hr", "dex", "map"], ENV, id_type="icustay", static=["age"])
    # Pinned values (the frame a load_concepts merge + expand_to_grid gives):
    # dex is the median of the overlapping windows, the grid runs to the end of the stay.
    expected = pl.DataFrame(
        {
            "sid": [1] * 5,
            "time": [timedelta(hours=h) for h in range(5)],
            "hr": [80.0, None, 90.0, None, None],
            "dex": [10.0, 15.0, 15.0, None, None],
            "map": [None, 70.0, None, None, 75.0],
        },
        schema={
            "sid": pl.Int64,
            "time": DUR,
            "hr": pl.Float64,
            "dex": pl.Float64,
            "map": pl.Float64,
        },
    )
    assert dyn.df.equals(expected)
    assert (dyn.id_vars, dyn.index_var, dyn.interval) == (["sid"], "time", H)
    assert sta.df["age"].to_list() == [60.0]


# --- import_src with imported tables whose raw files are gone ----------------


@pytest.fixture()
def _clean_registry() -> Any:
    _registry.clear()
    yield
    _registry.clear()


def _import_cfg() -> SourceConfig:
    # raw file name differs from the table name, so the imported parquet
    # (<table>.parquet) is not mistaken for a parquet *source* file
    return SourceConfig(
        name="test_src",
        id_cfg={"patient": IdLevelConfig(id="subject_id", position=1)},
        tables={
            "patients": TableConfig(
                table_name="patients",
                files=["PATIENTS_RAW.csv"],
                cols={
                    "subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER),
                    "gender": ColumnConfig(name="gender", spec=ColSpec.CHARACTER),
                },
            ),
        },
    )


@pytest.mark.parametrize("tables", [None, ["patients"]])
def test_import_src_after_raw_files_removed(
    tmp_path: Path, _clean_registry: Any, tables: list[str] | None
) -> None:
    raw = tmp_path / "test_src" / "PATIENTS_RAW.csv"
    raw.parent.mkdir()
    raw.write_text("subject_id,gender\n1,M\n2,F\n")
    cfg = _import_cfg()
    import_src(cfg, data_dir=tmp_path, verbose=False)
    assert (tmp_path / "test_src" / "patients.parquet").exists()
    raw.unlink()
    # everything is imported, nothing to do: must not raise FileNotFoundError
    import_src(cfg, data_dir=tmp_path, tables=tables, verbose=False)


def test_import_src_after_raw_files_removed_partial(tmp_path: Path, _clean_registry: Any) -> None:
    """Imported tables need no raw files; a table that is neither imported nor present raises."""
    raw = tmp_path / "test_src" / "PATIENTS_RAW.csv"
    raw.parent.mkdir()
    raw.write_text("subject_id,gender\n1,M\n")
    cfg = _import_cfg()
    import_src(cfg, data_dir=tmp_path, verbose=False)
    raw.unlink()
    cfg.tables["admissions"] = TableConfig(
        table_name="admissions",
        files=["ADMISSIONS_RAW.csv"],
        cols={"subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER)},
    )
    with pytest.raises(FileNotFoundError, match="admissions"):
        import_src(cfg, data_dir=tmp_path, tables=["patients", "admissions"], verbose=False)
    # tables=None skips the table without raw files
    import_src(cfg, data_dir=tmp_path, verbose=False)


def test_import_src_nothing_imported_nothing_available_raises(
    tmp_path: Path, _clean_registry: Any
) -> None:
    (tmp_path / "test_src").mkdir()
    with pytest.raises(FileNotFoundError, match="No CSV files found"):
        import_src(_import_cfg(), data_dir=tmp_path, verbose=False)


def test_import_src_imports_pending_table_next_to_imported_one(
    tmp_path: Path, _clean_registry: Any
) -> None:
    """An imported table (raw file gone) does not stop a pending table with a raw file."""
    base = tmp_path / "test_src"
    base.mkdir()
    (base / "PATIENTS_RAW.csv").write_text("subject_id,gender\n1,M\n")
    cfg = _import_cfg()
    import_src(cfg, data_dir=tmp_path, verbose=False)
    (base / "PATIENTS_RAW.csv").unlink()
    cfg.tables["admissions"] = TableConfig(
        table_name="admissions",
        files=["ADMISSIONS_RAW.csv"],
        cols={"subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER)},
    )
    (base / "ADMISSIONS_RAW.csv").write_text("subject_id\n1\n")
    import_src(cfg, data_dir=tmp_path, tables=["patients", "admissions"], verbose=False)
    assert (base / "admissions.parquet").exists()
    assert (base / "patients.parquet").exists()


# --- MEDS export: retry of a dropped concept --------------------------------


def test_meds_retry_uses_original_options(
    toy: dict,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del toy["tables"]["flag"]
    monkeypatch.setitem(DICT, "flag", _cfg("flag", sources={"toy": [{"table": "t"}]}))
    seen: dict[str, Any] = {}

    def boom(name: str, env: Any, **kw: Any) -> None:
        seen.update(kw)
        raise ValueError("original failure")

    monkeypatch.setattr(mx, "load_concept", boom)
    with pytest.raises(ValueError, match="original failure"):
        _export(
            tmp_path,
            ["flag"],
            on_unavailable="raise",
            aggregate="max",
            patient_ids=[1, 2, 3],
            n_workers=3,
        )
    assert seen.get("aggregate") == "max"
    assert seen.get("patient_ids") == [1, 2, 3]
    assert seen.get("n_workers") == 3


def test_meds_retry_success_is_reported_as_inconsistency(
    toy: dict,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the identical retry succeeds, the message says so."""
    del toy["tables"]["flag"]
    monkeypatch.setitem(DICT, "flag", _cfg("flag", sources={"toy": [{"table": "t"}]}))
    monkeypatch.setattr(mx, "load_concept", lambda name, env, **kw: toy["tables"]["hr"])
    with pytest.raises(RuntimeError, match="flag: dropped by load_concepts but loads on its own"):
        _export(tmp_path, ["flag"], on_unavailable="raise")


# --- MEDS validation: codes table without a code column ---------------------


def _write_dataset_without_codes_column(root: Path) -> None:
    shard = pl.DataFrame(
        {"subject_id": [1], "time": [datetime(2020, 1, 1)], "code": ["A"]},
        schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String},
    )
    (root / "data").mkdir()
    pq.write_table(
        shard.to_arrow().cast(
            pa.schema(
                [("subject_id", pa.int64()), ("time", pa.timestamp("us")), ("code", pa.string())]
            )
        ),
        root / "data" / "0.parquet",
    )
    (root / "metadata").mkdir()
    pq.write_table(
        pa.table({"description": pa.array(["x"], pa.string())}),
        root / "metadata" / "codes.parquet",
    )


def test_meds_codes_without_code_column_is_reported(tmp_path: Path) -> None:
    _write_dataset_without_codes_column(tmp_path)
    rep = mx.validate_meds(tmp_path)  # must not raise ColumnNotFoundError
    assert not rep.ok
    assert "codes.parquet: missing column code" in rep.errors


def test_meds_strict_validation_also_reports_missing_code_column(tmp_path: Path) -> None:
    pytest.importorskip("meds")
    _write_dataset_without_codes_column(tmp_path)
    rep = mx.validate_meds(tmp_path, strict=True)  # must not raise
    assert not rep.ok
    assert "codes.parquet: missing column code" in rep.errors


# --- #40 ---------------------------------------------------------------------


def test_40_list_split_honours_sep() -> None:
    df = pl.DataFrame({"x": ["a;b", "c"]})
    out = list_split(df, val_var="x", sep=r";\s*")
    assert isinstance(out, pl.DataFrame)
    assert out["x"].to_list() == ['c("a", "b")', "c"]


def test_40_list_split_default_sep_unchanged() -> None:
    df = pl.DataFrame({"x": ["a, b,c", "d", None]}, schema={"x": pl.String})
    out = list_split(df, val_var="x")
    assert isinstance(out, pl.DataFrame)
    assert out["x"].to_list() == ['c("a", "b", "c")', "d", None]


def test_40_list_split_ignores_capture_groups() -> None:
    """Groups in *sep* group the pattern; their text is not a part."""
    df = pl.DataFrame({"x": ["a,b;c"]})
    out = list_split(df, val_var="x", sep=r"([,;])")
    assert isinstance(out, pl.DataFrame)
    assert out["x"].to_list() == ['c("a", "b", "c")']
