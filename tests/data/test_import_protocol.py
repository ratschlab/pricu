"""The import protocol of a version folder: marker, lock, checks, resume and override.

All data is synthetic and written to ``tmp_path``.
"""

from __future__ import annotations

import fcntl
import gzip
import json
import os
import socket
import subprocess
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import pricu.__main__ as cli
from pricu.config.loader import SourceVersionError, SourceVersionWarning
from pricu.config.models import SourceConfig
from pricu.data import env as env_mod
from pricu.data import importer
from pricu.data import marker as mk
from pricu.data.env import attach_src
from pricu.data.fingerprint import check_src_fingerprint, mark_src_dir
from pricu.data.import_callbacks import TABLE_CALLBACKS
from pricu.data.importer import import_src, import_table, raw_inputs, raw_structure_errors

FOLDER = ("toy", "v1_0")


def _cfg(**overrides: dict[str, Any]) -> SourceConfig:
    """A synthetic source: a gzip CSV table, a split CSV table and a streamed partitioned one."""
    return _build("1.0", None, overrides)


def _build(
    version: str | None, extra: dict[str, Any] | None, overrides: dict[str, Any] | None = None
) -> SourceConfig:
    """The synthetic source with table *overrides* and *extra* tables; no version if ``None``."""
    tables: dict[str, Any] = {
        "pat": {
            "files": "PAT.csv.gz",
            "num_rows": 2,
            "cols": {
                "pid": {"name": "PID", "spec": "col_integer"},
                "sex": {"name": "SEX", "spec": "col_character"},
            },
        },
        "obs": {
            "files": ["obs/part1.csv", "obs/part2.csv"],
            "num_rows": 4,
            "cols": {
                "pid": {"name": "pid", "spec": "col_integer"},
                "val": {"name": "val", "spec": "col_double"},
            },
        },
        "evt": {
            "files": "evt.csv",
            "num_rows": 5,
            "partitioning": {"col": "item", "breaks": [10]},
            "cols": {
                "pid": {"name": "pid", "spec": "col_integer"},
                "item": {"name": "item", "spec": "col_integer"},
            },
        },
    }
    for name, upd in (overrides or {}).items():
        tables[name] = {**tables[name], **upd}
    tables.update(extra or {})
    body: dict[str, Any] = {
        "name": "toy",
        "id_cfg": {"patient": {"id": "pid", "position": 1}},
        "tables": tables,
    }
    if version is not None:
        body["version"] = version
    return SourceConfig.model_validate(body)


def _write_raw(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "PAT.csv.gz", "wt") as fh:
        fh.write("PID,SEX\n1,M\n2,F\n")
    (folder / "obs").mkdir(exist_ok=True)
    (folder / "obs" / "part1.csv").write_text("pid,val\n1,1.5\n2,2.5\n")
    (folder / "obs" / "part2.csv").write_text("pid,val\n1,3.5\n2,4.5\n")
    (folder / "evt.csv").write_text("pid,item\n1,3\n1,12\n2,5\n2,20\n2,7\n")


def _one(num_rows: int | None, callback: str | None = None) -> SourceConfig:
    """A source with one table ``pat`` whose raw file is ``rawpat.csv`` (or ``rawpat.parquet``)."""
    tbl: dict[str, Any] = {
        "files": "rawpat.csv",
        "num_rows": num_rows,
        "cols": {"pid": {"name": "pid", "spec": "col_integer"}},
    }
    if callback:
        tbl["callback"] = callback
    return SourceConfig.model_validate(
        {
            "name": "toy",
            "version": "1.0",
            "id_cfg": {"patient": {"id": "pid", "position": 1}},
            "tables": {"pat": tbl},
        }
    )


@pytest.fixture
def src(tmp_path: Path) -> Path:
    """A data root with the raw files of ``toy@1.0``, marked ``raw``."""
    folder = tmp_path.joinpath(*FOLDER)
    _write_raw(folder)
    mk.write_marker(folder, mk.new_marker(_cfg(), "raw"))
    return tmp_path


@pytest.fixture(autouse=True)
def _registry() -> Iterator[None]:
    saved = dict(env_mod._registry)
    yield
    env_mod._registry.clear()
    env_mod._registry.update(saved)


def _marker(root: Path) -> dict[str, Any]:
    marker = mk.read_marker(root.joinpath(*FOLDER))
    assert marker is not None
    return marker


def _spy_order(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    order: list[str] = []
    write = importer._write_imported_table

    def spy(src_dir: Path, tbl: Any, *args: Any, **kwargs: Any) -> int:
        order.append(tbl.table_name)
        return write(src_dir, tbl, *args, **kwargs)

    monkeypatch.setattr(importer, "_write_imported_table", spy)
    return order


class TestImport:
    def test_marker_records_every_table(self, src: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        order = _spy_order(monkeypatch)
        import_src(_cfg(), data_dir=src, verbose=False)
        assert order == ["pat", "obs", "evt"]  # smallest configured count first
        marker = _marker(src)
        assert marker["state"] == "complete"
        assert (marker["family"], marker["version"]) == ("toy", "1.0")
        assert marker["checks"]["structure"] == "pass" and marker["checks"]["counts"] == "pass"
        obs = marker["tables"]["obs"]
        assert (obs["expected"], obs["observed"], obs["written"]) == (4, 4, 4)
        assert [i["path"] for i in obs["inputs"]] == ["obs/part1.csv", "obs/part2.csv"]
        assert obs["accepted"] is False and obs["config_digest"] == mk.table_digest(
            _cfg().tables["obs"]
        )
        env = attach_src(_cfg(), data_dir=src)
        assert env.src_dir == src.joinpath(*FOLDER)
        assert env.source_marker is not None and env.source_marker["state"] == "complete"
        assert env["evt"].lazy().collect().height == 5

    def test_no_temporary_marker_left(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        assert [p.name for p in src.joinpath(*FOLDER).glob(".pricu_*")] == [mk.MARKER_FILE]

    @pytest.mark.parametrize("table", ["pat", "evt"])  # eager and streamed
    def test_count_mismatch_stops_before_writing(self, src: Path, table: str) -> None:
        cfg = _cfg(**{table: {"num_rows": 99}})
        with pytest.raises(SourceVersionError, match=f"'{table}'.*99"):
            import_src(cfg, data_dir=src, verbose=False)
        folder = src.joinpath(*FOLDER)
        assert not (folder / f"{table}.parquet").exists()
        assert not (folder / table).exists()
        marker = _marker(src)
        assert marker["state"] == "importing"
        assert table not in marker["tables"]

    def test_structure_error_is_never_accepted(self, src: Path) -> None:
        cfg = _cfg(obs={"cols": {"pid": {"name": "pid", "spec": "col_integer"},
                                 "unit": {"name": "unit", "spec": "col_character"}}})  # fmt: skip
        for allow in (False, True):
            with pytest.raises(SourceVersionError, match=r"\['unit'\] missing from obs/part1.csv"):
                import_src(cfg, data_dir=src, verbose=False, allow_row_count_mismatch=allow)
        assert _marker(src)["state"] == "raw"  # nothing written

    def test_callback_records_input_and_written_rows(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(TABLE_CALLBACKS, "first_row", lambda df: df.head(1))
        import_src(_cfg(obs={"callback": "first_row"}), data_dir=src, verbose=False)
        record = _marker(src)["tables"]["obs"]
        assert (record["observed"], record["written"]) == (4, 1)

    def test_override_is_bound_to_inputs_and_config(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = _cfg(pat={"num_rows": 3})
        with pytest.warns(SourceVersionWarning, match="pat"):
            import_src(cfg, data_dir=src, verbose=False, allow_row_count_mismatch=True)
        marker = _marker(src)
        assert marker["tables"]["pat"]["accepted"] is True
        assert marker["checks"]["counts"] == "accepted"

        order = _spy_order(monkeypatch)
        import_src(cfg, data_dir=src, verbose=False)  # same files, same config: kept
        assert order == []

        raw = src.joinpath(*FOLDER, "PAT.csv.gz")
        with gzip.open(raw, "wt") as fh:
            fh.write("PID,SEX\n1,M\n2,F\n3,M\n4,F\n")
        with pytest.raises(SourceVersionError, match="'pat'"):  # new files, check again
            import_src(cfg, data_dir=src, verbose=False)

    def test_changed_table_config_reimports_that_table(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        order = _spy_order(monkeypatch)
        import_src(_cfg(obs={"cols": {"pid": {"name": "pid", "spec": "col_integer"}}}),
                   data_dir=src, verbose=False)  # fmt: skip
        assert order == ["obs"]

    def test_interrupted_import_resumes(self, src: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        write = importer._write_imported_table

        def stop_at_obs(src_dir: Path, tbl: Any, *args: Any, **kwargs: Any) -> int:
            if tbl.table_name == "obs":
                raise KeyboardInterrupt
            return write(src_dir, tbl, *args, **kwargs)

        monkeypatch.setattr(importer, "_write_imported_table", stop_at_obs)
        with pytest.raises(KeyboardInterrupt):
            import_src(_cfg(), data_dir=src, verbose=False)
        marker = _marker(src)
        assert marker["state"] == "importing" and list(marker["tables"]) == ["pat"]
        assert not src.joinpath(*FOLDER, mk.LOCK_FILE).exists()
        with pytest.raises(SourceVersionError, match=r"state: importing"):
            attach_src(_cfg(), data_dir=src)

        monkeypatch.setattr(importer, "_write_imported_table", write)
        order = _spy_order(monkeypatch)
        import_src(_cfg(), data_dir=src, verbose=False)
        assert order == ["obs", "evt"]
        assert _marker(src)["state"] == "complete"

    def test_rewritten_parquet_fails_attach(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        pl.DataFrame({"pid": [1], "val": [1.0]}).write_parquet(src.joinpath(*FOLDER, "obs.parquet"))
        with pytest.raises(SourceVersionError, match="obs: the Parquet files hold 1 rows"):
            attach_src(_cfg(), data_dir=src)
        import_src(_cfg(), data_dir=src, verbose=False)  # re-import when the record is stale
        attach_src(_cfg(), data_dir=src)

    def test_not_downloaded(self, tmp_path: Path) -> None:
        with pytest.raises(SourceVersionError, match="not downloaded.*pricu download toy@1.0"):
            import_src(_cfg(), data_dir=tmp_path, verbose=False)

    def test_missing_table_raises(self, src: Path) -> None:
        src.joinpath(*FOLDER, "evt.csv").unlink()
        with pytest.raises(
            SourceVersionError, match=r"lacks the raw files of table\(s\) \['evt'\]"
        ):
            import_src(_cfg(), data_dir=src, verbose=False)
        import_src(_cfg(), data_dir=src, tables=["pat", "obs"], verbose=False)
        assert _marker(src)["state"] == "importing"  # evt has no record


class TestPartialImport:
    def test_table_scoped_import_is_not_complete(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, tables=["pat"], verbose=False)
        marker = _marker(src)
        assert set(marker["tables"]) == {"pat"}
        assert marker["state"] == "importing"
        with pytest.raises(SourceVersionError, match="state: importing"):
            attach_src(_cfg(), data_dir=src)

    def test_rest_of_the_tables_completes_it(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import_src(_cfg(), data_dir=src, tables=["pat"], verbose=False)
        order = _spy_order(monkeypatch)
        import_src(_cfg(), data_dir=src, verbose=False)
        assert order == ["obs", "evt"]
        assert _marker(src)["state"] == "complete"

    def test_on_request_table_is_not_needed_for_complete(self, src: Path) -> None:
        cfg = _cfg(evt={"import_on_request": True})
        import_src(cfg, data_dir=src, tables=["pat", "obs"], verbose=False)
        assert _marker(src)["state"] == "complete"

    def test_versionless_folder_attaches_with_some_tables(self, tmp_path: Path) -> None:
        cfg = _build(None, None)
        _write_raw(tmp_path / "toy")
        import_src(cfg, data_dir=tmp_path, tables=["pat"], verbose=False)
        assert attach_src(cfg, data_dir=tmp_path)["pat"].lazy().collect().height == 2

    def test_stale_record_of_a_table_outside_the_request_does_not_complete(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        src.joinpath(*FOLDER, "obs.parquet").unlink()  # the record of obs outlives its output
        import_src(_cfg(), data_dir=src, tables=["pat"], verbose=False)
        assert _marker(src)["state"] == "importing"
        with pytest.raises(SourceVersionError):
            attach_src(_cfg(), data_dir=src)

    def test_obsolete_records_are_dropped_even_when_nothing_else_changes(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        marker = _marker(src)
        marker["tables"]["gone"] = {"written": 1, "inputs": []}  # a table the config lacks
        mk.write_marker(src.joinpath(*FOLDER), marker)
        import_src(_cfg(), data_dir=src, tables=["pat"], verbose=False)
        assert "gone" not in _marker(src)["tables"]


class TestOutputsAreNotInputs:
    def test_other_tables_output_is_not_read(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(TABLE_CALLBACKS, "x10", lambda df: df.with_columns(pl.col("val") * 10))
        folder = src.joinpath(*FOLDER)
        (folder / "b.csv").write_text("pid,val\n1,1.5\n2,2.5\n")
        cols = {
            "pid": {"name": "pid", "spec": "col_integer"},
            "val": {"name": "val", "spec": "col_double"},
        }
        # Configuration order breaks count ties. Both tables read the same CSV.
        cfg = _build(
            "1.0",
            {
                "b": {"files": "b.csv", "num_rows": 2, "callback": "x10", "cols": cols},
                "a": {"files": "b.csv", "num_rows": 2, "cols": cols},
            },
        )
        mk.write_marker(folder, mk.new_marker(cfg, "raw"))
        import_src(cfg, data_dir=src, tables=["b", "a"], verbose=False)
        assert pl.read_parquet(folder / "a.parquet")["val"].to_list() == [1.5, 2.5]
        assert raw_inputs(folder, cfg.tables["a"], cfg) == ("csv", ["b.csv"])
        assert check_src_fingerprint(cfg, src).structure_errors == []

    @staticmethod
    def _adm_cfg() -> SourceConfig:
        cols = {"pid": {"name": "pid", "spec": "col_integer"}}
        return _build(None, {"adm": {"files": "ADM.csv", "cols": cols}})

    def test_own_output_named_by_case_folding_is_not_read(self, tmp_path: Path) -> None:
        # On a case-insensitive file system ADM.parquet is the output adm.parquet;
        # on a case-sensitive one the two differ and ADM.parquet does not exist.
        cfg = self._adm_cfg()
        folder = tmp_path / "toy"
        folder.mkdir()
        (folder / "ADM.csv").write_text("pid\n1\n")
        import_src(cfg, data_dir=tmp_path, tables=["adm"], verbose=False)
        assert raw_inputs(folder, cfg.tables["adm"], cfg) == ("csv", ["ADM.csv"])
        import_src(cfg, data_dir=tmp_path, tables=["adm"], force=True, verbose=False)

    def test_raw_parquet_differing_only_in_case_is_a_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Compare names exactly to simulate a case-sensitive file system.
        # The test then does not depend on the file system under tmp_path.
        monkeypatch.setattr(
            importer, "_file_id", lambda p: (0, hash(str(p))) if p.exists() else None
        )
        cfg = self._adm_cfg()
        pl.DataFrame({"pid": [1]}).write_parquet(tmp_path / "ADM.parquet")
        (tmp_path / "adm.parquet").touch(exist_ok=True)  # the output path exists, as another file
        assert raw_inputs(tmp_path, cfg.tables["adm"], cfg) == ("parquet", ["ADM.parquet"])

    def test_raw_parquet_that_is_the_output_is_not_a_source(self, tmp_path: Path) -> None:
        cfg = self._adm_cfg()
        pl.DataFrame({"pid": [1]}).write_parquet(tmp_path / "adm.parquet")
        (tmp_path / "ADM.csv").write_text("pid\n1\n")
        assert raw_inputs(tmp_path, cfg.tables["adm"], cfg) == ("csv", ["ADM.csv"])


class TestLinks:
    def test_linked_output_file_is_replaced_not_written_through(self, src: Path) -> None:
        folder = src.joinpath(*FOLDER)
        outside = src / "shared_pat.parquet"
        pl.DataFrame({"pid": [9], "sex": ["X"]}).write_parquet(outside)
        before = outside.read_bytes()
        (folder / "pat.parquet").symlink_to(outside)
        import_src(_cfg(), data_dir=src, tables=["pat"], force=True, verbose=False)
        assert outside.read_bytes() == before
        assert not (folder / "pat.parquet").is_symlink()
        assert pl.read_parquet(folder / "pat.parquet").height == 2

    @pytest.mark.parametrize("raw_parquet", [False, True])  # streamed CSV and Parquet sources
    def test_linked_partition_dir_is_replaced_not_written_through(
        self, src: Path, raw_parquet: bool
    ) -> None:
        folder = src.joinpath(*FOLDER)
        if raw_parquet:
            pl.read_csv(folder / "evt.csv").write_parquet(folder / "evt.parquet")
        outside = src / "shared_evt"
        outside.mkdir()
        (folder / "evt").symlink_to(outside, target_is_directory=True)
        import_src(_cfg(), data_dir=src, tables=["evt"], force=True, verbose=False)
        assert list(outside.iterdir()) == []
        assert not (folder / "evt").is_symlink()
        assert sorted(p.name for p in (folder / "evt").iterdir()) == ["0.parquet", "1.parquet"]

    def test_linked_partition_file_is_replaced_not_written_through(self, src: Path) -> None:
        folder = src.joinpath(*FOLDER)
        (folder / "evt").mkdir()
        outside = src / "shared_part.parquet"
        pl.DataFrame({"pid": [9], "item": [1]}).write_parquet(outside)
        before = outside.read_bytes()
        (folder / "evt" / "0.parquet").symlink_to(outside)
        import_src(_cfg(), data_dir=src, tables=["evt"], force=True, verbose=False)
        assert outside.read_bytes() == before
        assert not (folder / "evt" / "0.parquet").is_symlink()


class TestRecordedInputs:
    def test_inputs_are_fingerprinted_before_the_read(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = importer._import_table_into
        raw = src.joinpath(*FOLDER, "PAT.csv.gz")

        def replace_after_read(src_dir: Path, name: str, tbl: Any, *a: Any, **k: Any) -> int:
            rows = real(src_dir, name, tbl, *a, **k)
            if tbl.table_name == "pat":  # replaced once the reader is done with it
                with gzip.open(raw, "wt") as fh:
                    fh.write("PID,SEX\n")
            return rows

        monkeypatch.setattr(importer, "_import_table_into", replace_after_read)
        with pytest.raises(SourceVersionError, match="'pat' changed while it was imported"):
            import_src(_cfg(), data_dir=src, verbose=False)
        marker = _marker(src)
        assert marker["state"] == "importing" and "pat" not in marker["tables"]
        monkeypatch.undo()
        with pytest.raises(SourceVersionError, match="'pat'"):  # the new file is checked anew
            import_src(_cfg(), data_dir=src, verbose=False)

    def test_partial_raw_set_with_a_changed_file_is_a_change(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        obs = src.joinpath(*FOLDER, "obs")
        (obs / "part2.csv").unlink()
        (obs / "part1.csv").write_text("pid,val\n1,9.5\n")
        with pytest.raises(SourceVersionError):
            import_src(_cfg(), data_dir=src, verbose=False)

    def test_partial_raw_set_with_unchanged_files_is_a_change(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        src.joinpath(*FOLDER, "obs", "part2.csv").unlink()
        with pytest.raises(
            SourceVersionError, match=r"lacks the raw files of table\(s\) \['obs'\]"
        ):
            import_src(_cfg(), data_dir=src, verbose=False)

    def test_raw_files_removed_altogether_keep_the_import(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        for part in ("part1.csv", "part2.csv"):
            src.joinpath(*FOLDER, "obs", part).unlink()
        order = _spy_order(monkeypatch)
        import_src(_cfg(), data_dir=src, tables=["obs"], verbose=False)
        assert order == []
        assert _marker(src)["state"] == "complete"


class TestImportMarker:
    def test_unchanged_import_does_not_touch_the_marker(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        written: list[str] = []
        real = importer.write_marker

        def spy(src_dir: Path, marker: Any) -> None:
            written.append(marker["state"])
            real(src_dir, marker)

        monkeypatch.setattr(importer, "write_marker", spy)
        order = _spy_order(monkeypatch)
        import_src(_cfg(), data_dir=src, verbose=False)
        assert order == [] and written == []
        assert _marker(src)["state"] == "complete"

    def test_record_of_a_removed_table_is_dropped(self, src: Path) -> None:
        folder = src.joinpath(*FOLDER)
        marker = mk.new_marker(_cfg(), "raw")
        marker["tables"]["gone"] = {
            "expected": 1, "observed": 1, "written": 1, "accepted": False, "inputs": [],
        }  # fmt: skip
        mk.write_marker(folder, marker)
        import_src(_cfg(), data_dir=src, verbose=False)
        assert _marker(src)["state"] == "complete"
        assert set(_marker(src)["tables"]) == {"pat", "obs", "evt"}
        assert check_src_fingerprint(_cfg(), src).ok
        attach_src(_cfg(), data_dir=src)

    def test_import_table_holds_the_folder_lock(self, tmp_path: Path) -> None:
        cfg = _build(None, None)
        folder = tmp_path / "toy"
        _write_raw(folder)
        with mk.import_lock(folder):
            with pytest.raises(SourceVersionError, match="being imported by another process"):
                import_table("toy", cfg.tables["pat"], data_dir=tmp_path, force=True, verbose=False)
        assert not (folder / "pat.parquet").exists()
        import_table("toy", cfg.tables["pat"], data_dir=tmp_path, verbose=False)
        assert (folder / "pat.parquet").exists()
        assert not (folder / mk.LOCK_FILE).exists()

    def test_header_with_a_quoted_newline(self, tmp_path: Path) -> None:
        folder = tmp_path / "toy"
        folder.mkdir()
        (folder / "q.csv").write_text('"A\nB",C\n1,x\n')
        cfg = _build(
            None,
            {
                "q": {
                    "files": "q.csv",
                    "cols": {
                        "k": {"name": "A\nB", "spec": "col_integer"},
                        "c": {"name": "C", "spec": "col_character"},
                    },
                }
            },
        )
        tbl = cfg.tables["q"]
        assert set(importer._read_csv_files(folder, tbl).columns) == {"A\nB", "C"}
        assert raw_structure_errors(folder, tbl) == []
        (folder / "q.csv").write_text('"A\nB",D\n1,x\n')
        assert raw_structure_errors(folder, tbl) == ["q: column(s) ['C'] missing from q.csv"]


class TestLock:
    def test_held_lock_refuses(self, src: Path) -> None:
        with mk.import_lock(src.joinpath(*FOLDER)):
            with pytest.raises(SourceVersionError, match="another process"):
                import_src(_cfg(), data_dir=src, verbose=False)
        import_src(_cfg(), data_dir=src, verbose=False)

    def test_error_names_the_holder(self, tmp_path: Path) -> None:
        with mk.import_lock(tmp_path):
            with pytest.raises(SourceVersionError, match=f"process {os.getpid()} on "):
                with mk.import_lock(tmp_path):
                    pass

    def test_lock_is_released_with_its_file(self, tmp_path: Path) -> None:
        with mk.import_lock(tmp_path):
            assert (tmp_path / mk.LOCK_FILE).exists()
        assert not (tmp_path / mk.LOCK_FILE).exists()
        with mk.import_lock(tmp_path):
            pass

    def test_lock_is_released_on_error(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError):
            with mk.import_lock(tmp_path):
                raise RuntimeError("boom")
        with mk.import_lock(tmp_path):
            pass

    @pytest.mark.parametrize(
        "content",
        [
            json.dumps({"pid": 2**30, "host": socket.gethostname()}),
            json.dumps({"pid": os.getpid(), "host": "elsewhere.invalid"}),
            "not json",
            "",
        ],
    )
    def test_leftover_lock_file_is_no_lock(self, src: Path, content: str) -> None:
        # Only a lock held by a live process counts, whatever the file says.
        lock = src.joinpath(*FOLDER, mk.LOCK_FILE)
        lock.write_text(content)
        import_src(_cfg(), data_dir=src, verbose=False)
        assert not lock.exists()

    def test_lock_ends_with_the_process_that_holds_it(self, tmp_path: Path) -> None:
        code = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "from pricu.data.marker import import_lock\n"
            "with import_lock(Path(sys.argv[1])):\n"
            "    print('held', flush=True)\n"
            "    time.sleep(60)\n"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True
        )
        try:
            assert child.stdout is not None and child.stdout.readline().strip() == "held"
            with pytest.raises(SourceVersionError, match=f"process {child.pid} on "):
                with mk.import_lock(tmp_path):
                    pass
            assert (tmp_path / mk.LOCK_FILE).exists()  # a lock of another process is never removed
        finally:
            child.kill()
            child.wait()
        with mk.import_lock(tmp_path):  # a killed holder's leftover file does not block
            pass

    def test_lock_removed_while_waiting_is_not_taken(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A waiter on a replaced lock file must respect the current holder."""
        folder = tmp_path / "v"
        a = mk.import_lock(folder)
        a.__enter__()
        state: dict[str, Any] = {"first": True}
        real_flock = fcntl.flock

        def flock(fd: int, op: int) -> None:
            if state["first"]:  # B holds the old file open and is about to lock it
                state["first"] = False
                a.__exit__(None, None, None)
                state["c"] = mk.import_lock(folder)
                state["c"].__enter__()
            real_flock(fd, op)

        monkeypatch.setattr(mk.fcntl, "flock", flock)
        try:
            with pytest.raises(SourceVersionError, match="another process"):
                with mk.import_lock(folder):
                    pass
            assert (folder / mk.LOCK_FILE).exists()  # C's lock is intact
        finally:
            state["c"].__exit__(None, None, None)

    def test_linked_lock_path_is_refused_not_written_through(self, tmp_path: Path) -> None:
        target = tmp_path / "other.json"
        target.write_text("keep")
        folder = tmp_path / "v"
        folder.mkdir()
        (folder / mk.LOCK_FILE).symlink_to(target)
        with pytest.raises(SourceVersionError, match="link"):
            with mk.import_lock(folder):
                pass
        assert target.read_text() == "keep"

    def test_descriptor_is_closed_when_removing_the_lock_file_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = Path.unlink

        def failing(self: Path, *args: Any, **kwargs: Any) -> None:
            if self.name == mk.LOCK_FILE:
                raise PermissionError("not writable")
            real(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", failing)
            with pytest.raises(PermissionError):
                with mk.import_lock(tmp_path):
                    pass
        with mk.import_lock(tmp_path):  # the lock did not outlive the failed release
            pass


class TestMarker:
    def test_failed_write_keeps_the_old_marker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = _cfg()
        mk.write_marker(tmp_path, mk.new_marker(cfg, "raw"))

        def broken(*_a: Any, **_k: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(mk.json, "dump", broken)
        with pytest.raises(OSError, match="disk full"):
            mk.write_marker(tmp_path, mk.new_marker(cfg, "complete"))
        monkeypatch.undo()
        marker = mk.read_marker(tmp_path, cfg)
        assert marker is not None and marker["state"] == "raw"
        assert [p.name for p in tmp_path.iterdir()] == [mk.MARKER_FILE]

    @pytest.mark.parametrize(
        ("content", "match"),
        [("{", "not a readable pricu marker"), ('{"schema": 2}', "not a readable pricu marker")],
    )
    def test_unreadable(self, tmp_path: Path, content: str, match: str) -> None:
        (tmp_path / mk.MARKER_FILE).write_text(content)
        with pytest.raises(SourceVersionError, match=match):
            mk.read_marker(tmp_path)
        assert mk.folder_state(tmp_path) == mk.BROKEN

    def test_invalid_utf8_is_a_broken_marker(self, tmp_path: Path) -> None:
        (tmp_path / mk.MARKER_FILE).write_bytes(b'{"schema": 1, "state": "\xff\xfe"}')
        with pytest.raises(SourceVersionError, match="not a readable pricu marker"):
            mk.read_marker(tmp_path)
        assert mk.folder_state(tmp_path, _cfg()) == mk.BROKEN

    def test_invalid_utf8_gives_the_mark_hint(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        _write_raw(folder)
        (folder / mk.MARKER_FILE).write_bytes(b"\xff\xfe\x00")
        with pytest.raises(SourceVersionError, match="pricu mark toy@1.0"):
            attach_src(_cfg(), data_dir=tmp_path)

    def test_other_version(self, tmp_path: Path) -> None:
        mk.write_marker(tmp_path, mk.new_marker(_cfg(), "raw"))
        other = _cfg().model_copy(update={"version": "2.0"})
        with pytest.raises(SourceVersionError, match="belongs to toy@1.0, not toy@2.0"):
            mk.read_marker(tmp_path, other)


class TestFingerprint:
    def test_raw_folder(self, src: Path) -> None:
        report = check_src_fingerprint(_cfg(), src)
        assert report.ok and report.state == "raw"
        assert sorted(report.uncounted) == ["evt", "obs", "pat"]  # CSV rows: counted on import

    def test_headers_only(self, src: Path) -> None:
        # The CSV precheck reads only the header.
        with src.joinpath(*FOLDER, "obs", "part2.csv").open("a") as fh:
            fh.write('"unterminated\n\x00\x01\n')
        assert check_src_fingerprint(_cfg(), src).ok

    def test_physical_names_and_split_inputs(self, src: Path) -> None:
        (src.joinpath(*FOLDER, "obs", "part2.csv")).write_text("pid,value\n1,3.5\n")
        report = check_src_fingerprint(_cfg(), src)
        assert report.structure_errors == ["obs: column(s) ['val'] missing from obs/part2.csv"]
        with gzip.open(src.joinpath(*FOLDER, "PAT.csv.gz"), "wt") as fh:
            fh.write("pid,sex\n1,M\n")  # logical names, not the physical ones
        assert any(
            "['PID', 'SEX'] missing" in e
            for e in check_src_fingerprint(_cfg(), src).structure_errors
        )

    def test_raw_parquet_counted_from_footer(self, src: Path) -> None:
        folder = src.joinpath(*FOLDER)
        for i in (1, 2):
            pl.DataFrame({"pid": [i, i], "val": [1.0, 2.0]}).write_parquet(
                folder / "obs" / f"part{i}.parquet"
            )
        # Damage the data pages to exercise counting from the intact footer.
        path = folder / "obs" / "part2.parquet"
        data = bytearray(path.read_bytes())
        data[8:24] = b"\xff" * 16
        path.write_bytes(bytes(data))
        report = check_src_fingerprint(_cfg(), src)
        assert "obs" not in report.uncounted and report.ok
        report = check_src_fingerprint(_cfg(obs={"num_rows": 5}), src)
        assert report.count_mismatches == {"obs": (5, 4)}

    def test_partition_files(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        folder = src.joinpath(*FOLDER, "evt")
        (folder / "notes.txt").write_text("synthetic")
        report = check_src_fingerprint(_cfg(), src)
        assert report.ok and report.stray_files == ["evt/notes.txt"]
        (folder / "1.parquet").unlink()
        report = check_src_fingerprint(_cfg(), src)
        assert report.structure_errors == ["evt: Parquet file(s) missing: 1.parquet"]

    def test_empty_table(self, src: Path) -> None:
        src.joinpath(*FOLDER, "evt.csv").write_text("pid,item\n")
        import_src(_cfg(evt={"num_rows": 0}), data_dir=src, verbose=False)
        assert check_src_fingerprint(_cfg(evt={"num_rows": 0}), src).ok

    def test_needs_a_version(self) -> None:
        with pytest.raises(SourceVersionError, match="Name the version: e.g. 'miiv@3.1'"):
            check_src_fingerprint("miiv")


class TestMark:
    def _imported_by_hand(self, root: Path) -> Path:
        """Raw and imported files moved into a version folder, without a marker."""
        import_src(_cfg(), data_dir=root, verbose=False)
        folder = root.joinpath(*FOLDER)
        (folder / mk.MARKER_FILE).unlink()
        return folder

    def test_mark_imported_folder(self, src: Path) -> None:
        folder = self._imported_by_hand(src)
        assert mark_src_dir(_cfg(), src) == folder
        marker = _marker(src)
        assert marker["state"] == "complete"
        assert marker["tables"]["obs"]["written"] == 4
        attach_src(_cfg(), data_dir=src)

    def test_mark_raw_folder(self, tmp_path: Path) -> None:
        _write_raw(tmp_path.joinpath(*FOLDER))
        mark_src_dir(_cfg(), tmp_path)
        assert _marker(tmp_path)["state"] == "raw"
        import_src(_cfg(), data_dir=tmp_path, verbose=False)
        assert _marker(tmp_path)["state"] == "complete"

    def test_count_mismatch(self, src: Path) -> None:
        self._imported_by_hand(src)
        cfg = _cfg(obs={"num_rows": 7})
        with pytest.raises(SourceVersionError, match=r"obs: 4 rows, 7 expected"):
            mark_src_dir(cfg, src)
        with pytest.warns(SourceVersionWarning, match=r"obs \(7 expected, 4 found\)"):
            mark_src_dir(cfg, src, allow_row_count_mismatch=True)
        assert _marker(src)["tables"]["obs"]["accepted"] is True

    def test_missing_table_never_accepted(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        _write_raw(folder)
        (folder / "evt.csv").unlink()
        with pytest.raises(SourceVersionError, match="tables without files: evt"):
            mark_src_dir(_cfg(), tmp_path, allow_row_count_mismatch=True)
        assert not (folder / mk.MARKER_FILE).exists()


def test_warnings_point_at_the_caller(src: Path) -> None:
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        import_src(
            _cfg(pat={"num_rows": 3}), data_dir=src, verbose=False, allow_row_count_mismatch=True
        )
    assert [w.filename for w in rec if issubclass(w.category, SourceVersionWarning)] == [__file__]


class TestCli:
    def test_mark(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        rec: list[tuple[Any, ...]] = []

        def mark(*a: Any, **k: Any) -> Path:
            rec.append((a, k))
            return tmp_path

        monkeypatch.setattr(cli, "mark_src_dir", mark)
        argv = ["mark", "miiv@3.1", "--data-dir", str(tmp_path), "--allow-row-count-mismatch"]
        assert cli.main(argv) == 0
        assert rec == [(("miiv@3.1", tmp_path), {"allow_row_count_mismatch": True})]

    @pytest.mark.parametrize(
        ("key", "message"),
        [("miiv@3.1", "is empty or does not exist"), ("miiv", "Name the version")],
    )
    def test_mark_errors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], key: str, message: str
    ) -> None:
        assert cli.main(["mark", key, "--data-dir", str(tmp_path)]) == 1
        err = capsys.readouterr().err
        assert err.startswith("pricu: error: ") and message in err


def test_own_output_is_not_a_raw_source(tmp_path: Path) -> None:
    # ``pat.csv`` maps to ``pat.parquet``, the name the import writes.
    cfg = SourceConfig.model_validate(
        {
            "name": "toy",
            "version": "1.0",
            "id_cfg": {"patient": {"id": "pid", "position": 1}},
            "tables": {
                "pat": {
                    "files": "pat.csv",
                    "num_rows": 2,
                    "cols": {"pid": {"name": "PID", "spec": "col_integer"}},
                }
            },
        }
    )
    folder = tmp_path.joinpath(*FOLDER)
    folder.mkdir(parents=True)
    (folder / "pat.csv").write_text("PID\n1\n2\n")
    mark_src_dir(cfg, tmp_path)
    import_src(cfg, data_dir=tmp_path, verbose=False)
    assert importer.raw_inputs(folder, cfg.tables["pat"]) == ("csv", ["pat.csv"])
    assert check_src_fingerprint(cfg, tmp_path).ok
    import_src(cfg, data_dir=tmp_path, force=True, verbose=False)
    assert attach_src(cfg, data_dir=tmp_path)["pat"].lazy().collect().height == 2


class TestLinkedVersionFolder:
    def test_mark_and_import_write_into_a_linked_version_folder(self, tmp_path: Path) -> None:
        # The user's own folder gets the marker, and the importer writes there as well.
        shared = tmp_path / "shared"
        _write_raw(shared)
        root = tmp_path / "root"
        (root / "toy").mkdir(parents=True)
        (root / "toy" / "v1_0").symlink_to(shared, target_is_directory=True)
        mark_src_dir(_cfg(), data_dir=root)
        assert (shared / mk.MARKER_FILE).exists()
        import_src(_cfg(), data_dir=root, verbose=False)
        assert (shared / "pat.parquet").exists()


class TestAttachCompleteness:
    def test_table_missing_everywhere_is_an_error(self, src: Path) -> None:
        import_src(_cfg(), data_dir=src, verbose=False)
        folder = src.joinpath(*FOLDER)
        marker = _marker(src)
        assert marker["state"] == "complete"
        del marker["tables"]["obs"]
        mk.write_marker(folder, marker)
        (folder / "obs.parquet").unlink()
        with pytest.raises(SourceVersionError, match="obs"):
            attach_src(_cfg(), data_dir=src)

    def test_count_added_after_the_import_is_judged_by_the_record(self, src: Path) -> None:
        import_src(_cfg(obs={"num_rows": None}), data_dir=src, verbose=False)
        observed = _marker(src)["tables"]["obs"]["observed"]
        for count, uncounted in ((observed, []), (observed + 1, ["obs"])):
            cfg = _cfg(obs={"num_rows": count, "import_on_request": True})
            import_src(cfg, data_dir=src, verbose=False)
            assert _marker(src)["tables"]["obs"]["expected"] is None  # not imported again
            assert _marker(src)["checks"]["uncounted"] == uncounted

    def test_table_imported_on_request_may_be_absent(self, src: Path) -> None:
        cfg = _cfg(obs={"import_on_request": True})
        import_src(cfg, data_dir=src, verbose=False)
        assert _marker(src)["state"] == "complete"
        assert "obs" not in _marker(src)["tables"]
        attach_src(cfg, data_dir=src)


class TestRawParquetCounts:
    def test_callback_table_with_only_output_is_listed_as_uncounted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(TABLE_CALLBACKS, "ident", lambda df: df)
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2]}).write_parquet(folder / "pat.parquet")
        mark_src_dir(_one(99, callback="ident"), data_dir=tmp_path)  # callback: input rows unknown
        marker = _marker(tmp_path)
        assert marker["state"] == "complete"
        assert marker["checks"]["uncounted"] == ["pat"]

    def test_raw_count_is_checked_when_an_output_exists(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2, 3]}).write_parquet(folder / "pat.parquet")
        pl.DataFrame({"pid": [1, 2, 3]}).write_parquet(folder / "rawpat.parquet")
        with pytest.raises(SourceVersionError, match="pat: 3 rows, 2 expected"):
            mark_src_dir(_one(2), data_dir=tmp_path)
        with pytest.warns(SourceVersionWarning):
            mark_src_dir(_one(2), data_dir=tmp_path, allow_row_count_mismatch=True)
        record = _marker(tmp_path)["tables"]["pat"]
        assert (record["observed"], record["written"], record["accepted"]) == (3, 3, True)

    def test_matching_raw_and_output_pass(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2]}).write_parquet(folder / "pat.parquet")
        pl.DataFrame({"pid": [1, 2]}).write_parquet(folder / "rawpat.parquet")
        mark_src_dir(_one(2), data_dir=tmp_path)
        assert _marker(tmp_path)["state"] == "complete"

    def test_truncated_output_is_not_certified_by_mark(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2, 3]}).write_parquet(folder / "rawpat.parquet")
        pl.DataFrame({"pid": [1, 2]}).write_parquet(folder / "pat.parquet")
        for allow in (False, True):  # reject truncated output regardless of the override
            with pytest.raises(SourceVersionError, match="hold 2 rows, the raw input 3"):
                mark_src_dir(_one(3), data_dir=tmp_path, allow_row_count_mismatch=allow)
        assert not (folder / mk.MARKER_FILE).exists()

    def test_unreadable_raw_footer_is_a_structure_error_of_the_table(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2]}).write_parquet(folder / "pat.parquet")
        raw = folder / "rawpat.parquet"
        pl.DataFrame({"pid": [1, 2]}).write_parquet(raw)
        raw.write_bytes(raw.read_bytes()[:-20])  # cut off inside the footer
        report = check_src_fingerprint(_one(2), data_dir=tmp_path)
        assert any(e.startswith("pat: ") for e in report.structure_errors)
        with pytest.raises(SourceVersionError, match="pat: "):
            mark_src_dir(_one(2), data_dir=tmp_path)


class TestAcceptedBinding:
    def test_acceptance_does_not_outlive_a_changed_config(self, src: Path) -> None:
        with pytest.warns(SourceVersionWarning):
            import_src(_cfg(pat={"num_rows": 3}), data_dir=src, allow_row_count_mismatch=True,
                       verbose=False)  # fmt: skip
        assert _marker(src)["tables"]["pat"]["accepted"] is True
        assert check_src_fingerprint(_cfg(pat={"num_rows": 3}), data_dir=src).ok
        report = check_src_fingerprint(_cfg(pat={"num_rows": 4}), data_dir=src)
        assert "pat" in report.count_mismatches

    def test_acceptance_does_not_outlive_changed_raw_files(self, src: Path) -> None:
        with pytest.warns(SourceVersionWarning):
            import_src(_cfg(pat={"num_rows": 3}), data_dir=src, allow_row_count_mismatch=True,
                       verbose=False)  # fmt: skip
        with gzip.open(src.joinpath(*FOLDER, "PAT.csv.gz"), "wt") as fh:
            fh.write("PID,SEX\n1,M\n2,F\n")  # rewritten: another mtime, the same rows
        report = check_src_fingerprint(_cfg(pat={"num_rows": 3}), data_dir=src)
        assert "pat" in report.count_mismatches

    def test_mark_records_an_accepted_raw_only_table(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2, 3]}).write_parquet(folder / "rawpat.parquet")
        with pytest.warns(SourceVersionWarning):
            mark_src_dir(_one(2), data_dir=tmp_path, allow_row_count_mismatch=True)
        marker = _marker(tmp_path)
        assert marker["state"] == "raw"
        record = marker["tables"]["pat"]
        assert (record["expected"], record["observed"], record["written"]) == (2, 3, None)
        assert record["accepted"] is True
        assert [i["path"] for i in record["inputs"]] == ["rawpat.parquet"]
        assert record["config_digest"] == mk.table_digest(_one(2).tables["pat"])
        assert check_src_fingerprint(_one(2), data_dir=tmp_path).ok  # bound to config and files
        assert not check_src_fingerprint(_one(4), data_dir=tmp_path).ok

    def test_import_keeps_an_acceptance_made_by_mark(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2, 3]}).write_parquet(folder / "rawpat.parquet")
        with pytest.warns(SourceVersionWarning):
            mark_src_dir(_one(2), data_dir=tmp_path, allow_row_count_mismatch=True)
        with pytest.warns(SourceVersionWarning):  # no second override needed
            import_src(_one(2), data_dir=tmp_path, verbose=False)
        marker = _marker(tmp_path)
        assert marker["state"] == "complete"
        assert marker["tables"]["pat"]["accepted"] is True
        assert marker["tables"]["pat"]["written"] == 3

    def test_import_asks_again_after_the_raw_file_changed(self, tmp_path: Path) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2, 3]}).write_parquet(folder / "rawpat.parquet")
        with pytest.warns(SourceVersionWarning):
            mark_src_dir(_one(2), data_dir=tmp_path, allow_row_count_mismatch=True)
        pl.DataFrame({"pid": [1, 2, 3, 4]}).write_parquet(folder / "rawpat.parquet")
        with pytest.raises(SourceVersionError, match="'pat'"):
            import_src(_one(2), data_dir=tmp_path, verbose=False)

    def test_accepted_raw_only_record_does_not_complete_a_partial_import(self, src: Path) -> None:
        folder = src.joinpath(*FOLDER)
        (folder / "PAT.csv.gz").unlink()
        pl.DataFrame({"PID": [1, 2, 3], "SEX": ["M", "F", "M"]}).write_parquet(
            folder / "rawpat.parquet"
        )
        cfg = _cfg(pat={"files": "rawpat.csv"})
        with pytest.warns(SourceVersionWarning):
            mark_src_dir(cfg, data_dir=src, allow_row_count_mismatch=True)
        assert _marker(src)["tables"]["pat"]["accepted"] is True
        import_src(cfg, data_dir=src, tables=["obs", "evt"], verbose=False)
        assert _marker(src)["state"] == "importing"  # pat has a record, but nothing written

    def test_acceptance_is_checked_on_the_snapshot_the_import_compares(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = _cfg(pat={"num_rows": 3})
        with pytest.warns(SourceVersionWarning):
            import_src(cfg, data_dir=src, allow_row_count_mismatch=True, verbose=False)
        real = importer.acceptance_holds

        def replace_raw_after(*args: Any, **kwargs: Any) -> bool:
            held = real(*args, **kwargs)
            with gzip.open(src.joinpath(*FOLDER, "PAT.csv.gz"), "wt") as fh:
                fh.write("PID,SEX\n1,M\n2,F\n3,M\n4,F\n")  # swapped once the acceptance held
            return held

        monkeypatch.setattr(importer, "acceptance_holds", replace_raw_after)
        with pytest.raises(SourceVersionError, match="changed while it was imported"):
            import_src(cfg, data_dir=src, tables=["pat"], force=True, verbose=False)

    def test_acceptance_survives_an_import_that_does_not_finish(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = tmp_path.joinpath(*FOLDER)
        folder.mkdir(parents=True)
        pl.DataFrame({"pid": [1, 2, 3]}).write_parquet(folder / "rawpat.parquet")
        with pytest.warns(SourceVersionWarning):
            mark_src_dir(_one(2), data_dir=tmp_path, allow_row_count_mismatch=True)

        def interrupted(*args: Any, **kwargs: Any) -> int:
            raise RuntimeError("interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(importer, "_import_table_into", interrupted)
            with pytest.raises(RuntimeError):
                import_src(_one(2), data_dir=tmp_path, verbose=False)
        assert _marker(tmp_path)["tables"]["pat"]["accepted"] is True
        with pytest.warns(SourceVersionWarning):  # the retry needs no second override
            import_src(_one(2), data_dir=tmp_path, verbose=False)
        assert _marker(tmp_path)["state"] == "complete"


class TestCallbackTables:
    def test_callback_table_column_exemption_is_the_only_gap(
        self, src: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(TABLE_CALLBACKS, "ident", lambda df: df)
        cfg = _cfg(obs={"callback": "ident"})
        import_src(cfg, data_dir=src, verbose=False)
        folder = src.joinpath(*FOLDER)
        pl.read_parquet(folder / "obs.parquet").drop("val").write_parquet(folder / "obs.parquet")
        attach_src(cfg, data_dir=src)  # exempt by design: the callback defines the shape
        pl.read_parquet(folder / "obs.parquet").head(1).write_parquet(folder / "obs.parquet")
        with pytest.raises(SourceVersionError, match="rows"):  # the row-count guard still works
            attach_src(cfg, data_dir=src)
        pl.read_parquet(folder / "pat.parquet").drop("sex").write_parquet(folder / "pat.parquet")
        with pytest.raises(SourceVersionError):  # a table without callback is column-checked
            attach_src(_cfg(), data_dir=src)
