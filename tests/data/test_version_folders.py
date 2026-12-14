"""Test version-folder selection and diagnostics for unusable folders with synthetic fixtures."""

from __future__ import annotations

import logging
import shutil
import subprocess
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import SourceVersionError, SourceVersionWarning, load_src_cfg
from pricu.config.models import SourceConfig
from pricu.data import env as env_mod
from pricu.data import paths
from pricu.data.env import attach_src, detach_src, get_src
from pricu.data.marker import MARKER_FILE, new_marker, write_marker
from pricu.data.paths import move_instructions, resolve_src_dir, table_parquet_paths


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(paths, "_warned", set())
    saved = dict(env_mod._registry)
    yield
    env_mod._registry.clear()
    env_mod._registry.update(saved)


def _complete_marker(cfg: SourceConfig, folder: Path) -> dict[str, Any]:
    """Create empty imports for all tables and return their records in a ``complete`` marker."""
    marker = new_marker(cfg, "complete")
    for name, tbl in cfg.tables.items():
        if tbl.import_on_request:
            continue
        for path in table_parquet_paths(folder, tbl):
            path.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame({c: [] for c in tbl.ricu_col_names}).write_parquet(path)
        marker["tables"][name] = {
            "expected": tbl.num_rows, "observed": 0, "written": 0, "accepted": False,
            "inputs": [], "config_digest": "synthetic",
        }  # fmt: skip
    return marker


def _folder(root: Path, key: str, state: str | None) -> Path:
    """Create a folder with the given marker state or an unmarked file for ``None``."""
    cfg = load_src_cfg(key)
    assert cfg.version is not None
    folder = paths.version_data_dir(cfg.name, cfg.version, root)
    folder.mkdir(parents=True)
    if state is None:
        (folder / "admissions.csv.gz").write_bytes(b"synthetic")
    elif state == "complete":
        write_marker(folder, _complete_marker(cfg, folder))
    else:
        write_marker(folder, new_marker(cfg, state))
    return folder


class TestImplicit:
    def test_attach_latest_complete(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        _folder(tmp_path, "miiv@2.2", "complete")
        _folder(tmp_path, "miiv@3.1", "raw")
        caplog.set_level(logging.INFO, logger="pricu")
        env = attach_src("miiv", tmp_path)
        assert env.config.key == "miiv@2.2"
        assert env.src_dir == tmp_path / "miiv" / "v2_2"
        assert "Using miiv@2.2" in caplog.text and "latest supported: 3.1" in caplog.text

    def test_several_complete_warn_once(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@2.2", "complete")
        _folder(tmp_path, "miiv@3.1", "complete")
        with pytest.warns(SourceVersionWarning, match=r"\(2.2, 3.1\); using miiv@3.1"):
            assert attach_src("miiv", tmp_path).config.key == "miiv@3.1"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            attach_src("miiv", tmp_path)

    def test_import_prefers_unfinished(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@2.2", "importing")
        _folder(tmp_path, "miiv@3.1", "complete")
        assert resolve_src_dir("miiv", tmp_path, "import").cfg.key == "miiv@2.2"
        assert resolve_src_dir("miiv", tmp_path, "attach").cfg.key == "miiv@3.1"

    def test_import_falls_back_to_complete(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@2.2", "complete")
        assert resolve_src_dir("miiv", tmp_path, "import").cfg.key == "miiv@2.2"

    def test_download_latest_supported(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@2.2", "complete")
        resolved = resolve_src_dir("miiv", tmp_path, "download")
        assert (resolved.cfg.key, resolved.state) == ("miiv@3.1", "absent")
        assert resolved.src_dir == tmp_path / "miiv" / "v3_1"

    def test_nothing_imported(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@3.1", "downloading")
        with pytest.raises(SourceVersionError, match=r"miiv@3.1: downloading; .*pricu download"):
            attach_src("miiv", tmp_path)
        with pytest.raises(SourceVersionError, match=r"none; download it with `pricu download"):
            attach_src("miiv_demo", tmp_path)

    def test_unmarked_folder_blocks_the_choice(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@2.2", "complete")
        _folder(tmp_path, "miiv@3.1", None)
        for entry in ("attach", "import", "download"):
            with pytest.raises(SourceVersionError, match=r"(?s)no marker.*pricu mark miiv@3.1"):
                resolve_src_dir("miiv", tmp_path, entry)


class TestExplicit:
    def test_unmarked_and_broken(self, tmp_path: Path) -> None:
        folder = _folder(tmp_path, "miiv@3.1", None)
        with pytest.raises(SourceVersionError, match="has no marker"):
            attach_src("miiv@3.1", tmp_path)
        (folder / MARKER_FILE).write_text("{")
        with pytest.raises(SourceVersionError, match="marker pricu cannot read"):
            resolve_src_dir("miiv@3.1", tmp_path, "import")

    def test_other_versions_do_not_matter(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@3.1", None)
        _folder(tmp_path, "miiv@2.2", "complete")
        assert attach_src("miiv@2.2", tmp_path).config.key == "miiv@2.2"

    def test_not_imported(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@3.1", "raw")
        with pytest.raises(SourceVersionError, match=r"state: raw\): import it"):
            attach_src("miiv@3.1", tmp_path)
        with pytest.raises(SourceVersionError, match=r"state: absent\): download it"):
            attach_src("miiv@2.2", tmp_path)

    def test_versionless_config(self, tmp_path: Path) -> None:
        cfg = load_src_cfg("mimic_demo").model_copy(update={"version": None})
        resolved = resolve_src_dir(cfg, tmp_path, "attach")
        assert resolved.src_dir == tmp_path / "mimic_demo"


class TestFlatData:
    def test_two_versions_ask_to_choose(self, tmp_path: Path) -> None:
        (tmp_path / "miiv").mkdir()
        (tmp_path / "miiv" / "admissions.csv.gz").write_bytes(b"synthetic")
        with pytest.raises(SourceVersionError) as err:
            attach_src("miiv", tmp_path)
        msg = str(err.value)
        assert "cannot tell them apart" in msg
        assert msg.index("for version 3.1:") < msg.index("for version 2.2:")
        assert "pricu mark miiv@2.2 --data-dir" in msg and "pricu never moves your data" in msg

    def test_one_version(self, tmp_path: Path) -> None:
        (tmp_path / "mimic_demo").mkdir()
        (tmp_path / "mimic_demo" / "ADMISSIONS.csv").write_bytes(b"synthetic")
        with pytest.raises(SourceVersionError, match="if this is version 1.4, move it with"):
            resolve_src_dir("mimic_demo", tmp_path, "import")

    def test_files_beside_version_folders_warn_once(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@3.1", "complete")
        (tmp_path / "miiv" / "README.txt").write_text("synthetic")
        (tmp_path / "miiv" / ".DS_Store").write_text("synthetic")
        with pytest.warns(SourceVersionWarning, match=r"\(README.txt\); they are ignored"):
            attach_src("miiv", tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            attach_src("miiv", tmp_path)

    @pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
    def test_move_instructions_run(self, tmp_path: Path) -> None:
        root = tmp_path / "data dir"  # Exercise path quoting.
        family = root / "miiv"
        (family / "hosp").mkdir(parents=True)
        (family / "hosp" / "admissions.csv.gz").write_bytes(b"synthetic")
        (family / ".hidden").write_text("synthetic")
        (family / "LICENSE.txt").write_text("synthetic")
        lines = move_instructions("miiv", "3.1", root).splitlines()
        assert lines[-1] == f"pricu mark miiv@3.1 --data-dir '{root}'"
        subprocess.run(["sh", "-c", "\n".join(lines[:-1])], check=True)
        target = family / "v3_1"
        assert sorted(p.name for p in family.iterdir()) == ["v3_1"]
        assert sorted(p.name for p in target.iterdir()) == [".hidden", "LICENSE.txt", "hosp"]


class TestRegistry:
    def test_failed_replacement_keeps_the_attached_version(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _folder(tmp_path, "miiv@3.1", "complete")
        _folder(tmp_path, "miiv@2.2", "raw")
        attached = attach_src("miiv@3.1", tmp_path)
        with pytest.raises(SourceVersionError):
            attach_src("miiv@2.2", tmp_path)
        assert get_src("miiv") is attached and get_src("miiv@3.1") is attached
        with pytest.raises(KeyError, match="miiv@2.2 is not attached; miiv@3.1 is"):
            get_src("miiv@2.2")

        folder = tmp_path / "miiv" / "v2_2"
        write_marker(folder, _complete_marker(load_src_cfg("miiv@2.2"), folder))
        caplog.set_level(logging.INFO, logger="pricu")
        replaced = attach_src("miiv@2.2", tmp_path)
        assert get_src("miiv") is replaced
        assert "Attached miiv@2.2 in place of miiv@3.1" in caplog.text
        assert repr(replaced).startswith("SourceEnv('miiv@2.2'")

    def test_detach_with_another_version_key_detaches_nothing(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@3.1", "complete")
        attach_src("miiv@3.1", tmp_path)
        with pytest.raises(KeyError, match="miiv@2.2 is not attached; miiv@3.1 is"):
            detach_src("miiv@2.2")
        assert get_src("miiv").config.key == "miiv@3.1"
        detach_src("miiv@3.1")
        with pytest.raises(KeyError, match="not attached"):
            get_src("miiv")

    def test_detach_by_name(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@3.1", "complete")
        attach_src("miiv@3.1", tmp_path)
        detach_src("miiv")
        with pytest.raises(KeyError, match="not attached"):
            get_src("miiv")

    def test_config_with_version(self, tmp_path: Path) -> None:
        _folder(tmp_path, "miiv@2.2", "complete")
        cfg: SourceConfig = load_src_cfg("miiv@2.2")
        assert attach_src(cfg, tmp_path).src_dir == tmp_path / "miiv" / "v2_2"
