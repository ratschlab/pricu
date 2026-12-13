"""Test that the R bridge links only raw inputs from the version directory.

Use synthetic files in ``tmp_path`` without starting R.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pricu.config.loader import load_src_cfg
from pricu.data.marker import LOCK_FILE, MARKER_FILE, new_marker, write_marker
from tests.import_support import link_raw_files, r_data_root

SRC = "miiv_demo"
RAW = ["hosp/admissions.csv.gz", "icu/icustays.csv.gz"]


def _links(root: Path) -> dict[str, str]:
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath) / name
            if path.is_symlink():
                out[path.relative_to(root).as_posix()] = os.readlink(path)
    return out


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A test data root with a version folder: raw files, pricu's own files and a stray file."""
    folder = tmp_path / "data" / SRC / "v2_2"
    for rel in RAW:
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(b"synthetic")
    write_marker(folder, new_marker(load_src_cfg(SRC), "complete"))
    (folder / LOCK_FILE).write_text("{}")
    (folder / "admissions.parquet").write_bytes(b"synthetic")
    (folder / "chartevents").mkdir()
    (folder / "chartevents" / "0.parquet").write_bytes(b"synthetic")
    (folder / "README.txt").write_text("synthetic")
    return tmp_path / "data"


def test_links_only_raw_inputs(data: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    root = r_data_root(data, SRC, cache)
    assert root == cache.resolve() / "r_src"
    real = (data / SRC / "v2_2").resolve()
    assert _links(root / SRC) == {rel: str(real / rel) for rel in RAW}
    assert sorted(p.name for p in (root / SRC).iterdir()) == ["hosp", "icu"]
    assert not (root / SRC / "hosp").is_symlink()  # a real folder, linked file by file


def test_rebuild_keeps_good_links_and_replaces_stale_ones(data: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    bridge = r_data_root(data, SRC, cache) / SRC
    other = tmp_path / "elsewhere"
    (other / "icu").mkdir(parents=True)
    (bridge / "icu" / "icustays.csv.gz").unlink()
    (bridge / "icu" / "icustays.csv.gz").symlink_to(other / "stale.csv.gz")
    (bridge / "old.csv").symlink_to(other / "old.csv")
    (bridge / "hosp" / "admissions.csv.gz").unlink()
    (bridge / "hosp").rmdir()
    (bridge / "hosp").symlink_to(other)  # a folder link from a flat layout

    r_data_root(data, SRC, cache)
    real = (data / SRC / "v2_2").resolve()
    assert _links(bridge) == {rel: str(real / rel) for rel in RAW}
    assert sorted(p.name for p in other.rglob("*")) == ["icu"]  # nothing written through links


def test_unchanged_links_stay(data: Path, tmp_path: Path) -> None:
    bridge = r_data_root(data, SRC, tmp_path / "cache") / SRC
    before = {rel: os.lstat(bridge / rel).st_ino for rel in RAW}
    r_data_root(data, SRC, tmp_path / "cache")
    assert {rel: os.lstat(bridge / rel).st_ino for rel in RAW} == before


def test_stale_r_import_links_are_removed(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PRICU_ADOPT_CACHE", "1")  # a cache from before the binding
    cache = tmp_path / "cache"
    imports = cache / "r_import" / SRC
    imports.mkdir(parents=True)
    flat = tmp_path / "flat"
    flat.mkdir()
    bridge = cache.resolve() / "r_src" / SRC
    (imports / "hosp").symlink_to(flat)  # a stale link into an older flat layout
    (imports / "icu").symlink_to(bridge / "icu")  # as the R script links it
    (imports / "gone").symlink_to(bridge / "gone")
    (imports / "admissions.fst").write_bytes(b"synthetic")  # R's own import
    r_data_root(data, SRC, cache)
    assert sorted(p.name for p in imports.iterdir()) == ["admissions.fst", "icu"]
    assert list(flat.iterdir()) == []


def test_real_file_in_the_way_stops(data: Path, tmp_path: Path) -> None:
    bridge = tmp_path / "cache" / "r_src" / SRC / "hosp"
    bridge.mkdir(parents=True)
    (bridge / "admissions.csv.gz").write_bytes(b"synthetic")
    with pytest.raises(FileExistsError, match="not a link"):
        r_data_root(data, SRC, tmp_path / "cache")


def test_python_import_links_are_refreshed(data: Path, tmp_path: Path) -> None:
    folder = link_raw_files(data, SRC, tmp_path / "py_import")
    (folder / RAW[0]).unlink()
    (folder / RAW[0]).symlink_to(tmp_path / "stale.csv.gz")
    (folder / "imported.parquet").write_bytes(b"synthetic")  # an import output stays
    link_raw_files(data, SRC, tmp_path / "py_import")
    real = (data / SRC / "v2_2").resolve()
    assert _links(folder) == {rel: str(real / rel) for rel in RAW}
    assert (folder / "imported.parquet").exists() and (folder / MARKER_FILE).exists()
