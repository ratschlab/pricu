"""Lane roots, cache binding, import migration, the read-only switch and the lane record.

A synthetic versioned source ``toy`` (versions 1.0 and 2.0) replaces the
bundled configurations. All data is written to ``tmp_path``. R is never
started: a fake runner plays the R probe.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.config import loader
from pricu.config.loader import load_src_cfg
from pricu.data.importer import import_src
from pricu.data.marker import MARKER_FILE, read_marker
from tests.comparison import conftest as cconf
from tests.comparison import lane, lane_record, r_commands
from tests.comparison import test_grid_comparison as tgrid
from tests.comparison.lane_record import LaneRecord
from tests.import_support import LaneLayoutError, discover_sources, lane_key

_BASE = {
    "name": "toy",
    "url": "https://example.org/toy/2.0",
    "id_cfg": {"patient": {"id": "pid", "position": 1}},
    "tables": {
        "pat": {
            "files": "rawpat.csv",
            "num_rows": 3,
            "cols": {"pid": {"name": "pid", "spec": "col_integer"}},
        }
    },
}
_OVERLAYS = {
    "v1_0": {
        "version": "1.0",
        "url": "https://example.org/toy/1.0",
        "tables": {"pat": {"num_rows": 2}},
    },
    "v2_0": {
        "version": "2.0",
        "url": "https://example.org/toy/2.0",
        "tables": {"pat": {"num_rows": 3}},
    },
}


@pytest.fixture(autouse=True)
def toy_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Bundled configurations replaced by the synthetic source ``toy``."""
    cfg_dir = tmp_path / "config"
    (cfg_dir / "toy").mkdir(parents=True)
    (cfg_dir / "toy" / "toy.json").write_text(json.dumps(_BASE))
    for token, overlay in _OVERLAYS.items():
        (cfg_dir / "toy" / f"{token}.json").write_text(json.dumps(overlay))
    monkeypatch.setattr(loader, "_default_config_dir", lambda: cfg_dir)
    monkeypatch.setattr(lane, "NOTES", [])
    monkeypatch.setattr(lane, "_bound", set())
    monkeypatch.delenv(lane.HELD_ENV, raising=False)
    return cfg_dir


def _lane_root(tmp_path: Path, token: str = "v1_0", rows: int = 2) -> Path:
    root = tmp_path / "lane"
    folder = root / "toy" / token
    folder.mkdir(parents=True)
    (folder / "rawpat.csv").write_text("pid\n" + "".join(f"{i}\n" for i in range(rows)))
    return root


# ---------------------------------------------------------------------------
# Lane roots
# ---------------------------------------------------------------------------


def test_lane_key_names_the_version_folder(tmp_path: Path) -> None:
    root = _lane_root(tmp_path)
    assert lane_key(root, "toy") == "toy@1.0"
    assert discover_sources(str(root), ["toy"]) == ["toy"]
    assert lane_key(tmp_path / "empty", "toy") is None


def test_two_version_folders_are_a_collection_error(tmp_path: Path) -> None:
    root = _lane_root(tmp_path)
    (root / "toy" / "v2_0").mkdir()
    with pytest.raises(LaneLayoutError, match="v1_0, v2_0"):
        discover_sources(str(root), ["toy"])


def test_unsupported_version_folder_is_an_error(tmp_path: Path) -> None:
    root = tmp_path / "lane"
    (root / "toy" / "v9_0").mkdir(parents=True)
    with pytest.raises(LaneLayoutError, match="does not support"):
        lane_key(root, "toy")


# ---------------------------------------------------------------------------
# Input binding
# ---------------------------------------------------------------------------


def test_cache_is_bound_to_its_first_inputs(tmp_path: Path) -> None:
    root, cache = _lane_root(tmp_path), tmp_path / "cache"
    lane.bind_cache_inputs(root, "toy", cache)
    bound = json.loads((cache / lane.BINDING_FILE).read_text())
    assert bound["toy"]["key"] == "toy@1.0"
    assert [f["path"] for f in bound["toy"]["inputs"]] == ["rawpat.csv"]
    lane._bound.clear()
    lane.bind_cache_inputs(root, "toy", cache)  # the same inputs pass


def test_changed_inputs_under_the_same_key_fail(tmp_path: Path) -> None:
    root, cache = _lane_root(tmp_path), tmp_path / "cache"
    lane.bind_cache_inputs(root, "toy", cache)
    lane._bound.clear()
    raw = root / "toy" / "v1_0" / "rawpat.csv"
    raw.write_text(raw.read_text() + "7\n")
    with pytest.raises(lane.CacheInputsError) as info:
        lane.bind_cache_inputs(root, "toy", cache)
    text = str(info.value)
    assert "rawpat.csv" in text and "fresh cache root" in text
    assert str(cache / lane.BINDING_FILE) in text


def test_another_version_fails(tmp_path: Path) -> None:
    root, cache = _lane_root(tmp_path), tmp_path / "cache"
    lane.bind_cache_inputs(root, "toy", cache)
    lane._bound.clear()
    os.rename(root / "toy" / "v1_0", root / "toy" / "v2_0")
    with pytest.raises(lane.CacheInputsError, match="toy@1.0 -> toy@2.0"):
        lane.bind_cache_inputs(root, "toy", cache)


def test_unbound_cache_with_references_needs_adoption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, cache = _lane_root(tmp_path, "v2_0"), tmp_path / "cache"
    grids = cache / "grid_references" / "toy" / "1h"
    grids.mkdir(parents=True)
    (grids / "_grid_metadata.json").write_text("{}")  # made from unknown inputs
    monkeypatch.delenv(lane.ADOPT_ENV, raising=False)
    with pytest.raises(lane.CacheInputsError, match=lane.ADOPT_ENV):
        lane.bind_cache_inputs(root, "toy", cache)
    assert not (cache / lane.BINDING_FILE).exists()
    monkeypatch.setenv(lane.ADOPT_ENV, "1")
    lane.bind_cache_inputs(root, "toy", cache)
    assert lane.adopted(cache) == {"toy": True}
    assert "grid_references/toy" in lane.NOTES[0]
    lane._bound.clear()
    monkeypatch.delenv(lane.ADOPT_ENV)
    lane.bind_cache_inputs(root, "toy", cache)  # bound now


def test_empty_cache_folders_need_no_adoption(tmp_path: Path) -> None:
    root, cache = _lane_root(tmp_path), tmp_path / "cache"
    for name in ("r_references", "grid_references", "r_import", "py_import"):
        (cache / name).mkdir(parents=True)
    lane.bind_cache_inputs(root, "toy", cache)
    assert lane.adopted(cache) == {"toy": False}


def test_second_session_on_one_cache_fails(tmp_path: Path) -> None:
    root, cache = _lane_root(tmp_path), tmp_path / "cache"
    lock = cache / ".locks" / "session.lock"
    lock.parent.mkdir(parents=True)
    with open(lock, "w") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held by another session
        with pytest.raises(lane.CacheInUseError, match="Another session"):
            lane.bind_cache_inputs(root, "toy", cache)


def test_worker_of_the_holding_session_may_use_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, cache = _lane_root(tmp_path), tmp_path / "cache"
    lock = cache / ".locks" / "session.lock"
    lock.parent.mkdir(parents=True)
    with open(lock, "w") as parent:
        fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held by the parent process
        monkeypatch.setenv(lane.HELD_ENV, str(cache.resolve()))  # inherited from it
        lane.bind_cache_inputs(root, "toy", cache)


# ---------------------------------------------------------------------------
# Migration of flat pricu imports
# ---------------------------------------------------------------------------


def _flat_import(root: Path, py_import: Path, rows: int) -> Path:
    """A pricu import from before version folders: links to the raw files and Parquet output."""
    flat = py_import / "toy"
    flat.mkdir(parents=True)
    (flat / "rawpat.csv").symlink_to(root / "toy" / "v1_0" / "rawpat.csv")
    pl.DataFrame({"pid": list(range(rows))}, schema={"pid": pl.Int32}).write_parquet(
        flat / "pat.parquet"
    )
    return flat


def test_flat_import_that_passes_the_checks_is_reused(tmp_path: Path) -> None:
    root, py_import = _lane_root(tmp_path), tmp_path / "cache" / "py_import"
    flat = _flat_import(root, py_import, rows=2)
    before = os.stat(flat / "pat.parquet").st_ino
    target = lane.prepare_py_import(root, "toy", py_import)
    assert target == py_import / "toy" / "v1_0"
    assert sorted(p.name for p in flat.iterdir()) == ["v1_0"]
    assert os.stat(target / "pat.parquet").st_ino == before
    assert (target / "rawpat.csv").is_symlink()
    marker = read_marker(target)
    assert marker is not None and marker["state"] == "complete"
    import_src("toy@1.0", data_dir=py_import, verbose=False)  # nothing left to do
    assert os.stat(target / "pat.parquet").st_ino == before
    assert lane.NOTES == [f"toy@1.0: moved the flat pricu import into {target} and reused it"]


def test_flat_import_that_fails_the_checks_is_imported_again(tmp_path: Path) -> None:
    root, py_import = _lane_root(tmp_path), tmp_path / "cache" / "py_import"
    _flat_import(root, py_import, rows=5)
    target = lane.prepare_py_import(root, "toy", py_import)
    marker = read_marker(target)
    assert marker is not None and marker["state"] == "raw"
    assert "imported again" in lane.NOTES[0]
    import_src("toy@1.0", data_dir=py_import, verbose=False)
    assert pl.read_parquet(target / "pat.parquet").height == 2
    marker = read_marker(target)
    assert marker is not None and marker["state"] == "complete"
    assert (root / "toy" / "v1_0" / "rawpat.csv").read_text() == "pid\n0\n1\n"


def test_interrupted_migration_resumes(tmp_path: Path) -> None:
    root, py_import = _lane_root(tmp_path), tmp_path / "cache" / "py_import"
    flat = _flat_import(root, py_import, rows=2)
    staging = flat / ".migrating_v1_0"
    staging.mkdir()
    os.rename(flat / "pat.parquet", staging / "pat.parquet")
    assert lane.migrate_flat_import(load_src_cfg("toy@1.0"), py_import)
    assert sorted(p.name for p in flat.iterdir()) == [".unchecked_v1_0", "v1_0"]
    assert sorted(p.name for p in (flat / "v1_0").iterdir()) == ["pat.parquet", "rawpat.csv"]
    assert not lane.migrate_flat_import(load_src_cfg("toy@1.0"), py_import)
    target = lane.prepare_py_import(root, "toy", py_import)  # the checks run now
    assert sorted(p.name for p in flat.iterdir()) == ["v1_0"]
    marker = read_marker(target)
    assert marker is not None and marker["state"] == "complete"


def test_another_version_folder_in_the_cache_fails(tmp_path: Path) -> None:
    root, py_import = _lane_root(tmp_path), tmp_path / "cache" / "py_import"
    (py_import / "toy" / "v2_0").mkdir(parents=True)
    with pytest.raises(lane.CacheInputsError, match="v2_0"):
        lane.prepare_py_import(root, "toy", py_import)


def test_another_version_folder_fails_before_the_flat_import_moves(tmp_path: Path) -> None:
    root, py_import = _lane_root(tmp_path), tmp_path / "cache" / "py_import"
    flat = _flat_import(root, py_import, rows=2)
    (flat / "v2_0").mkdir()
    with pytest.raises(lane.CacheInputsError, match="v2_0"):
        lane.prepare_py_import(root, "toy", py_import)
    assert sorted(p.name for p in flat.iterdir()) == ["pat.parquet", "rawpat.csv", "v2_0"]


def test_run_stopped_after_the_move_checks_the_import_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, py_import = _lane_root(tmp_path), tmp_path / "cache" / "py_import"
    _flat_import(root, py_import, rows=2)
    check = lane.mark_src_dir

    def _stop(*_a: object, **_k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(lane, "mark_src_dir", _stop)
    with pytest.raises(KeyboardInterrupt):
        lane.prepare_py_import(root, "toy", py_import)
    monkeypatch.setattr(lane, "mark_src_dir", check)
    target = lane.prepare_py_import(root, "toy", py_import)
    marker = read_marker(target)
    assert marker is not None and marker["state"] == "complete"
    assert "reused it" in lane.NOTES[-1]


def test_staging_folder_that_is_a_link_is_refused(tmp_path: Path) -> None:
    root, py_import = _lane_root(tmp_path), tmp_path / "cache" / "py_import"
    flat = _flat_import(root, py_import, rows=2)
    outside = tmp_path / "outside"
    outside.mkdir()
    (flat / ".migrating_v1_0").symlink_to(outside)
    with pytest.raises(lane.CacheInputsError, match="is a link"):
        lane.prepare_py_import(root, "toy", py_import)
    assert list(outside.iterdir()) == []


def test_comparison_import_binds_migrates_and_imports_the_lane_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, cache = _lane_root(tmp_path), tmp_path / "cache"
    _flat_import(root, cache / "py_import", rows=2)
    monkeypatch.setattr(cconf, "_TEST_DATA_DIR", str(root))
    monkeypatch.setattr(cconf, "_TEST_CACHE_DIR", cache)
    monkeypatch.setattr(cconf, "RECORD", LaneRecord())
    monkeypatch.setenv(lane.ADOPT_ENV, "1")  # the flat import predates the binding
    importer: Any = cconf.import_source_for_comparison.__wrapped__()
    assert importer("toy") == cache / "py_import"
    assert lane.adopted(cache) == {"toy": True}
    assert "adopted the cache" in lane.NOTES[0]
    marker = read_marker(cache / "py_import" / "toy" / "v1_0")
    assert marker is not None and marker["state"] == "complete"
    assert cconf.RECORD.datasets["toy"].inputs_digest is not None


# ---------------------------------------------------------------------------
# PRICU_R_REFERENCES_READONLY
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"), [(None, False), ("", False), ("0", False), ("1", True)]
)
def test_parse_readonly(raw: str | None, expected: bool) -> None:
    assert lane_record.parse_readonly(raw) is expected


def test_parse_readonly_rejects_other_values() -> None:
    with pytest.raises(ValueError, match=lane_record.READONLY_ENV):
        lane_record.parse_readonly("yes")


PROBED: list[str] = []


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The comparison conftest pointed at the toy lane. No R process may start."""
    root = _lane_root(tmp_path)
    monkeypatch.setattr(cconf, "_TEST_DATA_DIR", str(root))
    monkeypatch.setattr(cconf, "_TEST_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(cconf, "RECORD", LaneRecord())
    monkeypatch.setattr(cconf, "probe_r", lambda _bin, name: PROBED.append(name))
    monkeypatch.setattr(tgrid, "_TEST_DATA_DIR", str(root))
    monkeypatch.setattr(tgrid, "_TEST_CACHE_DIR", tmp_path / "cache")
    lane.bind_cache_inputs(root, "toy", tmp_path / "cache")

    def _no_r(*_a: object, **_k: object) -> None:
        raise AssertionError("R must not run")

    monkeypatch.setattr(cconf, "run_process_tree", _no_r)
    monkeypatch.setattr(tgrid, "run_process_tree", _no_r)
    monkeypatch.setenv(lane_record.READONLY_ENV, "1")
    return tmp_path / "cache"


def test_readonly_missing_reference_fails(harness: Path) -> None:
    gen: Any = cconf.generate_r_reference.__wrapped__("conda", True, harness / "r_references")
    PROBED.clear()
    with pytest.raises(pytest.fail.Exception, match="forbids generating"):
        gen("toy", ["hr"], 1.0)
    assert PROBED == ["toy"]  # the R side is probed also after a failure
    entry = cconf.RECORD.datasets["toy"].cache["reference"]["1h"]
    assert entry == {"key": cconf._compute_cache_hash("toy"), "hit": False}


def test_readonly_stale_reference_fails_and_is_kept(harness: Path) -> None:
    src_dir = harness / "r_references" / "toy" / "1h"
    src_dir.mkdir(parents=True)
    (src_dir / "_metadata.json").write_text('{"hr": {}}')
    (src_dir / "_cache_hash").write_text("stale")
    gen: Any = cconf.generate_r_reference.__wrapped__("conda", True, harness / "r_references")
    with pytest.raises(pytest.fail.Exception, match="missing or stale"):
        gen("toy", ["hr"], 1.0)
    assert (src_dir / "_metadata.json").exists()


def _cached_reference(cache: Path, *, parquet: bool = True, key: bool = True) -> Path:
    src_dir = cache / "r_references" / "toy" / "1h"
    src_dir.mkdir(parents=True)
    (src_dir / "_metadata.json").write_text('{"hr": {"file": "hr_1h.parquet"}}')
    if parquet:
        (src_dir / "hr_1h.parquet").write_bytes(b"")
    if key:
        (src_dir / "_cache_hash").write_text(cconf._compute_cache_hash("toy"))
    return src_dir


def test_readonly_cached_reference_is_a_hit(harness: Path) -> None:
    src_dir = _cached_reference(harness)
    gen: Any = cconf.generate_r_reference.__wrapped__("conda", True, harness / "r_references")
    assert gen("toy", ["hr"], 1.0) == src_dir
    assert cconf.RECORD.datasets["toy"].cache["reference"]["1h"]["hit"] is True


@pytest.mark.parametrize("missing", ["parquet", "key"])
def test_readonly_reference_without_parquet_or_key_is_a_miss(harness: Path, missing: str) -> None:
    _cached_reference(harness, parquet=missing != "parquet", key=missing != "key")
    gen: Any = cconf.generate_r_reference.__wrapped__("conda", True, harness / "r_references")
    with pytest.raises(pytest.fail.Exception, match="missing or stale"):
        gen("toy", ["hr"], 1.0)


def test_binding_is_checked_before_stale_grids_are_deleted(
    harness: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(lane_record.READONLY_ENV)
    lane._bound.clear()
    raw = Path(str(cconf._TEST_DATA_DIR)) / "toy" / "v1_0" / "rawpat.csv"
    raw.write_text(raw.read_text() + "9\n")  # inputs other than the bound ones
    src_dir = harness / "grid_references" / "toy" / "1h"
    src_dir.mkdir(parents=True)
    (src_dir / "_grid_metadata.json").write_text("{}")
    (src_dir / "_override_hash").write_text("stale")
    gen: Any = tgrid.grid_r_reference.__wrapped__("conda", True)
    with pytest.raises(lane.CacheInputsError):
        gen("toy", 1.0)
    assert (src_dir / "_grid_metadata.json").exists()


def test_readonly_missing_id_tables_fail(harness: Path) -> None:
    ensure: Any = cconf.ensure_id_tables_r_references_for_source.__wrapped__(
        "conda", True, harness / "r_id_tables"
    )
    with pytest.raises(pytest.fail.Exception, match="id_table reference of toy@1.0"):
        ensure("toy")


def test_readonly_stale_grid_fails_and_is_kept(harness: Path) -> None:
    src_dir = harness / "grid_references" / "toy" / "1h"
    src_dir.mkdir(parents=True)
    (src_dir / "_grid_metadata.json").write_text("{}")
    (src_dir / "_override_hash").write_text("stale")
    gen: Any = tgrid.grid_r_reference.__wrapped__("conda", True)
    with pytest.raises(pytest.fail.Exception, match="grid reference of toy@1.0"):
        gen("toy", 1.0)
    assert (src_dir / "_grid_metadata.json").exists()


# ---------------------------------------------------------------------------
# Cache keys
# ---------------------------------------------------------------------------


def test_id_table_key_reads_the_base_file(toy_config: Path) -> None:
    h = hashlib.sha256()
    h.update((toy_config / "toy" / "toy.json").read_bytes())
    h.update(cconf._GENERATE_ID_TABLES_SCRIPT.read_bytes())
    h.update(r_commands.override_hash("toy").encode())
    assert cconf._compute_id_tables_cache_hash("toy") == h.hexdigest()[:16]


def test_id_table_key_of_a_missing_config_raises(toy_config: Path) -> None:
    (toy_config / "toy" / "toy.json").rename(toy_config / "toy" / "other.json")
    with pytest.raises((FileNotFoundError, ValueError)):
        cconf._compute_id_tables_cache_hash("toy")


def test_override_files_keep_matching_by_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ov = tmp_path / "overrides"
    ov.mkdir()
    for name in ("miiv.R", "miiv_demo.R", "miivx.R"):
        (ov / name).write_text("# synthetic\n")
    monkeypatch.setattr(r_commands, "OVERRIDES_DIR", ov)
    assert [p.name for p in r_commands.override_files("miiv")] == ["miiv.R", "miiv_demo.R"]
    assert [p.name for p in r_commands.override_files("miiv_demo")] == ["miiv_demo.R"]


# ---------------------------------------------------------------------------
# The comparison record
# ---------------------------------------------------------------------------


def test_config_check_by_path() -> None:
    pricu = {
        "name": "toy",
        "url": "a",
        "version": "1.0",
        "tables": {"pat": {"files": ["x.csv"], "num_rows": 2, "defaults": {}, "cols": {"a": 1}}},
    }
    ricu = {
        "name": "toy",
        "url": "b",
        "tables": {
            "pat": {"files": "x.csv", "num_rows": 5, "defaults": [], "cols": {"a": 1, "z": 2}}
        },
    }
    check = lane_record.check_config(ricu, pricu, {})
    assert check["listed"] == {
        "url": {"ricu": "b", "pricu": "a"},
        "tables.pat.num_rows": {"ricu": 5, "pricu": 2},
    }
    assert check["failed"] == {"tables.pat.cols.z": "ricu only"}
    assert not check["ok"]
    allowed = lane_record.check_config(
        ricu, pricu, {"tables.pat.cols.z": "a reason", "tables.pat.cols.q": "unused"}
    )
    assert allowed["ok"] and allowed["allowed"] == {"tables.pat.cols.z": "a reason"}
    assert allowed["unused_allow"] == ["tables.pat.cols.q"]
    assert not lane_record.check_config(None, pricu, {})["ok"]


def test_config_check_tells_booleans_from_numbers() -> None:
    check = lane_record.check_config(
        {"name": "toy", "a": True, "b": [1, False], "c": 2},
        {"name": "toy", "a": 1, "b": [1, 0], "c": 2.0},
        {},
    )
    assert check["failed"] == {"a": "differs", "b": "differs"}


def test_allow_file_is_valid() -> None:
    allow = lane_record.load_allow()
    assert allow and all(
        isinstance(reason, str) and reason
        for entries in allow.values()
        for reason in entries.values()
    )


def test_import_warnings_keep_configured_tables_and_counts_only() -> None:
    text = (
        "Warning messages:\n1: expected 10 rows but got 12 rows for table\n  `pat`\n"
        "2: Encountered parsing problems for file /x/y/rawpat.csv:\n"
        "  * [3, pid]: got 'SECRET' instead of an integer\n"
        "  * [4, pid]: got 'expected 1 rows but got 2 rows for table `pat`' instead\n"
        "  * [5, pid]: got 'expected 1 rows but got 2 rows for table `SECRET2`' instead\n"
        "3: expected 1 rows but got 2 rows for table `SECRET3`\n"
        "4: Encountered parsing problems for file /x/SECRET4.csv:\n"
    )
    found = lane_record.import_warnings(text, load_src_cfg("toy@1.0"))
    assert found == {
        "row_counts": [{"table": "pat", "expected": 10, "got": 12}],
        "parsing_problems": ["pat"],
    }
    assert "SECRET" not in json.dumps(found)


def _fake_probe(tmp_path: Path, returncode: int = 0) -> tuple[Any, list[Any]]:
    cfg_path = tmp_path / "ricu_cfg"
    cfg_path.mkdir(exist_ok=True)
    (cfg_path / "data-sources.json").write_text("[]")
    patch = tmp_path / "patch.R"
    patch.write_text("# synthetic patch\n")
    calls: list[Any] = []

    def run(cmd: list[str], env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, dict(env)))
        out = Path(cmd[cmd.index(str(lane_record.PROBE_SCRIPT)) + 3]) / "toy"
        out.mkdir(parents=True, exist_ok=True)
        probe = {
            "source": "toy",
            "r_version": "R version 0.0",
            "ricu_version": "0.0.1",
            "origin": {"Repository": "CRAN"},
            "env": {"PRICU_RICU_PATCHES": "1", "RICU_CONFIG_PATH": str(cfg_path)},
            "sourced": [str(patch), str(lane_record.PROBE_SCRIPT)],
            "functions": {"trunc_time": {"change": "replaced", "text": "function(x) x"}},
            "config": {"value": {**_BASE, "url": "https://example.org/toy/1.0", "extra": 1}},
        }
        (out / "ricu_probe.json").write_text(json.dumps(probe))
        return subprocess.CompletedProcess(cmd, returncode, "", "")

    return run, calls


def test_probe_runs_through_the_override_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = tmp_path / "cache"
    monkeypatch.setattr(cconf, "_TEST_DATA_DIR", str(_lane_root(tmp_path)))
    monkeypatch.setattr(cconf, "_TEST_CACHE_DIR", harness)
    monkeypatch.setattr(cconf, "RECORD", LaneRecord())
    ov = tmp_path / "overrides"
    ov.mkdir()
    (ov / "toy.R").write_text("# synthetic wrapper\n")
    monkeypatch.setattr(r_commands, "OVERRIDES_DIR", ov)
    run, calls = _fake_probe(tmp_path)
    monkeypatch.setattr(
        cconf, "run_process_tree", lambda cmd, timeout, extra_env: run(cmd, extra_env)
    )
    cconf.probe_r("conda", "toy")
    cconf.probe_r("conda", "toy")  # once per session
    assert len(calls) == 1
    cmd, env = calls[0]
    assert cmd.index(str(ov / "toy.R")) + 1 == cmd.index(str(lane_record.PROBE_SCRIPT))
    out = (harness / "r_probe").resolve()
    empty = str(out / "toy" / "no_data")
    assert cmd[-6:] == [empty, "toy", str(out), "0", empty, "probe"]
    # No data path from the start: the wrapper runs before the probe.
    assert env["RICU_DATA_PATH"] == empty
    assert not any(Path(empty).iterdir())
    assert env["R_PROFILE_USER"] == str(lane_record.PROBE_PROFILE)
    ds = cconf.RECORD.datasets["toy"]
    assert ds.r is not None and ds.r["functions"] == {
        "trunc_time": {"change": "replaced", "sha256": hashlib.sha256(b"function(x) x").hexdigest()}
    }
    assert ds.r["wrapper"]["sha256"] == hashlib.sha256(b"# synthetic wrapper\n").hexdigest()
    assert ds.r["wrapper"]["applied"] is True
    assert [s["sha256"] for s in ds.r["sourced"]] == [
        hashlib.sha256(b"# synthetic patch\n").hexdigest()
    ]
    files = ds.r["RICU_CONFIG_PATH_files"][str(tmp_path / "ricu_cfg")]
    assert files == {"data-sources.json": hashlib.sha256(b"[]").hexdigest()}


def test_probe_without_data_runs_without_a_wrapper_that_needs_data(tmp_path: Path) -> None:
    run, calls = _fake_probe(tmp_path)
    wrapper = tmp_path / "toy.R"
    wrapper.write_text("# synthetic wrapper that needs data\n")

    def _wrapper_fails(cmd: list[str], env: Mapping[str, str]) -> Any:
        if str(wrapper) in cmd:
            calls.append((cmd, dict(env)))
            return subprocess.CompletedProcess(cmd, 1, "", "")
        return run(cmd, env)

    out = tmp_path / "probe_out"
    cmd = ["Rscript", str(wrapper), str(lane_record.PROBE_SCRIPT)]
    cmd += lane_record.probe_args("toy", out)
    r_side, _ = lane_record.run_probe(_wrapper_fails, cmd, out, "toy")
    assert [str(wrapper) in c for c, _ in calls] == [True, False]
    assert all(env["RICU_DATA_PATH"] == str(out / "toy" / "no_data") for _, env in calls)
    assert r_side["wrapper"]["applied"] is False
    assert "without it" in lane.NOTES[-1]


def test_probe_hashes_the_json_config_files_only(tmp_path: Path) -> None:
    cfg = tmp_path / "ricu_cfg"
    (cfg / "data-sources").mkdir(parents=True)
    (cfg / "data-sources" / "toy.json").write_text("{}")
    (cfg / "raw.csv").write_text("pid\n")
    (tmp_path / "elsewhere.json").write_text("{}")
    (cfg / "linked.json").symlink_to(tmp_path / "elsewhere.json")
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "x.json").write_text("{}")
    (cfg / "linked_folder").symlink_to(tmp_path / "folder")
    r_side, _ = lane_record.summarize_probe({"env": {"RICU_CONFIG_PATH": str(cfg)}})
    assert r_side["RICU_CONFIG_PATH_files"][str(cfg)] == {
        "data-sources/toy.json": hashlib.sha256(b"{}").hexdigest(),
        "linked.json": "link, not read",
    }


def test_probe_records_the_user_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = tmp_path / "user.Rprofile"
    profile.write_text("# synthetic user profile\n")
    monkeypatch.setenv("R_PROFILE_USER", str(profile))
    run, calls = _fake_probe(tmp_path)
    out = tmp_path / "probe_out"
    cmd = ["Rscript", str(lane_record.PROBE_SCRIPT), *lane_record.probe_args("toy", out)]
    r_side, _ = lane_record.run_probe(run, cmd, out, "toy")
    assert calls[0][1]["PRICU_PROBE_USER_PROFILE"] == str(profile)
    assert (
        r_side["user_profile"]["sha256"]
        == hashlib.sha256(b"# synthetic user profile\n").hexdigest()
    )
    # The profile's own source() calls are recorded: the hook is set before it runs.
    text = lane_record.PROBE_PROFILE.read_text()
    assert text.index("source <- function") < text.index("sys.source(user_profile")


def _record(tmp_path: Path, returncode: int = 0) -> dict[str, Any]:
    root = _lane_root(tmp_path) if not (tmp_path / "lane").exists() else tmp_path / "lane"
    record = LaneRecord()
    cfg = load_src_cfg("toy@1.0")
    lane_dir = root / "toy" / "v1_0"
    run, _ = _fake_probe(tmp_path, returncode)
    out = tmp_path / "probe_out"
    cmd = ["Rscript", str(lane_record.PROBE_SCRIPT), str(root), "toy", str(out), "0", "x", "probe"]
    record.probe(cfg, lane_dir, lambda: lane_record.run_probe(run, cmd, out, "toy"))
    record.cache(cfg, lane_dir, "reference", "1h", "k1", True)
    record.cache(cfg, lane_dir, "reference", "1h", "k1", False)
    record.r_output(cfg, lane_dir, "expected 2 rows but got 3 rows for table `pat`")
    return record.build(str(root), tmp_path / "cache", {"toy": {"extra": "a reason"}})


def test_record_is_deterministic_and_checks_the_config(tmp_path: Path) -> None:
    first, second = _record(tmp_path), _record(tmp_path)
    assert first == second
    assert "updated" not in json.dumps(first)
    lane_record.write_record(first, tmp_path / "a.json")
    lane_record.write_record(second, tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert first["ok"]
    check = first["config_check"]["toy"]
    assert check["allowed"] == {"extra": "a reason"}
    assert check["listed"] == {"tables.pat.num_rows": {"ricu": 3, "pricu": 2}}
    assert first["datasets"]["toy"]["cache_adopted"] is False
    assert first["datasets"]["toy"]["cache_keys"] == {
        "reference": {"1h": {"key": "k1", "hit": False}}
    }
    assert first["r_import_warnings"]["toy"]["row_counts"] == [
        {"table": "pat", "expected": 2, "got": 3}
    ]
    assert "function(x) x" not in json.dumps(first)


def test_failed_probe_fails_the_record(tmp_path: Path) -> None:
    record = _record(tmp_path, returncode=1)
    assert not record["ok"]
    assert record["r"]["toy"] == {"error": "the probe failed (exit status 1)"}


def test_record_replaces_a_link_instead_of_writing_through_it(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep\n")
    path = tmp_path / "record.json"
    path.symlink_to(victim)
    lane_record.write_record({"a": 1}, path)
    assert victim.read_text() == "keep\n"
    assert not path.is_symlink() and json.loads(path.read_text()) == {"a": 1}


def test_record_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(lane_record.RECORD_ENV, raising=False)
    assert lane_record.record_path(tmp_path) == tmp_path / "comparison_record.json"
    monkeypatch.setenv(lane_record.RECORD_ENV, str(tmp_path / "x.json"))
    assert lane_record.record_path(tmp_path) == tmp_path / "x.json"


def test_marker_of_lane_folder_is_recorded_without_its_time(tmp_path: Path) -> None:
    from pricu.data.marker import new_marker, write_marker

    root = _lane_root(tmp_path)
    write_marker(root / "toy" / "v1_0", new_marker(load_src_cfg("toy@1.0"), "raw"))
    assert (root / "toy" / "v1_0" / MARKER_FILE).exists()
    record = _record(tmp_path)
    marker = record["datasets"]["toy"]["lane_marker"]
    assert marker["state"] == "raw" and "updated" not in marker
