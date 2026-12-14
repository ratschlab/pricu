"""Import handling for integration and comparison tests.

Use :func:`has_raw_files` to skip absent sources. Record errors importing
present sources as :class:`ImportFailed` so dependent tests fail.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, TypeVar

import pytest

from pricu.config.loader import (
    is_version,
    list_available_sources,
    list_src_versions,
    load_src_cfg,
    version_token,
)
from pricu.config.models import SourceConfig
from pricu.data.importer import _check_csv_availability, raw_inputs
from pricu.data.marker import new_marker, write_marker
from pricu.data.paths import src_cfg_dir

_T = TypeVar("_T")


class LaneLayoutError(ValueError):
    """A test data root with several version folders of a dataset, or one of an unsupported version."""


def lane_key(test_data_dir: str | Path, source_name: str) -> str | None:
    """The key of the version a test data root holds for a source, ``None`` if it holds none.

    A root holds one version folder per dataset, so each run tests exactly
    one version. Comparing versions takes one root per version.

    Raises:
        LaneLayoutError: If the source folder holds several version folders,
            or one of a version pricu does not support.
    """
    family = Path(test_data_dir) / source_name
    versions = list_src_versions(source_name)
    if not versions:  # versionless: the source folder itself
        return source_name if family.is_dir() else None
    tokens = {version_token(v): v for v in versions}
    found = (
        sorted(
            p.name
            for p in family.iterdir()
            if p.is_dir() and p.name.startswith("v") and is_version(p.name[1:].replace("_", "."))
        )
        if family.is_dir()
        else []
    )
    if len(found) > 1:
        raise LaneLayoutError(
            f"{family} holds the version folders {', '.join(found)}. A test data root holds "
            "one version per dataset: give each version its own root."
        )
    if not found:
        return None
    if found[0] not in tokens:
        raise LaneLayoutError(
            f"{family / found[0]} is a version pricu does not support ({', '.join(versions)})"
        )
    return f"{source_name}@{tokens[found[0]]}"


def lane_src_cfg(test_data_dir: str | Path, source_name: str) -> SourceConfig:
    """The configuration of the version in the test data root, else of the default version."""
    return load_src_cfg(lane_key(test_data_dir, source_name) or source_name)


def source_dir_in(test_data_dir: str | Path, source_name: str) -> Path:
    """Folder of a source in a test data root: ``<root>/<name>/v<token>/`` of the version it holds."""
    return src_cfg_dir(lane_src_cfg(test_data_dir, source_name), Path(test_data_dir))


def discover_sources(test_data_dir: str | None, names: Sequence[str] | None = None) -> list[str]:
    """Sources (of *names*, default all) whose version folder exists in the test data root.

    Raises:
        LaneLayoutError: If a source has several version folders in the root.
    """
    if not test_data_dir or not Path(test_data_dir).exists():
        return []
    known = list_available_sources()
    return [
        n
        for n in (names or known)
        if n in known
        and lane_key(test_data_dir, n) is not None
        and source_dir_in(test_data_dir, n).is_dir()
    ]


def has_raw_files(test_data_dir: str | None, source_name: str) -> bool:
    """Return whether the source's version folder contains usable raw inputs.

    Apply the ``import_src`` rule requiring all CSV files for at least one
    configured table or their raw Parquet counterparts. Treat missing inputs
    as absence and surface import errors when usable inputs are present.
    """
    if not test_data_dir:
        return False
    cfg = lane_src_cfg(test_data_dir, source_name)
    available, _missing = _check_csv_availability(
        source_dir_in(test_data_dir, source_name), cfg, list(cfg.tables), verbose=False
    )
    return bool(available)


def _sync_links(root: Path, wanted: Mapping[str, Path], *, prune_dirs: bool) -> None:
    """Make *root* hold the link ``root/rel -> target`` of each wanted entry and no other link.

    A correct link stays, so a reader of the folder sees no gap, and a stale
    one is replaced in a single rename. Only links and, with *prune_dirs*,
    empty folders are removed. Nothing is created or written through a link:
    a linked folder on the way to an entry is replaced by a real one, and a
    real file in the place of a link stops the rebuild.
    """
    if root.is_symlink():
        root.unlink()
    root.mkdir(parents=True, exist_ok=True)
    for rel, target in wanted.items():
        link = root / rel
        folder = root
        for part in Path(rel).parts[:-1]:
            folder = folder / part
            if folder.is_symlink():
                folder.unlink()
            folder.mkdir(exist_ok=True)
        if link.is_symlink():
            if Path(os.readlink(link)) == target:
                continue
        elif link.exists():
            raise FileExistsError(f"{link} is not a link; it is not replaced")
        tmp = link.with_name(f".{link.name}.{os.getpid()}.tmp")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(target)
        os.replace(tmp, link)
    keep = {root / rel for rel in wanted}
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        here = Path(dirpath)
        for name in dirnames + filenames:
            path = here / name
            if path.is_symlink() and path not in keep:
                path.unlink()
        if prune_dirs and here != root and not any(here.iterdir()):
            here.rmdir()


def _raw_files(real: Path, cfg: SourceConfig, *, configured: bool) -> dict[str, Path]:
    """The raw input files of a version folder the importer reads, by relative path.

    With *configured*, also the configured CSV files where both they and
    Parquet counterparts exist (R reads the CSV files).
    """
    wanted: dict[str, Path] = {}
    for tbl in cfg.tables.values():
        selected = raw_inputs(real, tbl, cfg)
        rels = list(selected[1]) if selected is not None else []
        if configured:
            rels += [f for f in tbl.files if (real / f).exists()]
        wanted.update({rel: real / rel for rel in rels})
    return wanted


def link_raw_files(test_data_dir: str | Path | None, source_name: str, dest_root: Path) -> Path:
    """Link a source's raw input files into a version folder below *dest_root*, marked ``raw``.

    Only the files the importer reads are linked, never imported Parquet files.
    An import into *dest_root* thus writes its own files and leaves the test data
    untouched. Stale links that point elsewhere are replaced.

    Returns:
        The version folder in *dest_root*.
    """
    assert test_data_dir is not None
    cfg = lane_src_cfg(test_data_dir, source_name)
    real = source_dir_in(test_data_dir, source_name).resolve()
    target = src_cfg_dir(cfg, dest_root)
    _sync_links(target, _raw_files(real, cfg, configured=False), prune_dirs=False)
    if not (target / ".pricu_source.json").exists():
        write_marker(target, new_marker(cfg, "raw"))
    return target


def r_data_root(test_data_dir: str | Path | None, source_name: str, cache_dir: Path) -> Path:
    """Return ``<cache>/r_src`` as the data root for the R scripts.

    Refresh the flat ``<cache>/r_src/<source>/`` layout ricu expects with links
    to the version folder's selected raw inputs and configured CSVs. Remove
    links in ``<cache>/r_import/<source>/`` that point elsewhere so R recreates
    them from this layout. The cache must be bound to these inputs (see
    :func:`tests.comparison.lane.bind_cache_inputs`).
    """
    from tests.comparison.lane import bind_cache_inputs
    from tests.comparison.lock_utils import file_lock

    assert test_data_dir is not None
    cfg = lane_src_cfg(test_data_dir, source_name)
    real = source_dir_in(test_data_dir, source_name).resolve()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    bind_cache_inputs(test_data_dir, source_name, cache)
    root = cache.resolve() / "r_src"
    bridge = root / source_name
    with file_lock(cache / ".locks" / f"r_src_{source_name}.lock"):
        _sync_links(bridge, _raw_files(real, cfg, configured=True), prune_dirs=True)
        imports = cache.resolve() / "r_import" / source_name
        if imports.is_dir():
            for path in imports.iterdir():
                own = bridge / path.name
                if path.is_symlink() and (
                    Path(os.readlink(path)) != own or not os.path.lexists(own)
                ):
                    path.unlink()
    return root


@dataclass(frozen=True)
class ImportFailed:
    """``import_src`` raised for a dataset that is present (exception type only)."""

    error_type: str

    def fail(self, source_name: str) -> NoReturn:
        """Fail the calling test. Exception text can quote data values, so it is not shown."""
        raise pytest.fail.Exception(
            f"Import of '{source_name}' raised {self.error_type} "
            "(message not shown: it can quote data values)",
            pytrace=False,
        )


ImportOutcomes = dict[str, Path | ImportFailed]
"""Per source: its data dir after a successful import, or the failure. Absent sources are not listed."""


def resolve_import(outcomes: Mapping[str, _T | ImportFailed], source_name: str) -> _T:
    """The imported result of *source_name*: skip if absent, fail if its import failed."""
    if source_name not in outcomes:
        pytest.skip(f"No raw files for source '{source_name}'")
    outcome = outcomes[source_name]
    if isinstance(outcome, ImportFailed):
        outcome.fail(source_name)
    return outcome
