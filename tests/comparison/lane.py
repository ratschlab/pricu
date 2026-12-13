"""Cache roots of comparison lanes: bound to their raw inputs, with private imports.

A lane is one test data root (``PRICU_TEST_DATA``) with one version folder per
dataset, and one cache root (``PRICU_TEST_CACHE``). Both sides import into the
cache: R into the flat ``r_import/<name>/`` ricu expects, pricu into
``py_import/<name>/v<token>/``. Their imports and references are only valid
for the raw files they were made from, so the cache root records them in
``_source_inputs.json`` and refuses other inputs. One session at a time holds
a cache root.

Plain module (no pytest imports), so scripts can use it too.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import IO, Any

from pricu.config.loader import SourceVersionError, is_version
from pricu.config.models import SourceConfig
from pricu.data.fingerprint import mark_src_dir
from pricu.data.marker import file_inputs, new_marker, write_marker
from pricu.data.paths import src_cfg_dir
from tests.comparison.lock_utils import file_lock
from tests.import_support import _raw_files, lane_src_cfg, link_raw_files, source_dir_in

logger = logging.getLogger(__name__)

BINDING_FILE = "_source_inputs.json"
ADOPT_ENV = "PRICU_ADOPT_CACHE"
HELD_ENV = "PRICU_CACHE_HELD"
"""Cache roots held by this process, inherited by the worker processes it starts."""

NOTES: list[str] = []
"""What the harness did to a cache in this process, for the session summary."""

_bound: set[tuple[str, str]] = set()
_held: dict[str, IO[str]] = {}

# Folders of a cache root that hold a source's imports and references.
_SOURCE_DIRS = ("r_references", "grid_references", "r_id_tables", "r_import")


class CacheInputsError(RuntimeError):
    """A cache root holds imports and references of other raw inputs."""


class CacheInUseError(RuntimeError):
    """Another session holds the cache root."""


def note(text: str) -> None:
    """Log *text* and keep it for the session summary."""
    NOTES.append(text)
    logger.warning(text)


def hold_cache(cache_dir: Path) -> None:
    """Hold a cache root for the rest of this process, or fail if another session holds it.

    Sessions sharing a cache would overwrite each other's probe output and
    bindings, so a second one stops at once instead of waiting. Processes the
    holder starts (parallel reference generation) belong to its session.

    Raises:
        CacheInUseError: If another process holds the cache root.
    """
    cache = Path(cache_dir)
    lock = cache / ".locks" / "session.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    key = str(cache.resolve())
    if key in _held or key in os.environ.get(HELD_ENV, "").split(os.pathsep):
        return
    fh = open(lock, "a")  # noqa: SIM115 - held until the process exits
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise CacheInUseError(
            f"Another session uses the cache {cache} ({lock} is locked). Concurrent "
            "sessions on one cache root are not supported: wait for it to end or use "
            "another cache root (PRICU_TEST_CACHE)."
        ) from None
    _held[key] = fh
    os.environ[HELD_ENV] = os.pathsep.join(filter(None, [os.environ.get(HELD_ENV), key]))


def adopt_requested() -> bool:
    """Parse ``PRICU_ADOPT_CACHE``: unset, empty or ``0`` -> False, ``1`` -> True."""
    raw = (os.environ.get(ADOPT_ENV) or "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"{ADOPT_ENV} must be 0 or 1, got {raw!r}")


def input_identity(test_data_dir: str | Path, source_name: str) -> dict[str, Any]:
    """Key and raw inputs (relative path, size, modification time) of a source in a lane root.

    The inputs are the files both sides read. File contents are not read.
    """
    cfg = lane_src_cfg(test_data_dir, source_name)
    real = source_dir_in(test_data_dir, source_name)
    rels = sorted(_raw_files(real.resolve(), cfg, configured=True))
    return {"key": cfg.key, "inputs": file_inputs(real, rels)}


def inputs_digest(identity: dict[str, Any]) -> str:
    """SHA-256 of an input identity, to name it in the comparison record."""
    text = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Write sorted JSON through a temporary file, replacing *path* (a link at *path* too)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _source_artifacts(cache: Path, source_name: str, family: str) -> list[str]:
    """Folders of the cache root that hold imports or references of a source."""
    dirs = [Path(d) / source_name for d in _SOURCE_DIRS] + [Path("py_import") / family]
    found = []
    for rel in dirs:
        path = cache / rel
        if os.path.lexists(path) and (not path.is_dir() or any(path.iterdir())):
            found.append(rel.as_posix())
    return found


def _identity(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: entry.get(k) for k in ("key", "inputs")}


def _differences(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    if old.get("key") != new.get("key"):
        return [f"key {old.get('key')} -> {new.get('key')}"]
    before = {f["path"]: f for f in old.get("inputs", [])}
    after = {f["path"]: f for f in new.get("inputs", [])}
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


def bind_cache_inputs(test_data_dir: str | Path, source_name: str, cache_dir: Path) -> None:
    """Bind a cache root to the raw inputs of a source, or check that it is bound to them.

    The first run records the source's key and raw inputs. A later run with
    another key or other inputs fails, because the cached imports and
    references would not match its data. A cache root that already holds
    imports or references of the source but no binding is bound only with
    ``PRICU_ADOPT_CACHE=1``: nothing records what they were made from, so the
    operator vouches for them. The binding then notes that it was adopted.

    Raises:
        CacheInputsError: If the cache root is bound to other inputs, or holds
            unbound imports or references and adoption was not requested.
        CacheInUseError: If another session holds the cache root.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    hold_cache(cache)
    if (str(cache.resolve()), source_name) in _bound:
        return
    current = input_identity(test_data_dir, source_name)
    path = cache / BINDING_FILE
    with file_lock(cache / ".locks" / "source_inputs.lock"):
        bound = json.loads(path.read_text()) if path.exists() else {}
        recorded = bound.get(source_name)
        if recorded is None:
            family = lane_src_cfg(test_data_dir, source_name).name
            found = _source_artifacts(cache, source_name, family)
            if found and not adopt_requested():
                raise CacheInputsError(
                    f"The cache {cache} holds imports or references of '{source_name}' "
                    f"({', '.join(found)}) but no record of the raw inputs they were made "
                    f"from. Use a fresh cache root (PRICU_TEST_CACHE), or set {ADOPT_ENV}=1 "
                    f"to bind it to the inputs in {source_dir_in(test_data_dir, source_name)} "
                    "if you know they were made from them."
                )
            bound[source_name] = {**current, "adopted": True} if found else current
            write_json(path, bound)
            if found:
                note(
                    f"{current['key']}: adopted the cache {cache} with {ADOPT_ENV}=1; its "
                    f"imports and references ({', '.join(found)}) are taken to fit the inputs"
                )
        elif _identity(recorded) != current:
            changed = _differences(recorded, current)
            listed = ", ".join(changed[:5]) + (", ..." if len(changed) > 5 else "")
            raise CacheInputsError(
                f"The cache {cache} holds imports and references of other inputs of "
                f"'{source_name}' than {source_dir_in(test_data_dir, source_name)} "
                f"(bound to {recorded.get('key')}, now {current['key']}; changed: {listed}). "
                f"Use a fresh cache root (PRICU_TEST_CACHE). If the cached imports and "
                f"references still fit the data, delete {path} to bind the cache to the "
                "current inputs."
            )
    _bound.add((str(cache.resolve()), source_name))


def adopted(cache_dir: Path) -> dict[str, bool]:
    """Per source, whether its binding in the cache root was adopted."""
    path = Path(cache_dir) / BINDING_FILE
    bound = json.loads(path.read_text()) if path.is_file() else {}
    return {name: bool(entry.get("adopted")) for name, entry in bound.items()}


def _is_version_folder(path: Path) -> bool:
    return (
        path.is_dir() and path.name.startswith("v") and is_version(path.name[1:].replace("_", "."))
    )


def _pending(family: Path, target: Path) -> Path:
    """Flag of a moved import whose checks have not run yet."""
    return family / f".unchecked_{target.name}"


def migrate_flat_import(cfg: SourceConfig, py_import_dir: Path) -> bool:
    """Move a flat ``py_import/<name>/`` from before version folders into ``v<token>/``.

    Entries are renamed, so links move as links and nothing is written
    through them. The move goes through a hidden staging folder and ends
    with one rename, so an interrupted move resumes on the next call. A flag
    beside the version folder stays until the moved import has been checked.

    Returns:
        Whether a flat import was moved.

    Raises:
        CacheInputsError: If the staging folder is a link.
    """
    if cfg.version is None:
        return False
    family = Path(py_import_dir) / cfg.name
    target = src_cfg_dir(cfg, py_import_dir)
    staging = family / f".migrating_{target.name}"
    if not family.is_dir() or os.path.lexists(target):
        return False
    for path in (staging, _pending(family, target)):
        if path.is_symlink():
            raise CacheInputsError(f"{path} is a link. Remove it and run again.")
    flat = [p for p in family.iterdir() if not p.name.startswith(".") and not _is_version_folder(p)]
    if not flat and not staging.is_dir():
        return False
    _pending(family, target).touch()
    staging.mkdir(exist_ok=True)
    for path in flat:
        os.rename(path, staging / path.name)
    os.rename(staging, target)
    return True


def prepare_py_import(test_data_dir: str | Path, source_name: str, py_import_dir: Path) -> Path:
    """Make ``py_import/<name>/v<token>/`` ready for the import of a lane's version.

    A flat import from before version folders is moved into the version
    folder once. It is kept only if it passes pricu's structure and count
    checks against the configuration (``pricu mark``). Otherwise its tables
    are imported again. A run stopped before the checks ran runs them next
    time. Raw inputs are linked from the lane root.

    Raises:
        CacheInputsError: If the cache holds another version of the source.
    """
    cfg = lane_src_cfg(test_data_dir, source_name)
    family = Path(py_import_dir) / cfg.name
    target = src_cfg_dir(cfg, py_import_dir)
    if family.is_dir():
        others = sorted(
            p.name for p in family.iterdir() if _is_version_folder(p) and p.name != target.name
        )
        if others:
            raise CacheInputsError(
                f"{family} holds the version folders {', '.join(others)} besides "
                f"{target.name}. A cache root serves one version per dataset: use a fresh "
                "cache root (PRICU_TEST_CACHE) for this lane."
            )
    migrate_flat_import(cfg, py_import_dir)
    link_raw_files(test_data_dir, source_name, py_import_dir)
    pending = _pending(family, target)
    if pending.is_file():
        try:
            mark_src_dir(cfg, py_import_dir)
            note(f"{cfg.key}: moved the flat pricu import into {target} and reused it")
        except (SourceVersionError, OSError) as exc:
            write_marker(target, new_marker(cfg, "raw"))
            note(
                f"{cfg.key}: moved the flat pricu import into {target}. It failed the checks "
                f"({type(exc).__name__}), so its tables are imported again"
            )
        pending.unlink()
    return target
