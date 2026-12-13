"""The marker file of a source folder: its version, state and import record.

In ``<data_dir>/<name>/v<token>/``, ``.pricu_source.json`` records the dataset
and version, the folder state (``downloading``, ``raw``, ``importing``,
``complete``), and each imported table's expected, input and output row
counts and raw files. Writes are atomic, so a reader sees the old or the new
record, never a part of one.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import os
import socket
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pricu.config.loader import SourceVersionError
from pricu.config.models import SourceConfig, TableConfig

MARKER_FILE = ".pricu_source.json"
LOCK_FILE = ".pricu_import.lock"
SCHEMA = 1
STATES = ("downloading", "raw", "importing", "complete")

# Folder states besides the marker states.
ABSENT = "absent"  # no folder, or an empty one
UNMARKED = "unmarked"  # content, but no marker
BROKEN = "broken"  # a marker that cannot be read or belongs elsewhere

Marker = dict[str, Any]


def config_digest(cfg: SourceConfig) -> str:
    """SHA-256 of the resolved configuration, so a record names what it was made under."""
    text = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def table_digest(table_cfg: TableConfig) -> str:
    """SHA-256 of one table's configuration: an import record holds only while it is unchanged."""
    text = json.dumps(table_cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def file_inputs(src_dir: Path, rel_paths: list[str]) -> list[dict[str, Any]]:
    """Relative path, size and modification time of each raw file a table reads."""
    out = []
    for rel in rel_paths:
        st = (src_dir / rel).stat()
        out.append({"path": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    return out


def new_marker(cfg: SourceConfig, state: str) -> Marker:
    """A marker for *cfg* without any table record."""
    from pricu import __version__

    return {
        "schema": SCHEMA,
        "family": cfg.name,
        "version": cfg.version,
        "url": cfg.url,
        "state": state,
        "config_digest": config_digest(cfg),
        "tables": {},
        "checks": {},
        "pricu": __version__,
        "updated": None,
    }


def read_marker(src_dir: Path, cfg: SourceConfig | None = None) -> Marker | None:
    """The marker of a folder; ``None`` if it has none.

    Raises:
        SourceVersionError: If the marker cannot be read, or names another
            dataset or version than *cfg*.
    """
    path = src_dir / MARKER_FILE
    try:
        text = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SourceVersionError(f"Cannot read {path}: {exc}") from None
    try:
        marker = json.loads(text.decode())
    except ValueError:  # includes bytes that are not valid UTF-8
        marker = None
    if (
        not isinstance(marker, dict)
        or marker.get("schema") != SCHEMA
        or marker.get("state") not in STATES
        or not isinstance(marker.get("tables"), dict)
    ):
        raise SourceVersionError(f"{path} is not a readable pricu marker (schema {SCHEMA})")
    if cfg is not None and (marker.get("family"), marker.get("version")) != (cfg.name, cfg.version):
        raise SourceVersionError(
            f"{path} belongs to {marker.get('family')}@{marker.get('version')}, not {cfg.key}"
        )
    return marker


def folder_state(src_dir: Path, cfg: SourceConfig | None = None) -> str:
    """``absent``, ``unmarked``, ``broken`` or the marker's state."""
    try:
        marker = read_marker(src_dir, cfg)
    except SourceVersionError:
        return BROKEN
    if marker is not None:
        return str(marker["state"])
    if not src_dir.is_dir() or not any(p.name != LOCK_FILE for p in src_dir.iterdir()):
        return ABSENT
    return UNMARKED


def write_marker(src_dir: Path, marker: Marker) -> None:
    """Write the marker atomically: a temporary file in the folder, then a rename."""
    marker["updated"] = datetime.now(UTC).isoformat(timespec="seconds")
    src_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=MARKER_FILE + ".", suffix=".tmp", dir=src_dir)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(marker, fh, indent=1, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, src_dir / MARKER_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _holder(fd: int) -> str:
    """The holder info a lock file carries, as text for an error message."""
    try:
        info = json.loads(os.pread(fd, 4096, 0).decode())
        return f" (process {int(info['pid'])} on {info['host']})"
    except (OSError, ValueError, KeyError, TypeError):
        return ""


def _take_lock(path: Path) -> int:
    """Open and lock the file, then return its descriptor.

    Raises:
        SourceVersionError: If another process holds the lock.

    Verify that the descriptor still names the file at the lock path in case
    its holder removed it between opening and locking. Reject links so
    writing holder information affects only the lock file.
    """
    while True:
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SourceVersionError(
                    f"{path} is a link, not a lock file. Remove it if it is stale."
                ) from None
            raise
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                os.close(fd)
                raise
            holder = _holder(fd)
            os.close(fd)
            raise SourceVersionError(
                f"{path.parent} is being imported by another process{holder}. Wait for it "
                f"to finish. The lock ({path.name}) is released when that process ends."
            ) from None
        except BaseException:
            os.close(fd)
            raise
        try:
            same = os.path.samestat(os.fstat(fd), os.lstat(path))
        except FileNotFoundError:
            same = False
        if same:
            return fd
        os.close(fd)


@contextlib.contextmanager
def import_lock(src_dir: Path) -> Iterator[None]:
    """Hold a folder lock to serialize imports and marking.

    The operating system releases the lock when its holder exits. The file
    identifies the holder for error messages and is removed before unlocking.

    Raises:
        SourceVersionError: If another process holds the lock.
    """
    src_dir.mkdir(parents=True, exist_ok=True)
    path = src_dir / LOCK_FILE
    fd = _take_lock(path)
    try:
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps({"pid": os.getpid(), "host": socket.gethostname()}).encode(), 0)
        yield
    finally:
        # Remove the file before unlocking, so a waiter never locks a file nobody removes.
        # Close the descriptor even if removal fails.
        try:
            path.unlink(missing_ok=True)
        finally:
            os.close(fd)
