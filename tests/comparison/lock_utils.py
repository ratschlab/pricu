"""File-based locking for concurrent test cache access.

Prevents race conditions when pytest-xdist workers share the same
cache directory for R references and Python imports.
"""

from __future__ import annotations

import fcntl
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def file_lock(lock_path: Path) -> Generator[None, None, None]:
    """Cross-process file lock using fcntl (macOS/Linux).

    Acquires an exclusive lock on *lock_path*, creating parent
    directories and the lock file if needed.  The lock is released
    when the context manager exits.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
