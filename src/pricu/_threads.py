"""Thread settings: the Polars thread-pool cap and ``n_workers``."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Hashable

logger = logging.getLogger(__name__)

POLARS_THREAD_CAP = 8
"""Upper bound for the Polars thread pool that pricu sets by default."""

_POLARS_ENV = "POLARS_MAX_THREADS"


def available_cpus() -> int:
    """CPUs this process may run on (affinity / container aware where possible)."""
    if hasattr(os, "process_cpu_count"):  # Python >= 3.13
        n = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):  # Linux
        n = len(os.sched_getaffinity(0))
    else:
        n = os.cpu_count()
    return max(1, n or 1)


def default_polars_threads() -> int:
    """``min(POLARS_THREAD_CAP, available CPUs)``."""
    return min(POLARS_THREAD_CAP, available_cpus())


def configure_polars_threads() -> int | None:
    """Set ``POLARS_MAX_THREADS`` to :func:`default_polars_threads` if it is unset.

    Returns the value set, or ``None`` if the user had already set it (their
    value is left untouched). Has no effect on a Polars thread pool that was
    already created, i.e. once ``polars`` has been imported.
    """
    if os.environ.get(_POLARS_ENV, "").strip():
        return None
    n = default_polars_threads()
    os.environ[_POLARS_ENV] = str(n)
    return n


def resolve_n_workers(n_workers: int | None) -> int:
    """Validate a concept-level worker count (``None`` means 1, i.e. serial)."""
    if n_workers is None:
        return 1
    if isinstance(n_workers, bool) or not isinstance(n_workers, int) or n_workers < 1:
        raise ValueError(f"n_workers must be a positive integer, got {n_workers!r}")
    return n_workers


class KeyedLocks:
    """One lock per key, for filling a shared cache once ("single flight").

    Concurrent callers that miss the same cache key serialise on that key's
    lock, so the expensive value is computed once; different keys proceed in
    parallel. Locks are never removed (a cache has few keys).
    """

    __slots__ = ("_guard", "_locks")

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[Hashable, threading.Lock] = {}

    def __call__(self, key: Hashable) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = self._locks[key] = threading.Lock()
            return lock


# Applied when pricu is imported (``pricu/__init__`` imports this module first).
configure_polars_threads()
