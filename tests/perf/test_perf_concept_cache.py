"""Benchmark + correctness for the per-call sub-concept memo (markers: ``perf``).

Recurrent concepts share sub-concepts (e.g. ``sep3`` loads ``sofa`` and its
six components; ``sofa``/``qsofa``/``sep3`` all touch ``gcs``), so a
``load_concepts([...])`` call recomputes them many times without memoization.
``load_concepts(..., cache=True)`` (the default) dedupes them within one call.

These tests:

* assert ``cache=True`` and ``cache=False`` produce **byte-identical** output
  (the memo must never change values), and
* check that the memo makes recurrent loads faster (a coarse regression check;
  the exact speedup depends on the data).

Needs demo data via ``PRICU_TEST_DATA``; skipped otherwise. Run explicitly::

    PRICU_TEST_DATA=/path/to/pricu_data pytest tests/perf -m perf -p no:xdist --no-cov
"""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest

from pricu.config.loader import list_available_sources
from pricu.core.tables import TsTable
from pricu.data.concepts import load_concepts
from pricu.data.env import SourceEnv, attach_src
from pricu.data.importer import import_src

pytestmark = pytest.mark.perf

_TEST_DATA_DIR = os.environ.get("PRICU_TEST_DATA")
_SRC = "mimic_demo"
H = timedelta(hours=1)

# Recurrent concepts that share many sub-concepts.
RECURRENT_SET = ["sofa", "qsofa", "sirs", "sep3"]


def _demo_available() -> bool:
    if not _TEST_DATA_DIR:
        return False
    return _SRC in list_available_sources() and (Path(_TEST_DATA_DIR) / _SRC).is_dir()


@pytest.fixture(scope="module")
def demo_env(tmp_path_factory: pytest.TempPathFactory) -> SourceEnv:
    if not _demo_available():
        pytest.skip("PRICU_TEST_DATA with mimic_demo not available")
    assert _TEST_DATA_DIR is not None
    tmp = tmp_path_factory.mktemp("cache_bench")
    real = Path(_TEST_DATA_DIR).resolve() / _SRC
    target = tmp / _SRC
    target.mkdir(parents=True, exist_ok=True)
    for item in real.iterdir():
        (target / item.name).symlink_to(item)
    try:
        import_src(_SRC, data_dir=tmp, verbose=False)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"Could not import {_SRC}: {exc}", stacklevel=1)
        pytest.skip(f"Could not import {_SRC}")
    return attach_src(_SRC, data_dir=tmp)


def _best_time(fn: Callable[[], object], reps: int = 2) -> tuple[float, object]:
    best = float("inf")
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def test_cache_output_identical(demo_env: SourceEnv) -> None:
    """cache=True must produce byte-identical output to cache=False."""
    on = load_concepts(RECURRENT_SET, demo_env, interval=H, cache=True)
    off = load_concepts(RECURRENT_SET, demo_env, interval=H, cache=False)

    assert isinstance(on, TsTable) and isinstance(off, TsTable)
    assert on.df.columns == off.df.columns
    cols = off.df.columns
    assert on.df.select(cols).sort(cols).equals(off.df.select(cols).sort(cols))


def test_cache_speedup(demo_env: SourceEnv) -> None:
    """The memo must speed up recurrent loads, not merely avoid slowing them.

    The 1.25x gate is deliberately loose so timing noise on a busy CI machine
    does not cause failures, yet it still catches a memo that silently stops
    hitting (e.g. a key mismatch that turns every hit into a miss).
    """
    # Warm the parquet cache so neither path pays first-touch IO.
    load_concepts(["hr"], demo_env, interval=H)

    t_off, _ = _best_time(lambda: load_concepts(RECURRENT_SET, demo_env, interval=H, cache=False))
    t_on, _ = _best_time(lambda: load_concepts(RECURRENT_SET, demo_env, interval=H, cache=True))

    assert t_on * 1.25 <= t_off, (
        f"cache failed to accelerate recurrent loads: on={t_on:.3f}s "
        f"off={t_off:.3f}s (ratio={t_off / t_on:.2f}x, expected >= 1.25x)"
    )


def test_cache_actually_hits(demo_env: SourceEnv) -> None:
    """The memo's hit counter must rise when sub-concepts are shared.

    Independent of timing: even if a CI machine hides the speedup, the cache
    must report cache hits for the SOFA family (sep3 reuses sofa and its six
    components). If hits==0 with cache=True, the memo is broken regardless
    of timing.
    """
    from pricu.data.concepts import _ConceptMemo  # noqa: PLC0415

    memo = _ConceptMemo()
    # Drive the cache manually via the internal loader (the public one takes
    # no memo) so we can inspect counters.
    from pricu.data.concepts import _load_concept  # noqa: PLC0415

    for name in RECURRENT_SET:
        _load_concept(name, demo_env, interval=H, _memo=memo)
    assert memo.hits > 0, (
        f"cache had {memo.misses} misses but 0 hits — recurrent sub-concepts are not being memoized"
    )
