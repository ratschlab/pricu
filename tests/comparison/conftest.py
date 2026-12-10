"""Fixtures for R vs Python comparison tests.

Provides:
- R environment detection and reference data generation via Rscript subprocess
- Python source import (reuses symlink pattern from test_integration.py)
- Session-scoped caching of R reference output
- GitHub Actions job summary via ``pytest_terminal_summary`` hook
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import pytest

from pricu._threads import resolve_n_workers
from pricu.config.loader import list_available_sources
from pricu.data.importer import import_src
from tests.comparison.compare_utils import GRID_AGREEMENT, PATH_DUP_GROUPED, PATH_DUP_POSITIONAL
from tests.comparison.proc_utils import run_process_tree
from tests.comparison.r_commands import override_hash, rscript_command
from tests.import_support import ImportFailed, has_raw_files

if TYPE_CHECKING:
    from collections.abc import Callable

    from .compare_utils import ComparisonResult

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CORE_CONCEPTS = [
    "hr",
    "temp",
    "glu",
    "resp",
    "sbp",
    "map",
    "lact",
    "po2",
    "crea",
    "bili",
    "age",
    "plt",
    "wbc",
    "spo2",
]
"""Key concepts for baseline comparison across all sources."""

TEST_INTERVALS = [timedelta(hours=1), timedelta(minutes=15)]
"""Intervals to test."""

_RICU_ENV_NAME = os.environ.get("PRICU_RICU_ENV", "pricu-cran063")
"""Conda environment name for R ricu + arrow.

The comparison runs against **CRAN ricu 0.6.3** (conda env ``pricu-cran063`` by default).
Override with ``PRICU_RICU_ENV`` to compare against a different ricu build.
"""

_TEST_DATA_DIR = os.environ.get("PRICU_TEST_DATA")
_R_BATCH_SIZE = int(os.environ.get("PRICU_R_BATCH_SIZE", "10"))

_N_WORKERS_ENV = "PRICU_N_WORKERS"
"""Concept-level threads for every pricu load in the comparison tests (default 1).

In-process alternative to ``pytest -n`` (refused for data tests, see
``tests/conftest.py``): ``n_workers > 1`` loads sub-concepts / independent
concepts concurrently. Results are identical; peak memory grows. Polars' own
pool stays capped by ``POLARS_MAX_THREADS``."""


def parse_n_workers(raw: str | None) -> int:
    """Parse a ``PRICU_N_WORKERS`` value: unset/blank -> 1, else an integer >= 1."""
    if raw is None or not raw.strip():
        return 1
    text = raw.strip()
    if not re.fullmatch(r"[0-9]+", text) or int(text) < 1:
        raise ValueError(f"{_N_WORKERS_ENV} must be an integer >= 1, got {raw!r}")
    n: int = resolve_n_workers(int(text))
    return n


@functools.cache
def comparison_n_workers() -> int:
    """``n_workers`` passed to every pricu load in the comparison tests (parsed once)."""
    return parse_n_workers(os.environ.get(_N_WORKERS_ENV))


def parallelism_label() -> str:
    """Effective parallelism for the summary headers (no data values)."""
    return (
        f"parallelism: n_workers={comparison_n_workers()}, polars_threads={pl.thread_pool_size()}"
    )


_comparison_ran: dict[str, bool] = {"any": False}
"""Set once a ``comparison``-marked test starts (gates the provenance line)."""


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("comparison") is not None:
        _comparison_ran["any"] = True


def _print_parallelism_line(terminalreporter: object) -> None:
    """One provenance line when ``comparison``-marked tests ran (no data values)."""
    if _comparison_ran["any"]:
        write = getattr(terminalreporter, "write_line", print)
        write(f"R vs Python comparison {parallelism_label()}")


def pytest_configure(config: pytest.Config) -> None:  # noqa: ARG001
    """Reject a bad ``PRICU_N_WORKERS`` before any test runs."""
    try:
        comparison_n_workers()
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from None


# Sources whose one-time CSV->FST import takes far longer than the default
# timeout. HiRID's observations table is very large: R reads and stages the
# CSVs in parallel, then consolidates and writes the combined table on a single
# thread. The timeout is generous so that a busy host does not cut it short.
_R_TIMEOUT_OVERRIDES = {"hirid": 5400}

# Persistent cache directory for imports and R references.
# Avoids re-importing data on every test run. Delete to force reimport.
_TEST_CACHE_DIR = Path(
    os.environ.get(
        "PRICU_TEST_CACHE",
        str(Path(__file__).parents[2] / "dev" / "test_cache"),
    )
)

# R script locations (relative to this file)
_SCRIPTS_DIR = Path(__file__).parent / "r_scripts"
_GENERATE_SCRIPT = _SCRIPTS_DIR / "generate_reference.R"
_GENERATE_ID_TABLES_SCRIPT = _SCRIPTS_DIR / "generate_id_tables.R"


# JSON layouts the concept dictionary is written in: trunk keeps key order
# (indent 4, UTF-8); the release build writes CRAN's dictionary sorted (indent 4,
# ASCII escapes). Used to re-serialize a file without its ``omop`` metadata.
# Each layout is ``(ensure_ascii, sort_keys)``.
_CONCEPT_DICT_LAYOUTS: tuple[tuple[bool, bool], ...] = (
    (False, False),
    (True, False),
    (False, True),
    (True, True),
)


def _concept_dict_hash_bytes(raw: bytes) -> bytes:
    """Bytes of one concept-dictionary file as they enter the cache hash.

    The per-concept ``omop`` objects (OMOP vocabulary links, read only by the
    MEDS export) never reach R, so they must not invalidate R references: they
    are dropped and the file is re-serialized in its own layout, which gives
    the same bytes as the file written without ``omop``. Files without
    ``omop`` are hashed as they are. A file whose layout is not recognized is
    also hashed as it is (its references are then regenerated: safe default).
    """
    if b'"omop"' not in raw:
        return raw
    data = json.loads(raw)
    if not isinstance(data, dict):
        return raw
    stripped = {
        name: {k: v for k, v in spec.items() if k != "omop"} if isinstance(spec, dict) else spec
        for name, spec in data.items()
    }
    for ascii_, sort in _CONCEPT_DICT_LAYOUTS:
        if (json.dumps(data, indent=4, ensure_ascii=ascii_, sort_keys=sort) + "\n").encode() == raw:
            return (
                json.dumps(stripped, indent=4, ensure_ascii=ascii_, sort_keys=sort) + "\n"
            ).encode()
    return raw


def _compute_cache_hash(source_name: str | None = None) -> str:
    """Compute a hash of inputs that affect R reference output.

    When this hash changes, cached R references are stale and should
    be regenerated.  Inputs: concept dictionary JSONs (without the ``omop``
    metadata, see ``_concept_dict_hash_bytes``) + R generation script,
    plus the source's R override files if it has any (see ``r_commands``), so
    an override only invalidates its own source. Sources without an override
    get the plain hash, with no override suffix.
    """
    h = hashlib.sha256()
    # Concept dictionary files
    import importlib.resources

    cfg_pkg = importlib.resources.files("pricu.config") / "concept_dict"
    for f in sorted(cfg_pkg.iterdir(), key=lambda x: x.name):
        if f.name.endswith(".json"):
            h.update(_concept_dict_hash_bytes(f.read_bytes()))
    # R generation script
    h.update(_GENERATE_SCRIPT.read_bytes())
    base = h.hexdigest()[:16]
    extra = override_hash(source_name) if source_name else ""
    return f"{base}-{extra}" if extra else base


# ---------------------------------------------------------------------------
# Source discovery (mirrors test_integration.py)
# ---------------------------------------------------------------------------


def _discover_available_sources() -> list[str]:
    """Find which source configs have matching data directories."""
    if not _TEST_DATA_DIR:
        return []
    data_path = Path(_TEST_DATA_DIR)
    if not data_path.exists():
        return []
    available_configs = list_available_sources()
    return [name for name in available_configs if (data_path / name).is_dir()]


_AVAILABLE = _discover_available_sources()

# Shared storage for extensive comparison per-concept results.
# Populated by test_extensive_comparison, consumed by pytest_terminal_summary.
_extensive_results: dict[str, list[ComparisonResult]] = {}
_extensive_skipped: dict[str, list[tuple[str, str]]] = {}
_extensive_nodata: dict[str, list[str]] = {}


def _setup_source_symlinks(tmp_dir: Path, source_name: str) -> None:
    """Symlink the source's data directory contents into tmp_dir/{source_name}/."""
    assert _TEST_DATA_DIR is not None
    real = Path(_TEST_DATA_DIR).resolve() / source_name
    target = tmp_dir / source_name
    target.mkdir(parents=True, exist_ok=True)

    for item in real.iterdir():
        link = target / item.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(item)


# ---------------------------------------------------------------------------
# R environment detection
# ---------------------------------------------------------------------------


def _find_conda() -> str | None:
    """Locate mamba or conda binary."""
    for candidate in ["mamba", os.path.expanduser("~/miniconda3/bin/mamba"), "conda"]:
        try:
            subprocess.run(
                [candidate, "--version"],
                capture_output=True,
                check=True,
                timeout=10,
            )
            return candidate
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
    return None


def _check_r_env(conda_bin: str) -> bool:
    """Check if the R conda environment is usable."""
    try:
        result = run_process_tree(
            [
                conda_bin,
                "run",
                "-n",
                _RICU_ENV_NAME,
                "Rscript",
                "-e",
                "library(ricu); library(arrow); cat('OK\\n')",
            ],
            timeout=60,
        )
        return result.returncode == 0 and "OK" in result.stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Module-level markers: skip everything if no test data
pytestmark = [
    pytest.mark.comparison,
    pytest.mark.skipif(
        _TEST_DATA_DIR is None,
        reason="PRICU_TEST_DATA environment variable not set",
    ),
    pytest.mark.skipif(
        len(_AVAILABLE) == 0,
        reason="No matching datasets found in PRICU_TEST_DATA",
    ),
]


@pytest.fixture(scope="session")
def conda_bin() -> str:
    """Locate conda/mamba binary. Skip if not found."""
    found = _find_conda()
    if found is None:
        pytest.skip("No conda/mamba binary found")
    assert found is not None  # narrow type for mypy
    return found


@pytest.fixture(scope="session")
def r_available(conda_bin: str) -> bool:
    """Check whether the R reference environment is available. Skip if not."""
    if not _check_r_env(conda_bin):
        pytest.skip(
            f"R environment '{_RICU_ENV_NAME}' not available. "
            f"Run: bash tests/comparison/r_scripts/setup_ricu_env.sh"
        )
    return True


@pytest.fixture(scope="session")
def r_reference_cache_dir() -> Path:
    """Persistent cache directory for R reference Parquet files."""
    cache = _TEST_CACHE_DIR / "r_references"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


@pytest.fixture(scope="session")
def generate_r_reference(
    conda_bin: str,
    r_available: bool,  # noqa: ARG001 — ensures R env is checked first
    r_reference_cache_dir: Path,
) -> Callable[[str, list[str], float], Path | None]:
    """Factory fixture: generate R reference data for a source + concepts.

    Returns a callable ``(source_name, concepts, interval_hours) -> Path | None``.
    The returned Path is the source subdirectory within the cache.
    Returns None if generation fails.

    Results are cached across test runs in the ``r_references/`` cache directory.
    """

    def _generate(source_name: str, concepts: list[str], interval_hours: float) -> Path | None:
        from tests.comparison.lock_utils import file_lock

        assert _TEST_DATA_DIR is not None

        out_dir = r_reference_cache_dir
        src_dir = out_dir / source_name / f"{interval_hours:g}h"
        meta_path = src_dir / "_metadata.json"

        # File lock for xdist safety — prevents concurrent R generation
        lock_path = _TEST_CACHE_DIR / ".locks" / f"r_ref_{source_name}_{interval_hours:g}h.lock"
        with file_lock(lock_path):
            # Cache invalidation: if concept definitions or R script changed,
            # discard stale references and regenerate.
            cache_hash = _compute_cache_hash(source_name)
            hash_path = src_dir / "_cache_hash"
            if hash_path.exists() and hash_path.read_text().strip() != cache_hash:
                # Stale cache — remove metadata to force full regeneration
                if meta_path.exists():
                    meta_path.unlink()

            # Check cache: if metadata exists and has all requested concepts, skip
            if meta_path.exists():
                with open(meta_path) as f:
                    existing = json.load(f)
                # R's jsonlite writes empty named lists as [] — treat as empty dict
                if isinstance(existing, list):
                    existing = {}
                missing = [c for c in concepts if c not in existing]
                if not missing:
                    return src_dir
            else:
                missing = list(concepts)

            # Persistent R import directory — avoids reimporting CSV→FST each batch
            r_import_dir = _TEST_CACHE_DIR / "r_import"
            r_import_dir.mkdir(parents=True, exist_ok=True)

            # Process missing concepts in batches to limit R memory usage
            r_timeout = int(
                os.environ.get("PRICU_R_TIMEOUT", _R_TIMEOUT_OVERRIDES.get(source_name, 300))
            )
            for i in range(0, len(missing), _R_BATCH_SIZE):
                batch = missing[i : i + _R_BATCH_SIZE]
                batch_num = i // _R_BATCH_SIZE + 1
                n_batches = (len(missing) + _R_BATCH_SIZE - 1) // _R_BATCH_SIZE

                print(
                    f"R reference batch {batch_num}/{n_batches} for {source_name} "
                    f"({len(batch)} concepts)"
                )

                cmd = rscript_command(
                    conda_bin,
                    _RICU_ENV_NAME,
                    _GENERATE_SCRIPT,
                    source_name,
                    [
                        str(Path(_TEST_DATA_DIR).resolve()),
                        source_name,
                        str(out_dir.resolve()),
                        str(interval_hours),
                        str(r_import_dir.resolve()),
                        *batch,
                    ],
                )

                try:
                    result = run_process_tree(cmd, timeout=r_timeout)
                    if result.returncode != 0:
                        print(f"R batch {batch_num}/{n_batches} failed for {source_name}:")
                        print(result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)
                        continue
                except subprocess.TimeoutExpired:
                    print(f"R batch {batch_num}/{n_batches} timed out for {source_name}")
                    continue

            # Write cache hash so future runs can detect staleness
            hash_path.parent.mkdir(parents=True, exist_ok=True)
            hash_path.write_text(cache_hash)

            return src_dir if meta_path.exists() else None

    return _generate


def _compute_id_tables_cache_hash(source_name: str) -> str:
    """Hash inputs that affect R id_windows/id_origin output for *source_name*.

    Inputs: the source's data-sources JSON (R-side and Python-side, which
    should be identical), the id-tables generation script and the source's R
    override files (see ``r_commands``).  Changes to any of these invalidate
    the cached parquet files.
    """
    h = hashlib.sha256()
    import importlib.resources

    cfg_files = [
        importlib.resources.files("pricu.config") / "data_sources" / f"{source_name}.json",
    ]
    for f in cfg_files:
        try:
            data = f.read_bytes()
        except (FileNotFoundError, AttributeError, OSError):
            continue
        h.update(data)
    if _GENERATE_ID_TABLES_SCRIPT.exists():
        h.update(_GENERATE_ID_TABLES_SCRIPT.read_bytes())
    h.update(override_hash(source_name).encode())
    return h.hexdigest()[:16]


@pytest.fixture(scope="session")
def r_id_tables_cache_dir(r_reference_cache_dir: Path) -> Path:
    """Persistent cache directory for R id_windows / id_origin parquet files.

    Lives as a sibling tree to the concept references so it can evolve
    independently (different metadata schema, no per-interval subdir).
    """
    cache = r_reference_cache_dir.parent / "r_id_tables"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


@pytest.fixture(scope="session")
def ensure_id_tables_r_references_for_source(
    conda_bin: str,
    r_available: bool,  # noqa: ARG001 — ensures R env check runs first
    r_id_tables_cache_dir: Path,
) -> Callable[[str], Path | None]:
    """Lazy factory: generate id_windows / id_origin R references for one source.

    Returns a callable ``source_name -> Path | None`` where the Path is the
    per-source subdirectory containing ``id_windows.parquet`` and
    ``id_origin_<id_var>.parquet`` plus a ``_metadata.json`` describing them.

    Caches per source: invocations for an already-processed source return
    the cached path immediately.  The R-side generator itself short-circuits
    when the on-disk content hash matches the supplied hash, so even fresh
    fixture lookups are cheap when the cache is warm.
    """
    _done: dict[str, Path | None] = {}

    def _ensure(source_name: str) -> Path | None:
        from tests.comparison.lock_utils import file_lock

        if source_name in _done:
            return _done[source_name]

        assert _TEST_DATA_DIR is not None
        src_out_dir = r_id_tables_cache_dir / source_name
        meta_path = src_out_dir / "_metadata.json"

        lock_path = _TEST_CACHE_DIR / ".locks" / f"r_id_tables_{source_name}.lock"
        with file_lock(lock_path):
            if source_name in _done:
                return _done[source_name]

            r_import_dir = _TEST_CACHE_DIR / "r_import"
            r_import_dir.mkdir(parents=True, exist_ok=True)

            cache_hash = _compute_id_tables_cache_hash(source_name)
            r_timeout = int(
                os.environ.get("PRICU_R_TIMEOUT", _R_TIMEOUT_OVERRIDES.get(source_name, 300))
            )

            # Through the source's override wrapper, if any, like the concept
            # references: its patches can change the windows and origins.
            cmd = rscript_command(
                conda_bin,
                _RICU_ENV_NAME,
                _GENERATE_ID_TABLES_SCRIPT,
                source_name,
                [
                    str(Path(_TEST_DATA_DIR).resolve()),
                    source_name,
                    str(r_id_tables_cache_dir.resolve()),
                    str(r_import_dir.resolve()),
                    cache_hash,
                ],
            )

            try:
                result = run_process_tree(cmd, timeout=r_timeout)
                if result.returncode != 0:
                    print(f"R id_tables generation failed for {source_name}:")
                    tail = result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr
                    print(tail)
                    _done[source_name] = None
                    return None
            except subprocess.TimeoutExpired:
                print(f"R id_tables generation timed out for {source_name}")
                _done[source_name] = None
                return None

            _done[source_name] = src_out_dir if meta_path.exists() else None
            return _done[source_name]

    return _ensure


@pytest.fixture(scope="session")
def ensure_core_r_references_for_source(
    generate_r_reference: Callable[[str, list[str], float], Path | None],
) -> Callable[[str], None]:
    """Lazy factory: generate core R references for a specific source only when needed."""
    _done: set[str] = set()

    def _ensure(source_name: str) -> None:
        if source_name in _done:
            return
        for interval in TEST_INTERVALS:
            generate_r_reference(source_name, CORE_CONCEPTS, interval.total_seconds() / 3600)
        _done.add(source_name)

    return _ensure


@pytest.fixture(scope="session")
def ensure_r_references_for_source(
    generate_r_reference: Callable[[str, list[str], float], Path | None],
) -> Callable[[str], None]:
    """Lazy factory: generate R references for a specific source only when needed.

    Unlike the eager ``ensure_r_references``, this only processes the
    requested source, so a single-source run does not pay the (long) R
    setup for every other source.
    """
    from tests.comparison.test_extensive_comparison import (
        _SKIP_SOURCES,
        _concepts_for_source,
    )

    _done: set[str] = set()

    def _ensure(source_name: str) -> None:
        if source_name in _done or source_name in _SKIP_SOURCES:
            return
        concepts = _concepts_for_source(source_name)
        if concepts:
            generate_r_reference(source_name, concepts, 1.0)
        _done.add(source_name)

    return _ensure


@pytest.fixture(scope="session")
def import_source_for_comparison() -> Callable[[str], Path | None]:
    """Lazy factory: import a specific source for Python comparison only when needed.

    Uses the persistent cache directory so imports are reused across test
    runs. Import correctness is validated separately by integration tests.

    Returns ``None`` only when the source has no raw files (absent dataset: the
    caller skips). An import error of a present dataset fails the test.
    """
    py_import_dir = _TEST_CACHE_DIR / "py_import"
    py_import_dir.mkdir(parents=True, exist_ok=True)
    _cache: dict[str, Path | ImportFailed] = {}

    def _imported(source_name: str) -> Path | ImportFailed | None:
        from tests.comparison.lock_utils import file_lock

        if source_name in _cache:
            return _cache[source_name]
        if not has_raw_files(_TEST_DATA_DIR, source_name):
            return None

        # File lock for xdist safety — prevents concurrent Python imports
        lock_path = _TEST_CACHE_DIR / ".locks" / f"py_import_{source_name}.lock"
        with file_lock(lock_path):
            # Re-check after acquiring lock (another worker may have imported)
            if source_name in _cache:
                return _cache[source_name]
            _setup_source_symlinks(py_import_dir, source_name)
            try:
                import_src(source_name, data_dir=py_import_dir, verbose=False)
                _cache[source_name] = py_import_dir
            except Exception as exc:  # noqa: BLE001
                # Cached so each later test of the source fails without re-importing.
                _cache[source_name] = ImportFailed(type(exc).__name__)
        return _cache[source_name]

    def _import(source_name: str) -> Path | None:
        outcome = _imported(source_name)
        if isinstance(outcome, ImportFailed):
            outcome.fail(source_name)
        return outcome

    return _import


# Eager fixtures for CI / full test runs


@pytest.fixture(scope="session")
def ensure_core_r_references(
    ensure_core_r_references_for_source: Callable[[str], None],
) -> None:
    """Eager: generate core R references for ALL sources."""
    for source_name in _AVAILABLE:
        ensure_core_r_references_for_source(source_name)


@pytest.fixture(scope="session")
def ensure_r_references(
    ensure_r_references_for_source: Callable[[str], None],
) -> None:
    """Eager: generate R references for ALL sources."""
    for source_name in _AVAILABLE:
        ensure_r_references_for_source(source_name)


@pytest.fixture(scope="session")
def imported_sources_for_comparison(
    import_source_for_comparison: Callable[[str], Path | None],
) -> dict[str, Path]:
    """Eager: import ALL sources. Returns dict mapping source_name → data_dir."""
    result = {}
    for source_name in _AVAILABLE:
        data_dir = import_source_for_comparison(source_name)
        if data_dir is not None:
            result[source_name] = data_dir
    return result


# ---------------------------------------------------------------------------
# GitHub Actions job summary
# ---------------------------------------------------------------------------

_NODE_RE = re.compile(
    r"test_concept_matches_r\[(?P<source>[^-]+)-(?P<concept>[^-]+)-(?P<interval>[^\]]+)\]"
    r"|test_concept_comparison\[(?P<ext_source>[^-]+)-(?P<ext_concept>[^\]]+)\]"
    r"|test_id_(?:windows|origin)_matches_r\[(?P<idt_source>[^-\]]+)"
    r"(?:-(?P<idt_id>[^\]]+))?\]"
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Assign xdist_group markers so all concepts for a source run on one worker.

    With ``--dist=loadgroup``, this ensures each worker loads only one dataset,
    avoiding cross-source memory contention.  Single-source runs (``-k hirid``)
    automatically become sequential since all tests share one group.
    """
    for item in items:
        m = _NODE_RE.search(item.nodeid)
        if m:
            source = m.group("source") or m.group("ext_source") or m.group("idt_source")
            if source:
                item.add_marker(pytest.mark.xdist_group(name=source))


def _parse_node_id(nodeid: str) -> tuple[str, str]:
    """Extract (source, concept_or_label) from a test node ID.

    Returns ("unknown", nodeid) for unrecognised patterns.
    """
    m = _NODE_RE.search(nodeid)
    if not m:
        # Fallback: use last bracket group as label
        return ("unknown", nodeid.rsplit("::", 1)[-1])
    if m.group("source"):
        return (m.group("source"), f"{m.group('concept')} @ {m.group('interval')}")
    return (m.group("ext_source"), m.group("ext_concept"))


def _is_comparison_test(nodeid: str) -> bool:
    """Return True if the node ID belongs to a comparison test module."""
    return "tests/comparison/" in nodeid


def pytest_terminal_summary(
    terminalreporter: object,
    exitstatus: int,  # noqa: ARG001
    config: object,  # noqa: ARG001
) -> None:
    """Print console report and write GitHub Actions job summary (if available)."""
    _print_parallelism_line(terminalreporter)

    # --- Console report for extensive comparison results ---
    _print_extensive_console_report(terminalreporter)
    _print_grid_agreement_report(terminalreporter)

    # --- GitHub Actions job summary ---
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return

    # terminalreporter.stats is dict[str, list[TestReport]]
    stats: dict = getattr(terminalreporter, "stats", {})
    passed = [r for r in stats.get("passed", []) if _is_comparison_test(r.nodeid)]
    failed = [r for r in stats.get("failed", []) if _is_comparison_test(r.nodeid)]
    skipped = [r for r in stats.get("skipped", []) if _is_comparison_test(r.nodeid)]

    total = len(passed) + len(failed) + len(skipped)
    if total == 0:
        return

    lines: list[str] = []

    # Overall header
    pct = f"{len(passed) / (len(passed) + len(failed)):.0%}" if (passed or failed) else "N/A"
    lines.append(
        f"## R vs Python Comparison — "
        f"{len(passed)} passed, {len(failed)} failed, "
        f"{len(skipped)} skipped ({pct})"
    )
    lines.append("")
    lines.append(f"`{parallelism_label()}`")
    lines.append("")

    # Detail table
    lines.append("| Test | Status | Details |")
    lines.append("|------|--------|---------|")

    for report in sorted(passed, key=lambda r: r.nodeid):
        source, label = _parse_node_id(report.nodeid)
        lines.append(f"| `{source}` / {label} | :white_check_mark: PASS | |")

    for report in sorted(failed, key=lambda r: r.nodeid):
        source, label = _parse_node_id(report.nodeid)
        detail = ""
        if hasattr(report, "longreprtext"):
            first_line = report.longreprtext.strip().split("\n")[-1][:120]
            detail = first_line.replace("|", "\\|")
        lines.append(f"| `{source}` / {label} | :x: FAIL | {detail} |")

    for report in sorted(skipped, key=lambda r: r.nodeid):
        source, label = _parse_node_id(report.nodeid)
        reason = ""
        if hasattr(report, "longrepr") and isinstance(report.longrepr, tuple):
            reason = str(report.longrepr[2])[:120].replace("|", "\\|")
        lines.append(f"| `{source}` / {label} | :fast_forward: SKIP | {reason} |")

    lines.append("")

    # Collapsible per-concept details for extensive tests
    for source_name in sorted(_extensive_results):
        ext = _extensive_results[source_name]
        ext_skipped = _extensive_skipped.get(source_name, [])
        ext_nodata = _extensive_nodata.get(source_name, [])
        n_p = sum(1 for r in ext if r.match)
        n_f = len(ext) - n_p
        n_s = len(ext_skipped)
        n_nd = len(ext_nodata)

        lines.append(
            f"<details><summary><b>{source_name}</b> extensive: "
            f"{n_p}/{len(ext)} passed, {n_f} failed, {n_s} skipped"
            + (f", {n_nd} no data" if n_nd else "")
            + "</summary>"
        )
        lines.append("")
        if ext:
            lines.append(_extensive_diff_totals_line(ext).strip())
            lines.append("")
        lines.append(
            "| Concept | Status | R rows | Py rows | Values differing (exact / beyond tol) | Detail |"
        )
        lines.append("|---|---|--:|--:|--:|---|")

        for r in sorted(ext, key=lambda x: x.concept):
            icon = ":white_check_mark:" if r.match else ":x:"
            detail = r.detail()[:100] if not r.match else ""
            marker = r.marker()
            if marker:
                detail = f"{detail} {marker}".strip()
            detail = detail.replace("|", "\\|")
            counts = (
                f"{r.n_values_differing:,} / {r.n_values_beyond_tol:,}" if r.values_compared else ""
            )
            lines.append(
                f"| {r.concept} | {icon} | {r.r_rows} | {r.py_rows} | {counts} | {detail} |"
            )

        if ext_skipped:
            lines.append("")
            lines.append("**Skipped:**")
            for name, reason in sorted(ext_skipped):
                short = reason[:120].replace("|", "\\|")
                lines.append(f"- `{name}`: {short}")

        if ext_nodata:
            lines.append("")
            lines.append(f"**No data ({n_nd}):** {', '.join(sorted(ext_nodata))}")

        lines.append("")
        lines.append("</details>")
        lines.append("")

    with open(summary_path, "a") as f:
        f.write("\n".join(lines) + "\n")


def _extensive_report_line(r: ComparisonResult) -> str:
    """One console line per concept: status, row counts, the value difference
    counts (``ComparisonResult.diff_counts``, when values were compared) and,
    where values were not compared on a plain unique-key join of all rows, a
    compact marker (``ComparisonResult.marker``). Counts only, never data
    values."""
    status = "PASS" if r.match else "FAIL"
    row_info = f"R={r.r_rows:>6d} rows  Py={r.py_rows:>6d} rows"
    if r.row_diff is not None:
        row_info += f"  (diff={r.row_diff})"
    line = f"  [{status}] {r.concept:20s}  {row_info}"
    counts = r.diff_counts()
    if counts:
        line = f"{line}  {counts}"
    marker = r.marker()
    return f"{line}  {marker}" if marker else line


def _extensive_diff_totals_line(results: list[ComparisonResult]) -> str:
    """Per-source totals of the value difference counts (counts only)."""
    compared = [r for r in results if r.values_compared]
    with_diff = [r for r in compared if r.n_values_differing]
    beyond = [r for r in compared if r.n_values_beyond_tol]
    return (
        f"  Values differing: exact {sum(r.n_values_differing for r in compared):,} / "
        f"beyond tol {sum(r.n_values_beyond_tol for r in compared):,}  |  "
        f"concepts with values compared: {len(compared)}  |  any difference: "
        f"{len(with_diff)}  |  beyond tol: {len(beyond)} "
        f"(of them passing: {sum(1 for r in beyond if r.match)})"
    )


def grid_agreement_lines() -> list[str]:
    """One line per per-stay grid comparison: cells, overlap, disagreement counts and
    shares, and the tolerances that applied (counts only, never values)."""
    lines = []
    for g in GRID_AGREEMENT:
        value_share = g.value_disagree / g.overlap if g.overlap else 0.0
        null_share = g.null_disagree / g.cells if g.cells else 0.0
        lines.append(
            f"  [GRID] {g.test} {g.source}/{g.concept} @ {g.interval_h:g}h  "
            f"cells={g.cells}  overlap={g.overlap}  "
            f"value_disagree={g.value_disagree} ({value_share:.6%}, tol {g.value_tol:.2%})  "
            f"null_disagree={g.null_disagree} ({null_share:.6%}, tol {g.null_tol:.2%})"
        )
    return lines


def _print_grid_agreement_report(terminalreporter: object) -> None:
    """Print the grid agreement lines, if any grid comparison ran."""
    if not GRID_AGREEMENT:
        return
    write = getattr(terminalreporter, "write_line", print)
    write("")
    write("Per-stay grid agreement (counts only):")
    for line in grid_agreement_lines():
        write(line)


def _print_extensive_console_report(terminalreporter: object) -> None:
    """Print a human-readable summary to the terminal for extensive comparison."""
    if not _extensive_results:
        return

    # Use terminalreporter.write_line if available, else print
    write = getattr(terminalreporter, "write_line", print)

    for source_name in sorted(_extensive_results):
        results = _extensive_results[source_name]
        skipped = _extensive_skipped.get(source_name, [])
        nodata = _extensive_nodata.get(source_name, [])

        n_pass = sum(1 for r in results if r.match)
        n_fail = len(results) - n_pass
        n_skip = len(skipped)
        n_nodata = len(nodata)
        total = len(results) + n_skip

        write("")
        write("=" * 70)
        write(f"Extensive comparison report: {source_name}")
        write(f"  {parallelism_label()}")
        write("=" * 70)
        summary = (
            f"  Compared: {len(results)}  |  Passed: {n_pass}  |  "
            f"Failed: {n_fail}  |  Skipped: {n_skip}"
        )
        if n_nodata:
            summary += f"  |  No data: {n_nodata}"
        summary += f"  |  Total: {total}"
        write(summary)
        if results:
            match_rate = n_pass / len(results)
            write(f"  Match rate: {match_rate:.1%}")
            passes = [r for r in results if r.match]
            write(
                f"  Passes with a [marker]: {sum(1 for r in passes if r.marker())}  |  "
                f"{PATH_DUP_GROUPED}: {sum(1 for r in passes if r.path == PATH_DUP_GROUPED)}"
                f"  |  {PATH_DUP_POSITIONAL}: "
                f"{sum(1 for r in passes if r.path == PATH_DUP_POSITIONAL)}  |  "
                f"unmatched rows: {sum(1 for r in passes if r.n_unmatched_rows)}"
            )
            write(_extensive_diff_totals_line(results))
        write("-" * 70)

        for r in sorted(results, key=lambda x: x.concept):
            write(_extensive_report_line(r))
            if not r.match:
                for m in (r.failures or r.mismatches)[:3]:
                    write(f"         {m}")

        if skipped:
            write("-" * 70)
            write("  Skipped:")
            for name, reason in sorted(skipped):
                write(f"    {name:20s}  {reason}")

        if nodata:
            write("-" * 70)
            write(f"  No data ({n_nodata}): {', '.join(sorted(nodata))}")

        write("=" * 70)
