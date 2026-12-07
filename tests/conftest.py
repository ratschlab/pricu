"""Pytest configuration and hooks for pricu tests."""

from __future__ import annotations

import os

# --- Bound native thread pools BEFORE pricu/polars is imported ---------------
# Polars (and its Rayon backend) default to one worker thread per logical core.
# On a many-core machine a single test can start dozens of threads, and
# running several data-heavy tests at once oversubscribes the machine and
# crashes it. Cap each *process* to a small pool here; a caller who knows what
# they are doing can override by exporting POLARS_MAX_THREADS / RAYON_NUM_THREADS
# themselves. This must run before the first polars import, hence above the
# pricu import below.
os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import pytest  # noqa: E402

from pricu.config.loader import list_available_sources  # noqa: E402

# Markers whose tests each load a full ICU dataset. They must run serially —
# one dataset at a time — because each holds a dataset in memory and drives
# Polars at the per-process thread cap above. Running several at once (xdist)
# exhausts memory and threads and can crash the machine.
_DATA_MARKERS = frozenset({"integration", "comparison", "extensive"})


def _markexpr_admits_data(markexpr: str) -> bool:
    """True if a ``-m`` expression could select any data-marked test.

    Uses pytest's own expression evaluator so the answer matches real test
    selection exactly (no brittle string parsing). An empty expression selects
    everything, hence admits data tests.
    """
    if not markexpr.strip():
        return True
    try:
        from _pytest.mark.expression import Expression
    except Exception:
        # Can't introspect on this pytest version — err on the safe (blocking)
        # side. Expression has been stable for years, so this is effectively
        # unreachable on supported versions.
        return True
    expr = Expression.compile(markexpr)
    # A data marker is reachable iff a test whose *only* marker is that data
    # marker would be selected by the expression.
    return any(expr.evaluate(lambda name, _m=m: name == _m) for m in _DATA_MARKERS)


def pytest_configure(config: pytest.Config) -> None:
    """Refuse to run data-backed tests under xdist parallelism.

    The default ``pytest`` invocation is serial (no ``-n``), which is correct
    for the data tests. This guard runs once on the xdist *controller* — before
    any worker spawns or dataset loads — so that ``-n auto`` / ``-n <N>``
    (handy for the fast unit suite) cannot *accidentally* be pointed at the
    integration/comparison/extensive suites, where running multiple datasets
    concurrently oversubscribes the machine and crashes it.

    It only fires when those tests would actually execute — i.e. when
    ``PRICU_TEST_DATA`` is set. Without a data dir the data tests skip, so
    parallelism is harmless and a bare ``pytest -n auto`` still works.
    """
    # Workers carry ``workerinput``; only the controller should decide.
    if hasattr(config, "workerinput"):
        return
    # No data dir → data tests skip → parallel is harmless.
    if not os.environ.get("PRICU_TEST_DATA"):
        return

    n = getattr(config.option, "numprocesses", None)
    parallel = n in ("auto", "logical") or (isinstance(n, int) and n > 1)
    if not parallel:
        return

    markexpr = getattr(config.option, "markexpr", "") or ""
    if not _markexpr_admits_data(markexpr):
        return

    excl = " or ".join(sorted(_DATA_MARKERS))
    raise pytest.UsageError(
        f"Refusing to run data-backed tests ({'/'.join(sorted(_DATA_MARKERS))}) "
        f"under xdist parallelism (-n {n}) with PRICU_TEST_DATA set. Each loads "
        f"a full ICU dataset and drives Polars at one thread per core, so "
        f"running several at once oversubscribes the machine and crashes it. "
        f"Run data tests serially (drop -n); parallelize only the unit suite:\n"
        f'  pytest -m "not ({excl})" -n auto'
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``network`` tests unless the ``-m`` expression asks for them.

    They download from PhysioNet. A plain ``pytest`` or the unit-suite
    expression ``-m "not (comparison or integration or extensive)"`` would
    select them, so they run only when the expression *requires* the marker
    (``-m network``, ``-m "network or integration"``, ...).

    A ``-m "not network"`` in ``addopts`` would not do: a second ``-m`` on the
    command line replaces it instead of combining with it, so the CI
    expression would select the network tests again. Hence this hook.
    ``Expression`` is pytest's private ``-m`` parser (also used by
    ``_markexpr_admits_data`` above); it gives the same answer as pytest's own
    selection. "Requires" means: true when only ``network`` is set, and false
    when no marker is set.
    """
    markexpr = getattr(config.option, "markexpr", "") or ""
    if markexpr.strip():
        from _pytest.mark.expression import Expression

        expr = Expression.compile(markexpr)
        if expr.evaluate(lambda name: name == "network") and not expr.evaluate(lambda _: False):
            return
    skip = pytest.mark.skip(reason="network test; select it with -m network")
    for item in items:
        if item.get_closest_marker("network") is not None:
            item.add_marker(skip)


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, exitstatus: int, config: pytest.Config
) -> None:
    """Add a summary of integration test coverage at the end of the test run."""
    # Only show summary if integration tests were run
    if not hasattr(terminalreporter.config.option, "markexpr"):
        return

    test_data_dir = os.environ.get("PRICU_TEST_DATA")
    if not test_data_dir:
        return

    # Import here to avoid import errors when test data is not available
    try:
        from tests.data.test_integration import _discover_available_sources

        available = _discover_available_sources()
        all_sources = list_available_sources()

        terminalreporter.section("Integration Test Coverage")
        terminalreporter.write_line(
            f"  Tested {len(available)}/{len(all_sources)} available sources: "
            f"{', '.join(available) if available else 'none'}"
        )

        untested = [s for s in all_sources if s not in available]
        if untested:
            terminalreporter.write_line(f"  Untested (no data): {', '.join(untested)}")
    except Exception:
        # Silently skip summary if imports fail
        pass
