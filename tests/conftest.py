"""Pytest configuration and hooks for pricu tests."""

from __future__ import annotations

import os

# Cap native thread pools per process before pricu imports Polars. The default
# pool scales with the core count, so concurrent workers can oversubscribe the host.
# Export POLARS_MAX_THREADS or RAYON_NUM_THREADS to override these defaults.
os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import pytest  # noqa: E402

from pricu.config.loader import list_available_sources  # noqa: E402

# Markers whose tests each load a full ICU dataset. Run them serially to bound
# memory and thread use, since each holds a dataset and its own Polars thread pool.
_DATA_MARKERS = frozenset({"integration", "comparison", "extensive"})


def _markexpr_admits_data(markexpr: str) -> bool:
    """Return whether a ``-m`` expression can select a data-marked test.

    Use pytest's evaluator to match its selection rules. An empty expression
    selects all tests.
    """
    if not markexpr.strip():
        return True
    try:
        from _pytest.mark.expression import Expression
    except Exception:
        # Assume data tests can be selected if the evaluator is unavailable.
        return True
    expr = Expression.compile(markexpr)
    # A data marker is reachable iff a test whose *only* marker is that data
    # marker would be selected by the expression.
    return any(expr.evaluate(lambda name, _m=m: name == _m) for m in _DATA_MARKERS)


def pytest_configure(config: pytest.Config) -> None:
    """Block xdist when data-backed tests can run.

    Check on the controller before workers start to limit concurrent memory
    and thread use. The guard applies when ``PRICU_TEST_DATA`` is set and
    ``-m`` can select a data-backed test. Without a data directory those tests
    skip, so ``pytest -n auto`` is allowed.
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

    They download from PhysioNet. They run only when the expression requires
    the marker, such as ``-m network`` or ``-m "network or integration"``.
    "Requires" means true with only ``network`` set and false with no marker
    set. The check uses ``Expression``, pytest's private ``-m`` parser, so it
    agrees with pytest's own selection.

    A ``-m "not network"`` in ``addopts`` would not suffice. A command-line
    ``-m`` replaces it, so a filter such as
    ``-m "not (comparison or integration or extensive)"`` would select the
    network tests again.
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
