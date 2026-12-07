"""Unit tests for the ``PRICU_N_WORKERS`` switch of the comparison harness.

Synthetic, no data, no R. Not marked ``comparison``: they run in the default
unit gate. The call-site tests call the comparison test functions directly with
stub fixtures and a stub loader that records its keyword arguments, then stops.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from tests.comparison import conftest as cconf
from tests.comparison import test_core_comparison as tcore
from tests.comparison import test_extensive_comparison as text
from tests.comparison import test_grid_comparison as tgrid

_ENV = "PRICU_N_WORKERS"
_COMPARISON_DIR = Path(__file__).parent
_LOADERS = {"load_concept", "load_concepts", "extract_ts"}


class _Stop(BaseException):
    """Raised by the stub loader once it has recorded its call."""


@pytest.fixture(autouse=True)
def _fresh_n_workers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(_ENV, raising=False)
    cconf.comparison_n_workers.cache_clear()
    yield
    cconf.comparison_n_workers.cache_clear()


def _set_n_workers(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(_ENV, value)
    cconf.comparison_n_workers.cache_clear()


def _recorder(calls: list[dict[str, Any]]) -> Callable[..., Any]:
    def _load(*_args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        raise _Stop

    return _load


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_parse_default_is_serial(raw: str | None) -> None:
    assert cconf.parse_n_workers(raw) == 1


@pytest.mark.parametrize(("raw", "expected"), [("1", 1), ("4", 4), (" 16 ", 16)])
def test_parse_valid(raw: str, expected: int) -> None:
    assert cconf.parse_n_workers(raw) == expected


@pytest.mark.parametrize("raw", ["0", "-1", "-4", "1.5", "4x", "four", "true", "1e2"])
def test_parse_invalid_raises_clear_error(raw: str) -> None:
    with pytest.raises(ValueError, match=r"PRICU_N_WORKERS must be an integer >= 1, got"):
        cconf.parse_n_workers(raw)


def test_env_default_and_value(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cconf.comparison_n_workers() == 1
    _set_n_workers(monkeypatch, "6")
    assert cconf.comparison_n_workers() == 6


def test_bad_env_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_n_workers(monkeypatch, "0")
    with pytest.raises(pytest.UsageError, match="PRICU_N_WORKERS"):
        cconf.pytest_configure(None)


# ---------------------------------------------------------------------------
# Provenance line
# ---------------------------------------------------------------------------


def test_parallelism_label(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_n_workers(monkeypatch, "3")
    assert cconf.parallelism_label() == (
        f"parallelism: n_workers=3, polars_threads={pl.thread_pool_size()}"
    )


class _Reporter:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write_line(self, s: str) -> None:
        self.lines.append(s)


def test_parallelism_line_only_after_comparison_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_n_workers(monkeypatch, "2")
    monkeypatch.setattr(cconf, "_comparison_ran", {"any": False})
    unit_only = _Reporter()
    cconf._print_parallelism_line(unit_only)
    assert unit_only.lines == []

    monkeypatch.setattr(cconf, "_comparison_ran", {"any": True})
    with_cmp = _Reporter()
    cconf._print_parallelism_line(with_cmp)
    assert len(with_cmp.lines) == 1
    assert "parallelism: n_workers=2, polars_threads=" in with_cmp.lines[0]


def test_extensive_console_header_has_parallelism(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.comparison.compare_utils import compare_dataframes

    _set_n_workers(monkeypatch, "5")
    df = pl.DataFrame({"k": [1, 2], "v": [1.0, 2.0]})
    res = compare_dataframes(df, df, concept="c", source="s", interval_hours=1.0, key_vars=["k"])
    monkeypatch.setattr(cconf, "_extensive_results", {"s": [res]})
    reporter = _Reporter()
    cconf._print_extensive_console_report(reporter)
    assert sum("parallelism: n_workers=5" in line for line in reporter.lines) == 1


# ---------------------------------------------------------------------------
# Call sites pass the value through
# ---------------------------------------------------------------------------


def _stub_common(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    monkeypatch.setattr(module, "attach_src", lambda *_a, **_k: object())
    monkeypatch.setattr(module, "prepare_r_df", lambda df, _meta: df, raising=False)


def test_extensive_passes_n_workers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _set_n_workers(monkeypatch, "3")
    calls: list[dict[str, Any]] = []
    _stub_common(monkeypatch, text)
    monkeypatch.setattr(text, "_r_metadata_concepts", lambda *_a: {"hr"})
    monkeypatch.setattr(text, "load_r_reference", lambda *_a: (pl.DataFrame(), {}))
    monkeypatch.setattr(text, "_extensive_skipped", {})
    monkeypatch.setattr(text, "load_concept", _recorder(calls))
    with pytest.raises(_Stop):
        text.test_concept_comparison(
            "src",
            "hr",
            ensure_r_references_for_source=lambda _s: None,
            r_reference_cache_dir=tmp_path,
            import_source_for_comparison=lambda _s: tmp_path,
        )
    assert [c.get("n_workers") for c in calls] == [3]


def test_core_passes_n_workers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _set_n_workers(monkeypatch, "3")
    calls: list[dict[str, Any]] = []
    _stub_common(monkeypatch, tcore)
    monkeypatch.setattr(tcore, "load_r_reference", lambda *_a: (pl.DataFrame(), {}))
    monkeypatch.setattr(tcore, "load_concept", _recorder(calls))
    with pytest.raises(_Stop):
        tcore.test_concept_matches_r(
            "src",
            "hr",
            1.0,
            ensure_core_r_references_for_source=lambda _s: None,
            r_reference_cache_dir=tmp_path,
            import_source_for_comparison=lambda _s: tmp_path,
        )
    assert [c.get("n_workers") for c in calls] == [3]


@pytest.mark.parametrize(
    ("test_name", "loader", "args"),
    [
        ("test_merged_load_concepts_matches_r", "load_concepts", ("src",)),
        ("test_clipped_grid_matches_r", "extract_ts", ("src", "sofa", 1.0)),
        ("test_extract_ts_multivariate_matches_r", "extract_ts", ("src",)),
    ],
)
def test_grid_passes_n_workers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_name: str,
    loader: str,
    args: tuple[Any, ...],
) -> None:
    _set_n_workers(monkeypatch, "3")
    calls: list[dict[str, Any]] = []
    _stub_common(monkeypatch, tgrid)
    monkeypatch.setattr(tgrid, "_load_grid_ref", lambda *_a: (pl.DataFrame(), {}))
    monkeypatch.setattr(tgrid, "_defined_for_source", lambda *_a: True)  # "src" is no real source
    monkeypatch.setattr(tgrid, loader, _recorder(calls))
    with pytest.raises(_Stop):
        getattr(tgrid, test_name)(
            *args,
            grid_r_reference=lambda *_a: tmp_path,
            import_source_for_comparison=lambda _s: tmp_path,
        )
    assert [c.get("n_workers") for c in calls] == [3]


def _loader_calls(path: Path, only_in: str | None = None) -> list[ast.Call]:
    tree: ast.AST = ast.parse(path.read_text())
    if only_in is not None:
        tree = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == only_in
        )
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _LOADERS
    ]


def test_every_comparison_load_passes_n_workers() -> None:
    """Every pricu load in a comparison test module
    passes ``n_workers=``, so new call sites cannot silently stay serial."""
    sources: list[tuple[Path, str | None]] = [
        (p, None) for p in sorted(_COMPARISON_DIR.glob("test_*.py"))
    ]
    missing, n_calls = [], 0
    for path, only_in in sources:
        for call in _loader_calls(path, only_in):
            n_calls += 1
            if not any(kw.arg == "n_workers" for kw in call.keywords):
                missing.append(f"{path.name}:{call.lineno} {ast.unparse(call.func)}")
    assert n_calls >= 5
    assert missing == []
