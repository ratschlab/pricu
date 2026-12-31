"""Skip and failure rules for the comparison and integration harnesses.

The default unit tests call the harness functions with synthetic fixtures and
invoke integration fixtures through ``__wrapped__`` with a stub ``import_src``.

Skip when a required dataset or R reference is missing. When the prerequisite
is present, Python errors must trigger ``pytest.fail`` with only the exception
type and with chaining suppressed, since exception messages can include data
values.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import list_available_sources, load_concept_dict, load_src_cfg
from pricu.config.models import ItemClass
from pricu.core.tables import IdTable
from pricu.data.concepts import ConceptUnavailableError, _load_concept
from pricu.data.paths import src_cfg_dir
from tests.comparison import conftest as comparison_conftest
from tests.comparison import test_extensive_comparison as text
from tests.comparison import test_grid_comparison as tgrid
from tests.comparison.lane_record import LaneRecord
from tests.data import test_cohort_integration as t_cohort
from tests.data import test_integration as t_integ
from tests.data import test_meds_integration as t_meds
from tests.import_support import ImportFailed, has_raw_files

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

# Synthetic stand-in for a value that an exception might expose.
_SENTINEL = "SENTINEL-6f1e"

_PY_ERRORS = [
    pytest.param(ValueError(_SENTINEL), id="ValueError"),
    pytest.param(KeyError(_SENTINEL), id="KeyError"),
    pytest.param(pl.exceptions.ComputeError(_SENTINEL), id="ComputeError"),
]


@pytest.fixture(autouse=True)
def _no_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests use synthetic sources, whatever ``PRICU_TEST_DATA`` is set to."""
    monkeypatch.setattr(comparison_conftest, "_TEST_DATA_DIR", None)


def _capture(call: Callable[[], object]) -> BaseException | None:
    """The exception *call* raises (skips and failures included), else ``None``."""
    try:
        call()
    except BaseException as exc:  # noqa: BLE001 - skips, pytest.fail, assertions, errors
        return exc
    return None


def _outcome(call: Callable[[], object]) -> str:
    """``"pass"`` / ``"skip"`` / ``"fail"`` (pytest.fail) / ``"raised:<ExceptionType>"``."""
    exc = _capture(call)
    if exc is None:
        return "pass"
    if isinstance(exc, pytest.skip.Exception):
        return "skip"
    if isinstance(exc, pytest.fail.Exception):
        return "fail"
    return f"raised:{type(exc).__name__}"


def _assert_clean_failure(call: Callable[[], object], error: BaseException) -> None:
    """*call* ends in ``pytest.fail`` that names *error*'s type, not its text or traceback."""
    exc = _capture(call)
    assert isinstance(exc, pytest.fail.Exception), repr(exc)
    message = str(exc)
    assert type(error).__name__ in message
    assert _SENTINEL not in message
    assert exc.__cause__ is None
    assert exc.__context__ is None or exc.__suppress_context__


def _write_ref(ref_dir: Path, key: str, df: pl.DataFrame, **meta: object) -> Path:
    """An R reference dir holding one synthetic table under *key*."""
    df.write_parquet(ref_dir / f"{key}.parquet")
    (ref_dir / "_grid_metadata.json").write_text(
        json.dumps({key: {"file": f"{key}.parquet", **meta}})
    )
    return ref_dir


def _raiser(exc: BaseException) -> Callable[..., Any]:
    def _raise(*_a: object, **_k: object) -> Any:
        raise exc

    return _raise


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tgrid, "attach_src", lambda *_a, **_k: object())
    monkeypatch.setattr(tgrid, "GRID_AGREEMENT", [])
    monkeypatch.setattr(tgrid, "load_concept_dict", _concept_dict)


def _r_grid(concepts: list[str], empty: tuple[str, ...] = ()) -> pl.DataFrame:
    """Build a synthetic R grid indexed by floating-point minutes.

    Use all-missing columns for *empty*, matching R's output for undefined
    concepts.
    """
    n = 3
    cols: dict[str, list[Any]] = {"stay_id": [1] * n, "t": [0.0, 1.0, 2.0]}
    for c in concepts:
        cols[c] = [None] * n if c in empty else [1.0, 2.0, 3.0]
    return pl.DataFrame(cols, schema_overrides=dict.fromkeys(empty, pl.Float64))


def _concept_dict(
    *, undefined: tuple[str, ...] = (), recursive: dict[str, list[str]] | None = None
) -> dict[str, Any]:
    """A fake concept dictionary: every concept has items for the source except *undefined*.

    *recursive* maps a concept to its sub-concepts; such a concept has no items itself.
    """
    recursive = recursive or {}
    names = {*tgrid._MV_DYNAMIC, *tgrid._CLIPPED_CONCEPTS, *undefined, *recursive}

    def _cfg(name: str) -> SimpleNamespace:
        has_items = name not in undefined and name not in recursive
        return SimpleNamespace(
            is_recursive=name in recursive,
            items_for_source=lambda _s, _v=None: (
                [SimpleNamespace(class_=ItemClass.SEL)] if has_items else []
            ),
            concepts=recursive.get(name),
        )

    return {n: _cfg(n) for n in names}


def _py_grid(concepts: list[str]) -> SimpleNamespace:
    df = pl.DataFrame(
        {"stay_id": [1] * 3, "t": [0, 60_000_000, 120_000_000]}
        | {c: [1.0, 2.0, 3.0] for c in concepts}
    ).with_columns(pl.col("t").cast(pl.Duration("us")))
    return SimpleNamespace(df=df, index_var="t")


def _run_clipped(
    tmp_path: Path, concept: str = "hr", *, has_data: bool = True, r_empty: bool = False
) -> None:
    r_grid = _r_grid([concept], (concept,) if r_empty else ())
    _write_ref(tmp_path, f"clipped__{concept}", r_grid, id_var="stay_id", index_var="t")
    tgrid.test_clipped_grid_matches_r(
        "src",
        concept,
        1.0,
        grid_r_reference=lambda _s, _i: tmp_path,
        import_source_for_comparison=lambda _s: tmp_path if has_data else None,
    )


def _run_multivariate(
    tmp_path: Path,
    r_concepts: list[str],
    *,
    has_data: bool = True,
    r_empty: tuple[str, ...] = (),
) -> None:
    _write_ref(tmp_path, "mv_dyn", _r_grid(r_concepts, r_empty), id_var="stay_id", index_var="t")
    tgrid.test_extract_ts_multivariate_matches_r(
        "src",
        grid_r_reference=lambda _s, _i: tmp_path,
        import_source_for_comparison=lambda _s: tmp_path if has_data else None,
    )


def _run_stay_windows(tmp_path: Path, *, has_data: bool = True) -> None:
    df = pl.DataFrame({"stay_id": [1], "start": [0.0], "end": [60.0]})
    _write_ref(tmp_path, "stay_windows", df, id_var="stay_id")
    tgrid.test_stay_windows_matches_r(
        "src",
        grid_r_reference=lambda _s, _i: tmp_path,
        import_source_for_comparison=lambda _s: tmp_path if has_data else None,
    )


# ---------------------------------------------------------------------------
# test_grid_comparison.py: Python errors after an R reference exists
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exc", _PY_ERRORS)
def test_clipped_python_error_with_r_reference_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None, exc: BaseException
) -> None:
    monkeypatch.setattr(tgrid, "extract_ts", _raiser(exc))
    _assert_clean_failure(lambda: _run_clipped(tmp_path), exc)


@pytest.mark.parametrize("exc", _PY_ERRORS)
def test_multivariate_python_error_with_r_reference_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None, exc: BaseException
) -> None:
    monkeypatch.setattr(tgrid, "extract_ts", _raiser(exc))
    _assert_clean_failure(lambda: _run_multivariate(tmp_path, ["hr"]), exc)


@pytest.mark.parametrize("exc", _PY_ERRORS)
def test_stay_windows_python_error_with_r_reference_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None, exc: BaseException
) -> None:
    monkeypatch.setattr(tgrid, "stay_windows", _raiser(exc))
    _assert_clean_failure(lambda: _run_stay_windows(tmp_path), exc)


def test_multivariate_concept_dropped_by_python_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    """Detect missing Python columns because ``load_concepts`` logs and drops
    failed concepts during multi-concept ``extract_ts`` calls.
    """
    monkeypatch.setattr(tgrid, "extract_ts", lambda *_a, **_k: (_py_grid(["hr"]), None))
    exc = _capture(lambda: _run_multivariate(tmp_path, ["hr", "map"]))
    assert isinstance(exc, AssertionError) and "'map' column only in R" in str(exc)


def test_multivariate_concept_only_in_python_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    """A Python-only column is a mismatch."""
    monkeypatch.setattr(tgrid, "extract_ts", lambda *_a, **_k: (_py_grid(["hr", "map"]), None))
    exc = _capture(lambda: _run_multivariate(tmp_path, ["hr"]))
    assert isinstance(exc, AssertionError) and "'map' column only in Py" in str(exc)


# An undefined concept is unloadable. Skip if its R reference is empty and
# fail if it has values. Loading errors for defined concepts fail.


def test_clipped_concept_undefined_for_source_with_empty_r_reference_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    monkeypatch.setattr(tgrid, "load_concept_dict", lambda: _concept_dict(undefined=("glu",)))
    monkeypatch.setattr(tgrid, "extract_ts", _raiser(ValueError("none could be loaded")))
    assert _outcome(lambda: _run_clipped(tmp_path, "glu", r_empty=True)) == "skip"


def test_clipped_concept_undefined_for_source_but_r_has_values_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    monkeypatch.setattr(tgrid, "load_concept_dict", lambda: _concept_dict(undefined=("glu",)))
    monkeypatch.setattr(tgrid, "extract_ts", _raiser(ValueError("none could be loaded")))
    exc = _capture(lambda: _run_clipped(tmp_path, "glu"))
    assert isinstance(exc, pytest.fail.Exception)
    assert "R has values but pricu defines no items" in str(exc)


# If ricu produces no grid or values, including after an R error such as a
# missing input concept, skip if pricu is also empty and fail if it has values.


def _run_clipped_without_r_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, concept: str, py_values: bool
) -> None:
    (tmp_path / "_grid_metadata.json").write_text("{}")
    monkeypatch.setattr(tgrid, "_R_CLIPPED_ERRORS", {("src", 1.0): {concept: "an R error"}})
    py = _py_grid([concept])
    if not py_values:
        py.df = py.df.with_columns(pl.lit(None, dtype=pl.Float64).alias(concept))
    monkeypatch.setattr(tgrid, "extract_ts", lambda *_a, **_k: (py, None))
    tgrid.test_clipped_grid_matches_r(
        "src",
        concept,
        1.0,
        grid_r_reference=lambda _s, _i: tmp_path,
        import_source_for_comparison=lambda _s: tmp_path,
    )


def test_clipped_no_r_grid_and_empty_python_grid_skips_as_no_source_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    exc = _capture(lambda: _run_clipped_without_r_grid(tmp_path, monkeypatch, "hr", False))
    assert isinstance(exc, pytest.skip.Exception)
    assert str(exc.msg).startswith("no source data for src/hr")


def test_clipped_no_r_grid_but_python_values_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    exc = _capture(lambda: _run_clipped_without_r_grid(tmp_path, monkeypatch, "hr", True))
    assert isinstance(exc, pytest.fail.Exception)
    assert "but pricu's grid has values" in str(exc)


def test_clipped_no_r_grid_and_r_not_run_still_skips_without_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    """Skip before calling pricu when the R report is missing."""
    (tmp_path / "_grid_metadata.json").write_text("{}")
    monkeypatch.setattr(tgrid, "_R_CLIPPED_ERRORS", {})
    monkeypatch.setattr(tgrid, "extract_ts", _raiser(AssertionError("must not run")))
    exc = _capture(
        lambda: tgrid.test_clipped_grid_matches_r(
            "src",
            "hr",
            1.0,
            grid_r_reference=lambda _s, _i: tmp_path,
            import_source_for_comparison=lambda _s: tmp_path,
        )
    )
    assert isinstance(exc, pytest.skip.Exception)
    assert "not run this session" in str(exc.msg)


def _run_concept_without_r_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, py_rows: int
) -> None:
    monkeypatch.setattr(text, "attach_src", lambda *_a, **_k: object())
    df = pl.DataFrame({"stay_id": list(range(py_rows)), "hr": [1.0] * py_rows})
    monkeypatch.setattr(text, "load_concept", lambda *_a, **_k: SimpleNamespace(df=df))
    text.test_concept_comparison(
        "src",
        "hr",
        ensure_r_references_for_source=lambda _s: None,
        r_reference_cache_dir=tmp_path,
        import_source_for_comparison=lambda _s: tmp_path,
    )


@pytest.mark.parametrize(
    ("concept", "outcome"), [("hr", "pass"), ("patient_id", "fail"), ("hospital_id", "fail")]
)
def test_one_differing_id_fails_where_a_value_may_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, concept: str, outcome: str
) -> None:
    ref = pl.DataFrame({"stay_id": [1, 2, 3], concept: [2e7, 3e7, 4e7]})  # so that 1 is little
    ref_dir = tmp_path / "src" / "1h"
    ref_dir.mkdir(parents=True)
    ref.write_parquet(ref_dir / "ref.parquet")
    meta = {concept: {"file": "ref.parquet", "id_var": "stay_id", "nrows": 3}}
    (ref_dir / "_metadata.json").write_text(json.dumps(meta))
    df = ref.with_columns(pl.col(concept) + (pl.col("stay_id") == 2))
    monkeypatch.setattr(text, "attach_src", lambda *_a, **_k: object())
    monkeypatch.setattr(text, "load_concept", lambda *_a, **_k: IdTable(df, id_vars=["stay_id"]))
    monkeypatch.setattr(text, "_extensive_results", {})
    result = _outcome(
        lambda: text.test_concept_comparison(
            "src",
            concept,
            ensure_r_references_for_source=lambda _s: None,
            r_reference_cache_dir=tmp_path,
            import_source_for_comparison=lambda _s: tmp_path,
        )
    )
    assert result == outcome


def test_concept_no_r_data_and_empty_python_skips_as_no_source_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exc = _capture(lambda: _run_concept_without_r_data(tmp_path, monkeypatch, 0))
    assert isinstance(exc, pytest.skip.Exception)
    assert str(exc.msg).startswith("no source data for src/hr")


def test_concept_no_r_data_but_python_rows_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exc = _capture(lambda: _run_concept_without_r_data(tmp_path, monkeypatch, 2))
    assert isinstance(exc, pytest.fail.Exception)
    assert "but pricu returned 2 rows" in str(exc)


def test_concept_no_r_data_and_python_error_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(text, "attach_src", lambda *_a, **_k: object())
    monkeypatch.setattr(text, "load_concept", _raiser(ValueError(_SENTINEL)))
    _assert_clean_failure(
        lambda: text.test_concept_comparison(
            "src",
            "hr",
            ensure_r_references_for_source=lambda _s: None,
            r_reference_cache_dir=tmp_path,
            import_source_for_comparison=lambda _s: tmp_path,
        ),
        ValueError(_SENTINEL),
    )


def test_clipped_concept_with_items_and_python_error_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    """A load error fails for a defined concept even with an empty R reference."""
    monkeypatch.setattr(tgrid, "extract_ts", _raiser(ValueError(_SENTINEL)))
    _assert_clean_failure(
        lambda: _run_clipped(tmp_path, "glu", r_empty=True), ValueError(_SENTINEL)
    )


def test_bundled_dictionary_defines_hr_everywhere() -> None:
    """The real dictionary: hr is defined for every bundled source."""
    for name in list_available_sources():
        assert tgrid._defined_for_source("hr", name)


def test_defined_for_source_agrees_with_the_loader_over_the_bundled_dictionary() -> None:
    """Check that the harness and loader agree on bundled non-recursive concepts.

    ``_load_concept`` raises ``ConceptUnavailableError`` exactly when the
    harness treats a concept as undefined. A stub environment supplies the
    source name needed for that decision.
    """
    for source in list_available_sources():
        env: Any = SimpleNamespace(config=SimpleNamespace(name=source, version=None))
        for name, cfg in load_concept_dict().items():
            if cfg.is_recursive:
                continue
            try:
                _load_concept(name, env)
            except ConceptUnavailableError:
                unavailable = True
            except Exception:  # noqa: BLE001 - past the availability decision, no data to go on
                unavailable = False
            else:
                unavailable = False
            assert tgrid._defined_for_source(name, source) != unavailable, f"{source}/{name}"


def test_recursive_concept_is_defined_through_its_sub_concepts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        tgrid,
        "load_concept_dict",
        lambda: _concept_dict(
            undefined=("glu",),
            recursive={"sofa": ["glu", "hr"], "sep3": ["glu"], "outer": ["sofa"]},
        ),
    )
    assert tgrid._defined_for_source("sofa", "src")
    assert tgrid._defined_for_source("outer", "src")
    assert not tgrid._defined_for_source("sep3", "src")
    assert not tgrid._defined_for_source("glu", "src")
    assert not tgrid._defined_for_source("not_in_the_dictionary", "src")


def test_multivariate_undefined_concept_with_empty_r_column_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    """R writes an all-missing column for a concept the source does not define."""
    requested: list[list[str]] = []

    def _extract(concepts: list[str], *_a: object, **_k: object) -> tuple[SimpleNamespace, None]:
        requested.append(list(concepts))
        if "glu" in concepts:  # a loader that raises on an undefined concept
            raise ValueError(_SENTINEL)
        return _py_grid(["hr"]), None

    monkeypatch.setattr(tgrid, "load_concept_dict", lambda: _concept_dict(undefined=("glu",)))
    monkeypatch.setattr(tgrid, "extract_ts", _extract)
    assert _outcome(lambda: _run_multivariate(tmp_path, ["hr", "glu"], r_empty=("glu",))) == "pass"
    assert requested and all("glu" not in c for c in requested)  # only defined concepts requested


def test_multivariate_undefined_concept_with_r_values_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    monkeypatch.setattr(tgrid, "load_concept_dict", lambda: _concept_dict(undefined=("glu",)))
    monkeypatch.setattr(tgrid, "extract_ts", lambda *_a, **_k: (_py_grid(["hr"]), None))
    exc = _capture(lambda: _run_multivariate(tmp_path, ["hr", "glu"]))
    assert isinstance(exc, AssertionError) and "R has values but pricu defines no items" in str(exc)


def test_multivariate_defined_concept_with_empty_r_column_and_no_python_column_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    """A missing Python column for a defined concept fails even if R's column is empty."""
    monkeypatch.setattr(tgrid, "extract_ts", lambda *_a, **_k: (_py_grid(["hr"]), None))
    exc = _capture(lambda: _run_multivariate(tmp_path, ["hr", "glu"], r_empty=("glu",)))
    assert isinstance(exc, AssertionError) and "'glu' column only in R" in str(exc)


def test_stay_windows_every_bundled_source_has_an_id_win_helper() -> None:
    """Every bundled source has an id_win_helper, so ``stay_windows`` needs no
    NotImplementedError skip."""
    from pricu.data import id_windows as w

    for name in list_available_sources():
        cfg = load_src_cfg(name)
        assert any(p in w._ID_WIN_REGISTRY for p in cfg.class_prefix) or name in w._ID_WIN_REGISTRY


# Controls: legitimate skips and the happy path.


def _grid_test_calls(
    importer: Callable[[str], Path | None],
) -> dict[str, Callable[[Path | None], None]]:
    """The three grid tests, called with R directory *d* and the given importer."""

    def _ref(d: Path | None) -> Callable[[str, float], Path | None]:
        return lambda _s, _i: d

    return {
        "clipped": lambda d: tgrid.test_clipped_grid_matches_r(
            "src",
            "hr",
            1.0,
            grid_r_reference=_ref(d),
            import_source_for_comparison=importer,
        ),
        "multivariate": lambda d: tgrid.test_extract_ts_multivariate_matches_r(
            "src", grid_r_reference=_ref(d), import_source_for_comparison=importer
        ),
        "stay_windows": lambda d: tgrid.test_stay_windows_matches_r(
            "src", grid_r_reference=_ref(d), import_source_for_comparison=importer
        ),
    }


_NO_REFERENCE = [
    pytest.param("generation_failed", id="R-generation-failed"),
    pytest.param("key_missing", id="key-missing"),
    pytest.param("key_error", id="R-error-entry"),
]


@pytest.mark.parametrize("which", ["clipped", "multivariate", "stay_windows"])
@pytest.mark.parametrize("scenario", _NO_REFERENCE)
def test_grid_tests_without_r_reference_skip_before_touching_python(
    tmp_path: Path, fake_env: None, which: str, scenario: str
) -> None:
    """A missing R reference triggers a skip before the Python import."""
    called: list[str] = []

    def _spy(source: str) -> Path | None:
        called.append(source)
        return tmp_path

    key = {"clipped": "clipped__hr", "multivariate": "mv_dyn", "stay_windows": "stay_windows"}[
        which
    ]
    r_dir: Path | None = tmp_path
    if scenario == "generation_failed":
        r_dir = None
    elif scenario == "key_missing":
        (tmp_path / "_grid_metadata.json").write_text(json.dumps({"other": {}}))
    else:
        entry = {"file": None, "error": "R failed"}
        (tmp_path / "_grid_metadata.json").write_text(json.dumps({key: entry}))
    assert _outcome(lambda: _grid_test_calls(_spy)[which](r_dir)) == "skip"
    assert called == []


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(lambda tmp: _run_clipped(tmp, has_data=False), id="clipped"),
        pytest.param(lambda tmp: _run_multivariate(tmp, ["hr"], has_data=False), id="multivariate"),
        pytest.param(lambda tmp: _run_stay_windows(tmp, has_data=False), id="stay_windows"),
    ],
)
def test_grid_tests_skip_when_the_raw_data_is_absent(
    tmp_path: Path, fake_env: None, run: Callable[[Path], None]
) -> None:
    """Missing raw inputs trigger a skip even with a cached R reference."""
    assert _outcome(lambda: run(tmp_path)) == "skip"


def test_clipped_matching_grids_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    monkeypatch.setattr(tgrid, "extract_ts", lambda *_a, **_k: (_py_grid(["hr"]), None))
    assert _outcome(lambda: _run_clipped(tmp_path)) == "pass"


def test_multivariate_concept_missing_on_both_sides_still_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    """A concept the source does not define is absent from R and Python alike."""
    monkeypatch.setattr(tgrid, "extract_ts", lambda *_a, **_k: (_py_grid(["hr"]), None))
    assert _outcome(lambda: _run_multivariate(tmp_path, ["hr"])) == "pass"


# ---------------------------------------------------------------------------
# integration fixtures: import errors of an available demo become skips
# ---------------------------------------------------------------------------

_SRC = "miiv_demo"
_MODULES = [
    pytest.param(t_integ, id="test_integration"),
    pytest.param(t_cohort, id="test_cohort_integration"),
    pytest.param(t_meds, id="test_meds_integration"),
]
_IMPORT_ERRORS = [
    pytest.param(ValueError(_SENTINEL), id="ValueError"),
    pytest.param(RuntimeError(_SENTINEL), id="RuntimeError"),
    pytest.param(pl.exceptions.ComputeError(_SENTINEL), id="ComputeError"),
    pytest.param(KeyError(_SENTINEL), id="KeyError"),
    # A present dataset failing mid-import (e.g. a file listed but unreadable).
    pytest.param(FileNotFoundError(_SENTINEL), id="FileNotFoundError"),
]


def _write_raw_files(src_dir: Path, source: str = _SRC) -> None:
    """Empty placeholders at the raw-file paths of the first configured table."""
    table = next(t for t in load_src_cfg(source).tables.values() if t.files)
    for name in table.files:
        (src_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (src_dir / name).write_bytes(b"")


def _data_root(tmp_path: Path, content: str) -> Path:
    """A data root holding ``_SRC`` with *content*: ``raw`` (importable files),
    ``none`` (empty dir) or the name of a stray entry (``.DS_Store``, ``README.md``, ``sub/``)."""
    root = tmp_path / "data"
    src = src_cfg_dir(load_src_cfg(_SRC), root)
    src.mkdir(parents=True)
    if content == "raw":
        _write_raw_files(src)
    elif content.endswith("/"):
        (src / content).mkdir()
    elif content != "none":
        (src / content).write_text("synthetic")
    return root


def _wired(
    mod: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exc: BaseException,
    *,
    content: str = "raw",
) -> None:
    """Make *mod* see one available demo (see :func:`_data_root`) whose import raises *exc*."""
    root = _data_root(tmp_path, content)
    monkeypatch.setattr(mod, "_TEST_DATA_DIR", str(root))
    monkeypatch.setattr(mod, "_AVAILABLE", [_SRC])
    monkeypatch.setattr(mod, "import_src", _raiser(exc))


def _fixture_fn(mod: ModuleType, name: str) -> Callable[..., Any]:
    wrapped: Callable[..., Any] = getattr(getattr(mod, name), "__wrapped__")  # noqa: B009
    return wrapped


def _first_use(mod: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> object:
    """Run the module's import fixture(s) and fetch the demo as a test would."""
    if mod is t_meds:
        imported = _fixture_fn(mod, "imported")(tmp_path_factory)
        exports = _fixture_fn(mod, "exports")(imported, tmp_path_factory)
        return mod._get(exports, _SRC)
    imported = _fixture_fn(mod, "imported_sources")(tmp_path_factory)
    return mod._get_data_dir(_SRC, imported)


@pytest.mark.parametrize("mod", _MODULES)
@pytest.mark.parametrize("exc", _IMPORT_ERRORS)
def test_import_error_of_available_demo_is_not_a_skip(
    mod: ModuleType,
    exc: BaseException,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    _wired(mod, monkeypatch, tmp_path, exc, content="raw")
    _assert_clean_failure(lambda: _first_use(mod, tmp_path_factory), exc)


@pytest.mark.parametrize("exc", _IMPORT_ERRORS)
def test_all_tables_imported_does_not_skip_on_import_error(
    exc: BaseException,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    _wired(t_integ, monkeypatch, tmp_path, exc, content="raw")

    def _run() -> None:
        imported = _fixture_fn(t_integ, "imported_sources")(tmp_path_factory)
        t_integ.test_all_tables_imported(_SRC, imported)

    _assert_clean_failure(_run, exc)


# Controls: an absent or empty dataset stays a legitimate skip.


def test_absent_dataset_is_not_available(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(t_integ, "_TEST_DATA_DIR", str(tmp_path))  # no <source> dir inside
    assert t_integ._discover_available_sources() == []


_NO_RAW = ["none", ".DS_Store", "README.md", "empty_subdir/"]


@pytest.mark.parametrize("content", _NO_RAW)
@pytest.mark.parametrize("mod", _MODULES)
def test_dataset_dir_without_raw_files_still_skips(
    mod: ModuleType,
    content: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """An empty dir, or one with only stray entries, is an absent dataset."""
    _wired(mod, monkeypatch, tmp_path, FileNotFoundError("No CSV files found"), content=content)
    assert _outcome(lambda: _first_use(mod, tmp_path_factory)) == "skip"


@pytest.mark.parametrize("mod", [m for m in _MODULES if m.values[0] is not t_meds])
def test_successful_import_of_available_demo_is_used(
    mod: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A successful demo import provides the imported directory to the tests."""
    _wired(mod, monkeypatch, tmp_path, ValueError("unused"), content="raw")
    monkeypatch.setattr(mod, "import_src", lambda *_a, **_k: None)
    assert isinstance(_first_use(mod, tmp_path_factory), Path)


@pytest.mark.parametrize("content", _NO_RAW)
def test_has_raw_files_ignores_stray_entries(tmp_path: Path, content: str) -> None:
    assert not has_raw_files(str(_data_root(tmp_path, content)), _SRC)


def test_has_raw_files_accepts_the_configured_raw_files(tmp_path: Path) -> None:
    assert has_raw_files(str(_data_root(tmp_path, "raw")), _SRC)
    assert not has_raw_files(None, _SRC)


# Errors loading hr propagate.


def test_integration_hr_load_error_is_not_a_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(t_integ, "attach_src", lambda *_a, **_k: object())
    monkeypatch.setattr(t_integ, "load_concept", _raiser(ValueError(_SENTINEL)))
    outcome = _outcome(lambda: t_integ.test_load_concept_hr(_SRC, {_SRC: tmp_path}))
    assert outcome == "raised:ValueError"


def test_cohort_integration_hr_load_error_is_not_a_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(t_cohort, "attach_src", lambda *_a, **_k: object())
    monkeypatch.setattr(t_cohort, "extract_ts", _raiser(ValueError(_SENTINEL)))
    outcome = _outcome(lambda: t_cohort.test_extract_ts_smoke(_SRC, {_SRC: tmp_path}))
    assert outcome == "raised:ValueError"


# ---------------------------------------------------------------------------
# comparison conftest: import_source_for_comparison
# ---------------------------------------------------------------------------


def _comparison_importer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    content: str,
    exc: BaseException | None,
) -> tuple[Callable[[str], Path | None], list[str]]:
    """The fixture function wired to a synthetic data root; also the import calls."""
    root = _data_root(tmp_path, content)
    calls: list[str] = []

    def _import(name: str, **_k: object) -> None:
        calls.append(name)
        if exc is not None:
            raise exc

    monkeypatch.setattr(comparison_conftest, "_TEST_DATA_DIR", str(root))
    monkeypatch.setattr(comparison_conftest, "_TEST_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(comparison_conftest, "import_src", _import)
    monkeypatch.setattr(comparison_conftest, "RECORD", LaneRecord())
    fixture: Any = comparison_conftest.import_source_for_comparison
    importer: Callable[[str], Path | None] = fixture.__wrapped__()
    return importer, calls


@pytest.mark.parametrize("content", _NO_RAW)
def test_comparison_import_absent_dataset_returns_none(
    content: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    importer, calls = _comparison_importer(monkeypatch, tmp_path, content=content, exc=None)
    assert importer(_SRC) is None
    assert calls == []


@pytest.mark.parametrize("exc", _IMPORT_ERRORS)
def test_comparison_import_error_of_available_dataset_fails(
    exc: BaseException, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    importer, calls = _comparison_importer(monkeypatch, tmp_path, content="raw", exc=exc)
    _assert_clean_failure(lambda: importer(_SRC), exc)
    _assert_clean_failure(lambda: importer(_SRC), exc)  # reuses the cached failure
    assert calls == [load_src_cfg(_SRC).key]


def test_comparison_import_success_returns_the_import_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    importer, calls = _comparison_importer(monkeypatch, tmp_path, content="raw", exc=None)
    assert importer(_SRC) == tmp_path / "cache" / "py_import"
    assert calls == [load_src_cfg(_SRC).key]


def test_import_failure_message_names_only_the_exception_type() -> None:
    with pytest.raises(pytest.fail.Exception) as info:
        ImportFailed("ComputeError").fail(_SRC)
    assert "ComputeError" in str(info.value) and _SRC in str(info.value)


@pytest.mark.parametrize(("folder", "has_rass"), [("v1_0_6", False), ("v1_0_8", True)])
def test_a_lane_covers_the_items_of_its_version(
    folder: str, has_rass: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concepts with items for one version only are compared in the lane of that version."""
    (tmp_path / "sic" / folder).mkdir(parents=True)
    monkeypatch.setattr(comparison_conftest, "_TEST_DATA_DIR", str(tmp_path))
    assert ("rass" in text._concepts_for_source("sic")) is has_rass
    assert tgrid._defined_for_source("rass", "sic") is has_rass
    assert "crea" in text._concepts_for_source("sic")
