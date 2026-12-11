"""Extensive R vs Python comparison: all concepts (including rec_cncpt) per dataset.

Each concept becomes its own pytest node, enabling per-concept filtering::

    # Single concept
    pytest -m extensive -k "mimic_demo-hr" -v --no-cov

    # Multiple concepts
    pytest -m extensive -k "mimic_demo-hr or mimic_demo-resp" -v --no-cov

    # All concepts for a source
    pytest -m extensive -k "mimic_demo" -v --no-cov

Usage:
    PRICU_TEST_DATA=/path/to/data pytest -m extensive tests/comparison/test_extensive_comparison.py -v --no-cov

PYTEST_DONT_REWRITE: pytest's assertion rewriting is off in this module, so a
failing assert cannot print DataFrame previews or id sets (patient data) into
logs or JUnit reports. Failure messages are aggregate-only.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest

from pricu.config.loader import load_concept_dict
from pricu.config.models import ConceptConfig
from pricu.core.tables import IdTable, TsTable
from pricu.data.concepts import load_concept
from pricu.data.env import attach_src

from .compare_utils import (
    align_r_names,
    compare_dataframes,
    load_r_reference,
    max_value_diffs,
    prepare_py_df,
    prepare_r_df,
    row_count_rtol,
    value_diff_pct,
)
from .conftest import (
    _AVAILABLE,
    _extensive_nodata,
    _extensive_results,
    _extensive_skipped,
    comparison_n_workers,
)

# Concepts excluded from the extensive comparison.
_SKIP_CONCEPTS = {
    "abx_duration",  # win_tbl concept not yet fully supported
}

# Recurrent / grid-heavy concepts compared on the window-clipped grid instead
# (tests/comparison/test_grid_comparison.py::test_clipped_grid_matches_r).
# A standalone (unclipped) load_concepts in R expands their fill_gaps grids
# beyond Python's 1-year clip, so row counts would differ here; the clipped
# path bounds the grid to the stay, so it needs no relaxed tolerances.
_GRID_TESTED_CONCEPTS = {
    "sofa",
    "sofa4",
    "pf_ratio",
    "urine24",
}

# Sources with downloaded data that are NOT yet integrated into pricu.
# Exclude from extensive comparison to avoid slow, failing R generation.
_SKIP_SOURCES: set[str] = set()

# Known R-side bugs: (source, concept) pairs where Python is correct
# but R produces wrong results.  These are skipped in comparison.
_KNOWN_R_BUGS: set[tuple[str, str]] = set()

# Per-concept value diff tolerance overrides (fraction of compared values that
# may be beyond rtol/atol).  Default (compare_utils.value_diff_pct): 0.2% for
# every concept.  An override here wins.
_VALUE_DIFF_RTOL: dict[tuple[str, str], float] = {
    # None at present.
}

# Concepts where Python's 1-year fill_gaps clip + R's collapse→expand grid
# bug combine to produce large row count differences.  These get a relaxed
# row_count_rtol instead of the default.
_LARGE_GRID_RTOL: dict[tuple[str, str], float] = {
    # The grid-heavy concepts are compared on the clipped grid instead (see
    # _GRID_TESTED_CONCEPTS): that grid is bounded to the stay, so R and
    # Python produce identical row counts there.
}


def _concept_available_for_source(
    name: str,
    cfg: ConceptConfig,
    source_name: str,
    concept_dict: dict,
) -> bool:
    """Check if a concept (including rec_cncpt) is available for a source."""
    if name in _SKIP_CONCEPTS or name in _GRID_TESTED_CONCEPTS:
        return False

    # Non-recursive: check source_names directly
    if not cfg.is_recursive:
        return source_name in cfg.source_names

    # Recursive: available if ANY sub-concept is available for this source.
    # Sub-concepts can themselves be recursive, so we check recursively.
    if cfg.concepts is None:
        return False
    for sub_name in cfg.concepts:
        sub_cfg = concept_dict.get(sub_name)
        if sub_cfg is None:
            continue
        if _concept_available_for_source(sub_name, sub_cfg, source_name, concept_dict):
            return True
    return False


def _concepts_for_source(source_name: str) -> list[str]:
    """Discover all concepts available for a given source."""
    concept_dict = load_concept_dict()
    return sorted(
        name
        for name, cfg in concept_dict.items()
        if _concept_available_for_source(name, cfg, source_name, concept_dict)
    )


def _build_params() -> list[tuple[str, str]]:
    """Build (source_name, concept_name) pairs for parametrize."""
    params = []
    for source in _AVAILABLE:
        if source in _SKIP_SOURCES:
            continue
        for concept in _concepts_for_source(source):
            params.append((source, concept))
    return params


_PARAMS = _build_params()
_IDS = [f"{s}-{c}" for s, c in _PARAMS]


def _r_metadata_concepts(cache_dir: Path, source_name: str, interval_hours: float) -> set[str]:
    """Return the set of concepts present in R metadata (i.e., had data in R).

    Excludes concepts marked as empty (``file`` is None or ``empty`` is True).
    """
    meta_path = cache_dir / source_name / f"{interval_hours:g}h" / "_metadata.json"
    if not meta_path.exists():
        return set()
    with open(meta_path) as f:
        meta = json.load(f)
    if isinstance(meta, list):
        return set()
    return {k for k, v in meta.items() if v.get("file") is not None and not v.get("empty", False)}


def _load_py_concept(
    source_name: str,
    concept_name: str,
    interval: timedelta,
    import_source_for_comparison: Callable[[str], Path | None],
) -> IdTable | TsTable:
    """Import the source (lazily) and load *concept_name* in pricu; fail on error."""
    data_dir = import_source_for_comparison(source_name)
    if data_dir is None:
        pytest.skip(f"No raw data for {source_name}")
    env = attach_src(source_name, data_dir=data_dir)
    # Exception text can quote data values (e.g. a failed cast), so only the
    # exception type is reported, and the failure is raised outside the
    # ``except`` block so the original exception is not chained into the report.
    err: Exception | None = None
    try:
        return load_concept(concept_name, env, interval=interval, n_workers=comparison_n_workers())
    except Exception as e:
        err = e
    name = type(err).__name__
    _extensive_skipped.setdefault(source_name, []).append((concept_name, f"Python error: {name}"))
    pytest.fail(
        f"Python load_concept failed for {concept_name}: {name} "
        "(message not shown: it can quote data values)"
    )
    raise AssertionError  # unreachable, helps mypy


@pytest.mark.comparison
@pytest.mark.extensive
@pytest.mark.parametrize("source_name,concept_name", _PARAMS, ids=_IDS)
def test_concept_comparison(
    source_name: str,
    concept_name: str,
    ensure_r_references_for_source: Callable[[str], None],
    r_reference_cache_dir: Path,
    import_source_for_comparison: Callable[[str], Path | None],
) -> None:
    """Compare a single concept for a source against R reference."""
    interval_hours = 1.0
    interval = timedelta(hours=interval_hours)

    # Lazy: only generate R refs and import for this source
    ensure_r_references_for_source(source_name)

    # Skip known R-side bugs where Python is correct
    if (source_name, concept_name) in _KNOWN_R_BUGS:
        _extensive_nodata.setdefault(source_name, []).append(concept_name)
        pytest.skip(f"known R bug for {source_name}/{concept_name}")

    # Check if R had data for this concept
    r_concepts = _r_metadata_concepts(r_reference_cache_dir, source_name, interval_hours)

    if concept_name not in r_concepts:
        # ricu returned nothing (an empty table or an error, e.g. a missing input
        # concept). pricu must return nothing as well; then the source simply has
        # no data for the concept, and the test is skipped as such.
        py_empty = _load_py_concept(
            source_name, concept_name, interval, import_source_for_comparison
        )
        n = py_empty.df.height
        if n > 0:
            pytest.fail(
                f"ricu returned no data for {source_name}/{concept_name}, "
                f"but pricu returned {n} rows"
            )
        _extensive_nodata.setdefault(source_name, []).append(concept_name)
        pytest.skip(f"no source data for {source_name}/{concept_name} (ricu and pricu both empty)")

    # Load R reference
    ref = load_r_reference(r_reference_cache_dir, source_name, concept_name, interval_hours)
    if ref is None:
        _extensive_skipped.setdefault(source_name, []).append((concept_name, "no R reference file"))
        pytest.fail(f"R metadata lists {concept_name} but parquet file missing")
        return  # unreachable, but helps mypy narrow the type

    r_df, r_meta = ref
    r_df = prepare_r_df(r_df, r_meta)

    py_result = _load_py_concept(source_name, concept_name, interval, import_source_for_comparison)

    # Determine val_var for renaming
    meta = py_result.meta_vars()
    data_cols = [c for c in py_result.df.columns if c not in meta]
    val_var = data_cols[0] if len(data_cols) == 1 else None

    py_df = prepare_py_df(
        py_result.df,
        meta_vars=meta,
        val_var=val_var,
        concept_name=concept_name,
    )

    # Align index_var column names.  R and Python may use different names
    # for the time column (e.g. R="charttime", Python="index_var" or vice
    # versa).  Rename R's index column to match Python's.
    py_idx = getattr(py_result, "index_var", None)
    r_idx = r_meta.get("index_var") if isinstance(r_meta.get("index_var"), str) else None
    # When R metadata has {} or None, detect the index column from the DataFrame.
    if not r_idx:
        # Try literal "index_var" first, then known time column names
        for cand in (
            "index_var",
            "charttime",
            "starttime",
            "labresultoffset",
            "observationoffset",
            "nursingchartoffset",
            "respchartoffset",
            "intakeoutputoffset",
            "infusionoffset",
            "labtime",
            "monitor_time",
            "startdate",
            "aux_time",
        ):
            if cand in r_df.columns and cand not in (r_meta.get("id_var"), concept_name):
                r_idx = cand
                break

    # When Python returned IdTable (no index_var) but R kept an all-null
    # index column, drop it from R.
    if r_idx and py_idx is None and r_idx in r_df.columns:
        if r_df[r_idx].null_count() == r_df.height:
            r_df = r_df.drop(r_idx)
            r_idx = None

    # Rename R's index column to match Python's
    if (
        isinstance(r_idx, str)
        and isinstance(py_idx, str)
        and r_idx != py_idx
        and r_idx in r_df.columns
    ):
        r_df = r_df.rename({r_idx: py_idx})
        r_idx = py_idx
    # WinTable: map R's duration column (dur_var / vent_dur) to pricu's.
    r_df = align_r_names(r_df, r_meta, py_result, concept_name)

    # Build key_vars for join-based comparison fallback
    id_var = r_meta.get("id_var")
    key_vars: list[str] = [k for k in (id_var, py_idx or r_idx) if isinstance(k, str)]

    # When index_var is missing, look for other time-like columns that can
    # serve as secondary keys (e.g. chartdate for samp).
    if len(key_vars) == 1:
        r_common = set(r_df.columns) & set(py_df.columns)
        for candidate in ("chartdate", "charttime", "starttime", "admittime", "intime"):
            if candidate in r_common and candidate not in key_vars:
                key_vars.append(candidate)
                break

    # The same budget for every concept (compare_utils.value_diff_pct).
    concept_dict = load_concept_dict()
    is_rec = concept_name in concept_dict and concept_dict[concept_name].is_recursive
    tol_pct = value_diff_pct(source_name, concept_name, is_rec=is_rec, overrides=_VALUE_DIFF_RTOL)
    min_rows = min(r_df.height, py_df.height) if r_df.height > 0 else py_df.height
    max_diffs = max_value_diffs(min_rows, tol_pct)

    # Per-concept row count tolerance override for fill_gaps grid differences
    grid_rtol = _LARGE_GRID_RTOL.get((source_name, concept_name))
    if grid_rtol is None:
        grid_rtol = row_count_rtol(source_name, is_rec=is_rec)

    cmp = compare_dataframes(
        r_df,
        py_df,
        concept=concept_name,
        source=source_name,
        interval_hours=interval_hours,
        rtol=1e-4,
        atol=1e-4,
        key_vars=key_vars or None,
        row_count_rtol=grid_rtol,
        max_diff_count=max_diffs,
    )

    # Stash result for the terminal summary report
    _extensive_results.setdefault(source_name, []).append(cmp)

    if not cmp.match:
        counts = cmp.diff_counts()
        pytest.fail(
            f"{source_name}/{concept_name}: {cmp.detail()}\n"
            f"R={cmp.r_rows} rows, Py={cmp.py_rows} rows "
            + (
                f"{counts} (allowed beyond tol: {max_diffs:,} per column, {tol_pct:.1%}) "
                if counts
                else ""
            )
            + cmp.marker(always=True)
        )
