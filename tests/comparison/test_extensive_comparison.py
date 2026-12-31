"""Compare R and Python concepts, including ``rec_cncpt``, for each source.

Filter the pytest nodes by source and concept::

    # Single concept
    pytest -m extensive -k "mimic_demo-hr" -v --no-cov

    # Multiple concepts
    pytest -m extensive -k "mimic_demo-hr or mimic_demo-resp" -v --no-cov

    # All concepts for a source
    pytest -m extensive -k "mimic_demo" -v --no-cov

Usage::

    PRICU_TEST_DATA=... pytest -m extensive tests/comparison/test_extensive_comparison.py -v --no-cov

PYTEST_DONT_REWRITE: pytest's assertion rewriting is off in this module, so a
failing assert reports only aggregates to logs and JUnit reports.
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
    compared_exactly,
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
    lane_items,
)

# Concepts excluded from the extensive comparison.
_SKIP_CONCEPTS = {
    "abx_duration",  # requires full win_tbl support
}

# Concepts compared on the per-stay grid only (test_grid_comparison.py). Loaded on its own,
# a SOFA score fills gaps over the whole data range of a stay in ricu, but over at most one
# year in pricu, the default max_grid_span of TsTable.fill_gaps. The per-stay grid ends with
# the stay, so the limit plays no role there.
_GRID_TESTED_CONCEPTS = {
    "sofa",
    "sofa4",
}

# Sources not integrated into pricu. Excluding them avoids slow, failing R generation.
_SKIP_SOURCES: set[str] = set()

# Skip source and concept pairs where an R bug makes the reference unreliable.
_KNOWN_R_BUGS: set[tuple[str, str]] = set()

# Override the fraction of values allowed outside rtol/atol for a concept.
# compare_utils.value_diff_pct supplies the 0.2% default.
_VALUE_DIFF_RTOL: dict[tuple[str, str], float] = {}

# Relax row_count_rtol where R's collapse and expansion can produce a grid
# that differs from Python's one-year fill_gaps cap.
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

    # Non-recursive: check its items directly
    if not cfg.is_recursive:
        return bool(lane_items(cfg, source_name))

    # A recursive concept is available if any sub-concept is available.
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
    """Return R metadata concepts with a ``file`` and no ``empty`` flag set."""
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
    # Report only the exception type and fail outside except to keep potentially
    # sensitive exception text and chained tracebacks out of the report.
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

    # Skip comparisons with an unreliable R reference.
    if (source_name, concept_name) in _KNOWN_R_BUGS:
        _extensive_skipped.setdefault(source_name, []).append((concept_name, "known R bug"))
        pytest.skip(f"known R bug for {source_name}/{concept_name}")

    r_concepts = _r_metadata_concepts(r_reference_cache_dir, source_name, interval_hours)

    if concept_name not in r_concepts:
        # If R returns an empty table or errors, skip only when pricu also
        # has no result for the concept.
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

    # Align R's time column with Python's so both sides use the same join key.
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

    # Without index_var, use another time column when available, such as chartdate for samp.
    if len(key_vars) == 1:
        r_common = set(r_df.columns) & set(py_df.columns)
        for candidate in ("chartdate", "charttime", "starttime", "admittime", "intime"):
            if candidate in r_common and candidate not in key_vars:
                key_vars.append(candidate)
                break

    # Use compare_utils.value_diff_pct unless the concept overrides it. IDs have no tolerance.
    concept_dict = load_concept_dict()
    is_rec = concept_name in concept_dict and concept_dict[concept_name].is_recursive
    exact = concept_name in concept_dict and compared_exactly(concept_dict[concept_name])
    tol_pct = value_diff_pct(source_name, concept_name, is_rec=is_rec, overrides=_VALUE_DIFF_RTOL)
    min_rows = min(r_df.height, py_df.height) if r_df.height > 0 else py_df.height
    max_diffs = 0 if exact else max_value_diffs(min_rows, tol_pct)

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
        exact=exact,
    )

    # Stash result for the terminal summary report
    _extensive_results.setdefault(source_name, []).append(cmp)

    if not cmp.match:
        counts = cmp.diff_counts()
        pytest.fail(
            f"{source_name}/{concept_name}: {cmp.detail()}\n"
            f"R={cmp.r_rows} rows, Py={cmp.py_rows} rows "
            + (f"{counts} (allowed beyond tol: {max_diffs:,} per column) " if counts else "")
            + cmp.marker(always=True)
        )
