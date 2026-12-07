"""Core R vs Python comparison tests.

Tests key concepts across all available datasets at multiple intervals
with tight tolerances (rtol/atol 1e-4).

R generation failures and Python load failures are hard errors, not skips.
The only legitimate skip is when R confirms a concept has no data for a
source (concept absent from R metadata after successful generation).

Usage:
    PRICU_TEST_DATA=/path/to/data pytest -m comparison tests/comparison/test_core_comparison.py -v

PYTEST_DONT_REWRITE: pytest's assertion rewriting is off in this module, so a
failing assert cannot print DataFrame previews or id sets (patient data) into
logs or JUnit reports. Failure messages are aggregate-only.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest

from pricu.config.loader import load_concept_dict
from pricu.core.tables import IdTable, TsTable
from pricu.data.concepts import load_concept
from pricu.data.env import attach_src

from .compare_utils import (
    ComparisonResult,
    align_r_names,
    compare_dataframes,
    load_r_reference,
    prepare_py_df,
    prepare_r_df,
)
from .conftest import _AVAILABLE, CORE_CONCEPTS, TEST_INTERVALS, comparison_n_workers


def _make_params() -> list[tuple[str, str, float]]:
    """Build parametrize list: (source_name, concept_name, interval_hours).

    Skips recursive concepts and concepts without items for a given source.
    """
    concept_dict = load_concept_dict()
    params = []
    for source in _AVAILABLE:
        for concept in CORE_CONCEPTS:
            cfg = concept_dict.get(concept)
            if cfg is None or cfg.is_recursive or source not in cfg.source_names:
                continue
            for interval in TEST_INTERVALS:
                params.append((source, concept, interval.total_seconds() / 3600))
    return params


_PARAMS = _make_params()


@pytest.mark.comparison
@pytest.mark.parametrize(
    "source_name,concept_name,interval_hours",
    _PARAMS,
    ids=[f"{s}-{c}-{h}h" for s, c, h in _PARAMS],
)
def test_concept_matches_r(
    source_name: str,
    concept_name: str,
    interval_hours: float,
    ensure_core_r_references_for_source: Callable[[str], None],
    r_reference_cache_dir: Path,
    import_source_for_comparison: Callable[[str], Path | None],
) -> None:
    """Compare a single concept loaded in Python against R reference."""

    # Lazy: only generate R refs and import for this source
    ensure_core_r_references_for_source(source_name)

    ref = load_r_reference(r_reference_cache_dir, source_name, concept_name, interval_hours)
    if ref is None:
        # R ran successfully but produced no data for this concept/source — skip
        pytest.skip(f"R has no data for {source_name}/{concept_name} @ {interval_hours}h")
        return  # unreachable, helps mypy

    r_df, r_meta = ref
    r_df = prepare_r_df(r_df, r_meta)

    # --- Python side (failures are hard errors) ---
    data_dir = import_source_for_comparison(source_name)
    if data_dir is None:
        pytest.skip(f"No raw data for {source_name}")

    env = attach_src(source_name, data_dir=data_dir)

    py_result = load_concept(
        concept_name,
        env,
        interval=timedelta(hours=interval_hours),
        n_workers=comparison_n_workers(),
    )

    # Determine val_var for renaming
    val_var = _find_val_var(py_result, concept_name)
    py_df = prepare_py_df(
        py_result.df,
        meta_vars=py_result.meta_vars(),
        val_var=val_var,
        concept_name=concept_name,
    )

    # --- Compare ---
    # pricu names the index ``time`` (and a WinTable duration ``duration``);
    # map R's source-named columns onto those names.
    r_df = align_r_names(r_df, r_meta, py_result, concept_name)
    # Build key_vars for join-based comparison fallback
    py_idx = getattr(py_result, "index_var", None)
    key_vars: list[str] = [
        k for k in (r_meta.get("id_var"), py_idx or r_meta.get("index_var")) if isinstance(k, str)
    ]

    # Tolerate a few value differences from change_id tie-breaking: up to
    # 0.2 % of the compared rows per column (at least one).
    min_rows = min(r_df.height, py_df.height) if r_df.height > 0 else py_df.height
    max_diffs = max(1, int(min_rows * 0.002))

    result: ComparisonResult = compare_dataframes(
        r_df,
        py_df,
        concept=concept_name,
        source=source_name,
        interval_hours=interval_hours,
        rtol=1e-4,
        atol=1e-4,
        key_vars=key_vars or None,
        row_count_rtol=0.01,
        max_diff_count=max_diffs,
    )

    assert result.match, result.summary()


def _find_val_var(table: IdTable | TsTable, concept_name: str) -> str | None:
    """Find the value variable name in a loaded table."""
    meta: list[str] = table.meta_vars()
    data_cols: list[str] = [c for c in table.df.columns if c not in meta]
    if len(data_cols) == 1:
        return data_cols[0]
    # If concept name is already a column, no rename needed
    if concept_name in table.df.columns:
        return None
    return data_cols[0] if data_cols else None
