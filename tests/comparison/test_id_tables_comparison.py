"""Compare Python ``id_windows`` and ``id_origin`` against R ricu references.

This sits between the import/normalization layer and the concept layer.
Errors in ``id_win_helper`` or ``id_orig_helper`` would otherwise show up only
as row-count drifts in downstream event-stream concepts, and small ones could
be absorbed by the tolerance of the extensive comparison. Comparing the id
tables directly catches them without loading any clinical concept.

The id tables have their own R generator script
(``tests/comparison/r_scripts/generate_id_tables.R``) rather than being part of
``generate_reference.R``: the output schema is different (one parquet per id
level, no per-interval subdir, no concept metadata), and keeping them apart
keeps both scripts simple.  See
``conftest.py::ensure_id_tables_r_references_for_source`` for the
orchestrator / content-hash logic.

Demo-safe: in CI we only have demo datasets, so every parametrized case
that targets a non-demo source is silently skipped via ``_AVAILABLE``.

PYTEST_DONT_REWRITE: pytest's assertion rewriting is off in this module, so a
failing assert cannot print DataFrame previews or id sets (patient data) into
logs or JUnit reports. Failure messages are aggregate-only.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_src_cfg
from pricu.config.models import IdLevelConfig
from pricu.data.adapters import SourceAdapter, get_adapter
from pricu.data.env import SourceEnv, attach_src
from pricu.data.id_windows import id_windows

from .conftest import _AVAILABLE

# ---------------------------------------------------------------------------
# Parametrisation
# ---------------------------------------------------------------------------


def _id_levels(source_name: str) -> list[IdLevelConfig]:
    """Return id_cfg entries for *source_name* sorted innermost-first."""
    cfg = load_src_cfg(source_name)
    return sorted(cfg.id_cfg.values(), key=lambda x: x.position, reverse=True)


def _origin_params() -> tuple[list[tuple[str, str]], list[str]]:
    """Build (source, id_var) cases for the origin tests."""
    params: list[tuple[str, str]] = []
    for src in _AVAILABLE:
        try:
            levels = _id_levels(src)
        except Exception:  # noqa: BLE001 — config issues should not crash collection
            continue
        for level in levels:
            params.append((src, level.id))
    ids = [f"{s}-{v}" for s, v in params]
    return params, ids


def _windows_params() -> tuple[list[str], list[str]]:
    """Sources we generate id_windows for (skip single-level sources)."""
    sources: list[str] = []
    for src in _AVAILABLE:
        try:
            if len(_id_levels(src)) >= 1:
                sources.append(src)
        except Exception:  # noqa: BLE001
            continue
    return sources, list(sources)


_ORIGIN_PARAMS, _ORIGIN_IDS = _origin_params()
_WINDOWS_PARAMS, _WINDOWS_IDS = _windows_params()


# ---------------------------------------------------------------------------
# Comparison helper (specialised for id-tables)
# ---------------------------------------------------------------------------


_ONE_MINUTE_US = 60_000_000
"""Tolerance for duration comparisons -- 1 minute in microseconds.

R and Python both post-condition to integer-minute resolution, so the
expected diff is zero. The 1-minute slack guards against a ``floor`` vs
``trunc`` discrepancy at sub-minute boundaries.
"""

_EXACT_SOURCES = frozenset({"sic"})
"""Sources compared without the slack: both sides round seconds down once."""


def _tolerance_us(source_name: str) -> int:
    return 0 if source_name in _EXACT_SOURCES else _ONE_MINUTE_US


def _normalize_python_origin(
    py_df: pl.DataFrame,
    id_var: str,  # noqa: ARG001
    env: SourceEnv,  # noqa: ARG001
    adapter: SourceAdapter,  # noqa: ARG001
) -> pl.DataFrame:
    """Shift Python's ``__origin__`` into R's reference frame.

    R's ``id_origin(src, id)`` returns the origin time of *id* expressed in
    the source's absolute timeline (i.e. relative to whatever anchor the
    raw data table uses).  Python's ``adapter.compute_origin(env, id)``
    returns the same conceptual quantity but in pricu's internal Duration
    frame, which for some adapters differs by a per-source offset.

    Both implementations use the same absolute frame for every supported
    source, so this helper is a pass-through. It is the hook for a
    per-source frame conversion, should an adapter ever need one.
    """
    return py_df


def _detect_r_anchor_id(r_df: pl.DataFrame, candidate_ids: list[str]) -> str | None:
    """Find which id has ``<id>_start`` uniformly zero in R's windows table.

    R's ``id_windows()`` post-condition is that the primary id's ``_start``
    column ranges over ``[0, 0]``.  Different ``id_win_helper.*_env``
    methods pick different anchors:

    * mimic / eicu / hirid / miiv: ``ids[1L]`` -- most-granular id.
    * aumc: ``ids[2L]`` -- the **coarser** id (patientid).

    Detect dynamically by scanning candidate ``<id>_start`` columns for
    one whose values are uniformly zero.  Returns the matching id name,
    or None when no candidate qualifies (caller falls back to most-granular).
    """
    for id_var in candidate_ids:
        col = f"{id_var}_start"
        if col not in r_df.columns:
            continue
        series = r_df[col]
        if series.is_null().any():
            continue
        if isinstance(series.dtype, pl.Duration):
            lo = series.dt.total_microseconds().min()
            hi = series.dt.total_microseconds().max()
        elif series.dtype.is_numeric():
            # R's .dt_to_min stores difftimes as Float64 minutes.
            lo = series.min()
            hi = series.max()
        else:
            continue
        if lo == 0 and hi == 0:
            return id_var
    return None


def _normalize_python_windows(py_df: pl.DataFrame, anchor_id: str) -> pl.DataFrame:
    """Re-express Python ``id_windows`` rows in *anchor_id*'s own frame.

    Python's :func:`pricu.data.id_windows.id_windows` keeps all start/end
    columns in absolute (subject-anchored) time.  R's canonical convention
    (every ``id_win_helper.*_env`` method) subtracts the anchor id's
    ``_start`` value from every ``*_start`` / ``*_end`` column, making
    ``<anchor>_start == 0`` for every row.  We mirror that subtraction
    here so the comparison is on a common reference frame.  The anchor id
    is *not* always the most-granular id (e.g. aumc anchors on patientid,
    not admissionid) so the caller must pass the dynamically-detected
    one.
    """
    anchor_col = f"{anchor_id}_start"
    if anchor_col not in py_df.columns:
        return py_df
    time_cols = [
        c
        for c in py_df.columns
        if (c.endswith("_start") or c.endswith("_end"))
        and c in py_df.columns
        and isinstance(py_df[c].dtype, pl.Duration)
    ]
    anchor_dtype = py_df[anchor_col].dtype
    if not isinstance(anchor_dtype, pl.Duration):
        return py_df
    shifts = pl.col(anchor_col).alias("__anchor__")
    out = py_df.with_columns(shifts)
    for c in time_cols:
        out = out.with_columns((pl.col(c) - pl.col("__anchor__")).alias(c))
    return out.drop("__anchor__")


def _coerce_id(series: pl.Series) -> pl.Series:
    """Cast an id column to a comparable form (R Int32 vs Py Int64/Float64)."""
    if series.dtype.is_numeric():
        return series.cast(pl.Float64)
    return series.cast(pl.String)


def _r_minutes_to_duration(col: pl.Series) -> pl.Series:
    """R reference stores difftimes as ``Float64`` minutes; convert to ``Duration(us)``."""
    if isinstance(col.dtype, pl.Duration):
        return col
    if col.dtype.is_numeric():
        return (col.cast(pl.Float64) * 60_000_000).cast(pl.Int64).cast(pl.Duration("us"))
    return col


def _strip_tz_and_floor_minute(col: pl.Series) -> pl.Series:
    """Strip timezones and floor to the nearest minute for stable comparison.

    R's `write_parquet` annotates Datetimes with UTC; Python's source-tree
    Datetimes are tz-naive but represent the same instant.  Both sides
    post-condition to minute resolution.  Cast to ms-naive after replacing
    tz with None to bring the two onto a common dtype.
    """
    if isinstance(col.dtype, pl.Datetime):
        return col.dt.replace_time_zone(None).dt.truncate("1m")
    return col


def _is_time_column(name: str) -> bool:
    """Heuristic for value-columns that should be interpreted as durations."""
    return (
        name.endswith("_start")
        or name.endswith("_end")
        or name.endswith("_time")
        or name in {"intime", "outtime", "admittime", "dischtime", "dob", "dod", "starttime"}
    )


def _normalise_for_compare(
    df: pl.DataFrame,
    id_cols: list[str],
    value_cols: list[str],
    *,
    time_cols: set[str],
) -> pl.DataFrame:
    """Cast id-like columns to a common scalar type, time-like columns to Duration(us).

    Non-time value columns (e.g. cross-level ids) are coerced via
    :func:`_coerce_id` so a Float vs Int mismatch does not crash the join.
    """
    out = df
    for c in id_cols:
        if c in out.columns:
            out = out.with_columns(_coerce_id(out[c]).alias(c))
    for c in value_cols:
        if c not in out.columns:
            continue
        col_dtype = out[c].dtype
        if isinstance(col_dtype, pl.Datetime):
            # Datetime origin column (e.g. hirid id_origin):
            # strip tz and floor to minute so R's UTC-tagged Datetime and
            # Python's naive Datetime compare as equal when they represent
            # the same instant at minute resolution.
            out = out.with_columns(_strip_tz_and_floor_minute(out[c]).alias(c))
        elif c in time_cols:
            out = out.with_columns(_r_minutes_to_duration(out[c]).alias(c))
        else:
            # Non-time value column -- normalise to a comparable scalar dtype
            out = out.with_columns(_coerce_id(out[c]).alias(c))
    return out


def _diff_range_minutes(diff_us: pl.Series) -> str:
    """Smallest and largest R - Py difference, in minutes (an aggregate, no rows)."""
    lo, hi = diff_us.min(), diff_us.max()
    if not isinstance(lo, int | float) or not isinstance(hi, int | float):
        return "R - Py range unavailable"
    return f"R - Py from {lo / 60e6:g} to {hi / 60e6:g} min"


def _compare_id_table(
    r_df: pl.DataFrame,
    py_df: pl.DataFrame,
    id_cols: list[str],
    value_cols: list[str],
    *,
    label: str,
    tolerance_us: int = _ONE_MINUTE_US,
) -> list[str]:
    """Compare two id-keyed structural tables.

    Returns a list of mismatch strings (empty => match).  Differences are
    reported in this priority order:

    1. Row count differs.
    2. ID sets differ (rows only in R / only in Py).
    3. Per-id value differences above *tolerance_us* (default 1 minute) on any
       time column.
    4. Any other column-level difference.

    The messages carry aggregates only (counts, column names, dtypes, the
    range of the R - Py time differences), never row values: they end up in
    test logs and JUnit reports, and the tables hold patient ids and times.
    """
    mismatches: list[str] = []

    if r_df.height != py_df.height:
        mismatches.append(f"{label}: row count mismatch (R={r_df.height}, Py={py_df.height})")

    if not id_cols:
        return mismatches

    time_cols = {c for c in value_cols if _is_time_column(c)}
    # If a column is Duration on either side, treat it as a time column.
    for c in value_cols:
        if c in r_df.columns and isinstance(r_df[c].dtype, pl.Duration):
            time_cols.add(c)
        if c in py_df.columns and isinstance(py_df[c].dtype, pl.Duration):
            time_cols.add(c)

    r_norm = _normalise_for_compare(r_df, id_cols, value_cols, time_cols=time_cols)
    py_norm = _normalise_for_compare(py_df, id_cols, value_cols, time_cols=time_cols)

    # Only compare on columns present in both (value column names should
    # match by convention but we tolerate R's raw start-column name not
    # being rewritten).
    common_value_cols = [c for c in value_cols if c in r_norm.columns and c in py_norm.columns]
    r_only = [c for c in value_cols if c in r_norm.columns and c not in py_norm.columns]
    py_only = [c for c in value_cols if c in py_norm.columns and c not in r_norm.columns]
    if r_only:
        mismatches.append(f"{label}: columns only in R: {r_only}")
    if py_only:
        mismatches.append(f"{label}: columns only in Py: {py_only}")

    joined = r_norm.select([*id_cols, *common_value_cols]).join(
        py_norm.select([*id_cols, *common_value_cols]),
        on=id_cols,
        how="full",
        suffix="_py",
    )

    # Rows missing from either side
    only_r = joined.filter(
        pl.col(id_cols[0] + "_py" if id_cols[0] + "_py" in joined.columns else id_cols[0]).is_null()
    )
    only_py = joined.filter(pl.col(id_cols[0]).is_null())
    if only_r.height:
        mismatches.append(
            f"{label}: {only_r.height} of {r_df.height} R rows have no Py row with the "
            f"same {id_cols}"
        )
    if only_py.height:
        mismatches.append(
            f"{label}: {only_py.height} of {py_df.height} Py rows have no R row with the "
            f"same {id_cols}"
        )

    # Value-column comparison on the inner-joined rows
    matched = joined.filter(
        pl.col(id_cols[0]).is_not_null()
        & pl.col(
            id_cols[0] + "_py" if id_cols[0] + "_py" in joined.columns else id_cols[0]
        ).is_not_null()
    )
    for col in common_value_cols:
        py_col = f"{col}_py"
        if py_col not in matched.columns:
            continue
        r_series = matched[col]
        py_series = matched[py_col]
        # Dtypes as loaded, before normalisation: the useful debugging hint.
        dtypes = f"R dtype {r_df.schema[col]}, Py dtype {py_df.schema[col]}"
        of_rows = f"of {matched.height} matched rows"

        # Null pattern must match exactly.
        null_diff = int((r_series.is_null() != py_series.is_null()).sum() or 0)
        if null_diff:
            mismatches.append(
                f"{label}: column '{col}' null pattern differs on {null_diff} {of_rows} "
                f"(R nulls={r_series.null_count()}, Py nulls={py_series.null_count()}; {dtypes})"
            )
            continue

        if isinstance(r_series.dtype, pl.Duration) and isinstance(py_series.dtype, pl.Duration):
            diff = r_series.dt.total_microseconds() - py_series.dt.total_microseconds()
            bad = diff.abs() > tolerance_us
            n_bad = int(bad.sum() or 0)
            if n_bad:
                mismatches.append(
                    f"{label}: column '{col}' differs by more than {tolerance_us // 60_000_000} min "
                    f"on {n_bad} {of_rows} "
                    f"({_diff_range_minutes(diff.filter(bad))}; {dtypes})"
                )
        elif isinstance(r_series.dtype, pl.Datetime) and isinstance(py_series.dtype, pl.Datetime):
            # R writes POSIXct as UTC; Python uses naive datetimes.  Strip
            # timezone before comparing.
            r_naive = r_series.dt.replace_time_zone(None) if r_series.dtype.time_zone else r_series
            py_naive = (
                py_series.dt.replace_time_zone(None) if py_series.dtype.time_zone else py_series
            )
            if not r_naive.equals(py_naive):
                neq_mask = (r_naive != py_naive).fill_null(False)
                n_bad = int(neq_mask.sum() or 0)
                if n_bad:
                    diff = (
                        r_naive.cast(pl.Datetime("us")) - py_naive.cast(pl.Datetime("us"))
                    ).dt.total_microseconds()
                    mismatches.append(
                        f"{label}: column '{col}' Datetime differs on {n_bad} {of_rows} "
                        f"({_diff_range_minutes(diff.filter(neq_mask))}; {dtypes})"
                    )
        else:
            # Non-duration value column (e.g. cross-level id): exact match.
            both_null = r_series.is_null() & py_series.is_null()
            eq = (r_series == py_series).fill_null(False) | both_null
            n_bad = int((~eq).sum() or 0)
            if n_bad:
                mismatches.append(
                    f"{label}: column '{col}' differs on {n_bad} {of_rows} ({dtypes})"
                )

    return mismatches


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _load_r_metadata(cache_dir: Path) -> dict[str, Any] | None:
    meta_path = cache_dir / "_metadata.json"
    if not meta_path.exists():
        return None
    with open(meta_path) as f:
        data: dict[str, Any] = json.load(f)
    return data


@pytest.mark.comparison
@pytest.mark.parametrize("source_name,id_var", _ORIGIN_PARAMS, ids=_ORIGIN_IDS)
def test_id_origin_matches_r(
    source_name: str,
    id_var: str,
    ensure_id_tables_r_references_for_source: Callable[[str], Path | None],
    import_source_for_comparison: Callable[[str], Path | None],
) -> None:
    """Compare Python ``adapter.compute_origin(env, id_var)`` against R ``id_origin``."""
    r_dir = ensure_id_tables_r_references_for_source(source_name)
    if r_dir is None:
        pytest.skip(f"R id-tables generation failed/skipped for {source_name}")
    assert r_dir is not None  # narrow type for mypy

    r_meta = _load_r_metadata(r_dir)
    if r_meta is None:
        pytest.skip(f"No R id-tables metadata for {source_name}")
    assert r_meta is not None  # narrow type for mypy

    origin_meta = r_meta.get("id_origin", {}).get(id_var)
    if origin_meta is None or not origin_meta.get("file"):
        pytest.skip(f"R produced no id_origin for {source_name}/{id_var}")

    r_df = pl.read_parquet(r_dir / origin_meta["file"])

    # R returns [id_var, <start_col_name>]; the second column carries the
    # origin timestamp (as Float64 minutes after .dt_to_min in the script).
    r_value_cols = [c for c in r_df.columns if c != id_var]

    # Load Python
    py_data_dir = import_source_for_comparison(source_name)
    if py_data_dir is None:
        pytest.skip(f"No raw data for {source_name}")

    env = attach_src(source_name, data_dir=py_data_dir)
    adapter = get_adapter(source_name, env.config)
    # Only the exception type, raised outside ``except`` (no chained traceback):
    # exception text can quote data values.
    err: Exception | None = None
    try:
        py_df = adapter.compute_origin(env, id_var)
    except Exception as e:  # noqa: BLE001 — surface as a clean failure
        err = e
    if err is not None:
        pytest.fail(
            f"Python compute_origin failed for {source_name}/{id_var}: "
            f"{type(err).__name__} (message not shown: it can quote data values)"
        )

    # Python uses '__origin__'; rename to the R start-column name so the
    # comparator can line them up.
    if "__origin__" in py_df.columns and r_value_cols:
        py_df = py_df.rename({"__origin__": r_value_cols[0]})

    # R's id_orig_helper.*_env doesn't always dedupe -- e.g. a subject_id
    # branch may return one row per row of an operations table (with
    # start hardcoded to 0). Python's compute_origin uses .unique() per id.
    # Dedupe both sides so we compare on the per-id semantic content (the
    # value-per-id) rather than R's raw row layout.
    if id_var in r_df.columns:
        r_df = r_df.unique(subset=[id_var], keep="first")
    if id_var in py_df.columns:
        py_df = py_df.unique(subset=[id_var], keep="first")

    # Hook for future per-source origin-frame conversion. No-op today.
    py_df = _normalize_python_origin(py_df, id_var, env, adapter)

    mismatches = _compare_id_table(
        r_df,
        py_df,
        id_cols=[id_var],
        value_cols=r_value_cols,
        label=f"id_origin({source_name}/{id_var})",
        tolerance_us=_tolerance_us(source_name),
    )
    if mismatches:
        details = "\n  - ".join(mismatches[:10])
        pytest.fail(
            f"id_origin mismatch for {source_name}/{id_var}\n  - {details}\n"
            f"R={r_df.height} rows, Py={py_df.height} rows"
        )


@pytest.mark.comparison
@pytest.mark.parametrize("source_name", _WINDOWS_PARAMS, ids=_WINDOWS_IDS)
def test_id_windows_matches_r(
    source_name: str,
    ensure_id_tables_r_references_for_source: Callable[[str], Path | None],
    import_source_for_comparison: Callable[[str], Path | None],
) -> None:
    """Compare Python ``id_windows(env)`` against R ``id_windows(src)``.

    Compared on the *most-granular* (innermost) id only -- R returns a
    single union-of-levels table per source, so a single test per source
    is the right granularity.
    """
    levels = _id_levels(source_name)
    if not levels:
        pytest.skip(f"No id_cfg levels for {source_name}")

    innermost = levels[0]
    id_var = innermost.id

    r_dir = ensure_id_tables_r_references_for_source(source_name)
    if r_dir is None:
        pytest.skip(f"R id-tables generation failed/skipped for {source_name}")
    assert r_dir is not None  # narrow type for mypy

    r_meta = _load_r_metadata(r_dir)
    if r_meta is None:
        pytest.skip(f"No R id-tables metadata for {source_name}")
    assert r_meta is not None  # narrow type for mypy

    win_meta = r_meta.get("id_windows")
    if win_meta is None or not win_meta.get("file"):
        pytest.skip(f"R produced no id_windows for {source_name}")
    assert win_meta is not None  # narrow type for mypy

    r_df = pl.read_parquet(r_dir / win_meta["file"])

    py_data_dir = import_source_for_comparison(source_name)
    if py_data_dir is None:
        pytest.skip(f"No raw data for {source_name}")

    env = attach_src(source_name, data_dir=py_data_dir)
    err: Exception | None = None  # see test_id_origin_matches_r
    try:
        py_df = id_windows(env)
    except Exception as e:  # noqa: BLE001
        err = e
    if err is not None:
        pytest.fail(
            f"Python id_windows failed for {source_name}: {type(err).__name__} (message not shown: it can quote data values)"
        )

    # Re-express Python's windows in R's reference frame: subtract
    # ``<anchor>_start`` from every time column so the anchor id's
    # ``_start`` becomes 0 everywhere (matching R's id_win_helper.*_env
    # convention).  The anchor id is source-specific: most helpers pick
    # ``ids[1L]`` (most-granular) but aumc uses ``ids[2L]`` (patientid).
    # Detect dynamically by finding R's uniformly-zero ``_start`` column.
    candidate_ids = [lvl.id for lvl in levels]
    anchor_id = _detect_r_anchor_id(r_df, candidate_ids) or id_var
    py_df = _normalize_python_windows(py_df, anchor_id)

    # Value columns are the duration windows (*_start / *_end).  Non-innermost
    # id columns (e.g. hadm_id, subject_id) are not treated as values here --
    # they are integer ids whose mapping to id_var is implicitly checked by
    # the join in _compare_id_table (any mismatched mapping shows up as a row
    # appearing only in R or only in Py).
    value_cols = [c for c in r_df.columns if c.endswith("_start") or c.endswith("_end")]
    # Also include any non-id, non-duration scalar columns the R helper
    # surfaces (e.g. hadm_id when comparing on op_id).  We only treat columns
    # that exist on BOTH sides as values.
    extra_id_cols = [
        c
        for c in r_df.columns
        if c != id_var and not c.endswith("_start") and not c.endswith("_end")
    ]
    value_cols = value_cols + [c for c in extra_id_cols if c in py_df.columns]

    mismatches = _compare_id_table(
        r_df,
        py_df,
        id_cols=[id_var],
        value_cols=value_cols,
        label=f"id_windows({source_name})",
        tolerance_us=_tolerance_us(source_name),
    )
    if mismatches:
        details = "\n  - ".join(mismatches[:10])
        pytest.fail(
            f"id_windows mismatch for {source_name}\n  - {details}\n"
            f"R={r_df.height} rows, Py={py_df.height} rows"
        )
