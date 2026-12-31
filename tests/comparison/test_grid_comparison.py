"""Compare Python and R stay windows, merged concepts and stay-bounded grids.

The R references use ``stay_windows``, ``load_concepts(..., merge_data = TRUE)``
and a ``map_to_grid`` helper that follows
``merge(expand(stay_windows), load_concepts(c))`` for clipped ``extract_ts``.

Requires the R reference conda env (``PRICU_RICU_ENV``) and ``PRICU_TEST_DATA``::

    PRICU_TEST_DATA=... pytest -m comparison tests/comparison/test_grid_comparison.py

PYTEST_DONT_REWRITE: pytest's assertion rewriting is off in this module, so a
failing assert reports only aggregates to logs and JUnit reports.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any, TypeVar

import polars as pl
import pytest

from pricu.config.loader import load_concept_dict
from pricu.core.tables import TsTable
from pricu.data.cohort import extract_ts, stay_windows
from pricu.data.concepts import _ITEM_LOADERS, load_concepts
from pricu.data.env import attach_src
from tests.import_support import r_data_root

from . import lane_record
from .compare_utils import GRID_AGREEMENT, GridAgreement, compare_dataframes, prepare_r_df
from .conftest import (
    _AVAILABLE,
    _RICU_ENV_NAME,
    _TEST_CACHE_DIR,
    _TEST_DATA_DIR,
    bind_lane,
    comparison_n_workers,
    lane_items,
    note_cache,
    note_r_output,
    probed,
    run_reference_batch,
)
from .r_commands import override_hash, rscript_command

_GRID_SCRIPT = Path(__file__).parent / "r_scripts" / "generate_grid_reference.R"

# Use the same concepts as the R script's MERGED_CONCEPTS for the unclipped merge.
_MERGED_CONCEPTS = ["hr", "map", "glu"]
_INTERVAL_H = 1.0  # merged + stay_windows comparisons run at 1h

# Recurrent and grid-heavy concepts are compared here rather than standalone in
# test_extensive_comparison. The map_to_grid grid is bounded to the stay, so row
# counts must match R exactly. Core time-series concepts cover the simple case too.
_CORE_DYNAMIC = [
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
    "plt",
    "wbc",
    "spo2",
]
_GRID_HEAVY = ["sofa", "sofa4", "pf_ratio", "urine24"]
_CLIPPED_CONCEPTS = _CORE_DYNAMIC + _GRID_HEAVY
# Concepts to test at the additional 30-minute interval.
_CLIPPED_30MIN = ["hr", "map", "sofa"]
_INTERVAL_30MIN = 0.5

# Match mv_dynamic and mv_static in generate_grid_reference.R. Merge vitals,
# labs and a recurrent concept onto one stay grid and load static data separately.
_MV_DYNAMIC = ["hr", "map", "glu", "lact", "crea", "sofa"]
_MV_STATIC = ["age", "sex"]

# Override the allowed fraction of grid rows with null mismatches by source and concept.
_CLIPPED_NULL_RTOL: dict[tuple[str, str], float] = {}
_CLIPPED_NULL_DEFAULT = 0.02

# Override the 0.1% value tolerance for jointly populated cells by source and concept.
_CLIPPED_VALUE_RTOL: dict[tuple[str, str], float] = {}
_CLIPPED_VALUE_DEFAULT = 0.001

# Set per-source timeouts for background grid generation, which resolves
# recursive concepts such as sofa across the source.
_GRID_R_TIMEOUT = 7200
_GRID_R_TIMEOUT_OVERRIDES = {"hirid": 28800, "miiv": 10800, "eicu": 10800}

pytestmark = pytest.mark.comparison

# The R script omits failed concepts from metadata and prints
# ``clipped__<concept> ERROR: <message>``. Collect these lines by source and
# interval during the session so a skipped reference reports R's reason.
_CLIPPED_ERROR_MAX_CHARS = 200
_R_CLIPPED_ERRORS: dict[tuple[str, float], dict[str, str]] = {}
_R_GRID_TIMED_OUT: set[tuple[str, float]] = set()


def _parse_clipped_errors(stdout: str | None) -> dict[str, str]:
    """``{concept: message}`` from the R grid script's per-concept error lines.

    Messages only (truncated); the script prints no data values.
    """
    errors: dict[str, str] = {}
    for line in (stdout or "").splitlines():
        head, sep, message = line.strip().partition(" ERROR: ")
        if sep and head.startswith("clipped__") and " " not in head:
            errors[head.removeprefix("clipped__")] = message.strip()[:_CLIPPED_ERROR_MAX_CHARS]
    return errors


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return content if isinstance(content, dict) else {}


def _grid_cache_key(source: str) -> str:
    """Key of the grids: the R script that makes them and the source's override files."""
    script = hashlib.sha256(_GRID_SCRIPT.read_bytes()).hexdigest()[:16]
    extra = override_hash(source)
    return f"{script}-{extra}" if extra else script


def _has_ref(src_dir: Path, meta: dict[str, Any], key: str) -> bool:
    file = (meta.get(key) or {}).get("file")
    return file is not None and (src_dir / file).is_file()


def _no_clipped_reason(source: str, concept: str, interval_h: float) -> str:
    """Skip reason for a requested clipped concept that has no R reference."""
    reason = f"R produced no clipped grid for {source}/{concept} @ {interval_h}h"
    if (source, interval_h) in _R_GRID_TIMED_OUT:
        return f"{reason} (R grid script timed out)"
    errors = _R_CLIPPED_ERRORS.get((source, interval_h))
    if errors is None:
        return f"{reason} (R grid script not run this session)"
    if concept in errors:
        return f"{reason}; R error: {errors[concept]}"
    return f"{reason} (no R error reported)"


def _clipped_concepts_for(interval_h: float) -> list[str]:
    # To sweep other concepts, override the fixed grid-concept list via
    # PRICU_GRID_CONCEPTS (comma-separated). Applies at the 1h interval only.
    override = os.environ.get("PRICU_GRID_CONCEPTS")
    if override and interval_h == _INTERVAL_H:
        return [c.strip() for c in override.split(",") if c.strip()]
    return _CLIPPED_CONCEPTS if interval_h == _INTERVAL_H else _CLIPPED_30MIN


_T = TypeVar("_T")


def _call_or_fail(what: str, call: Callable[[], _T]) -> _T:
    """Run a Python-side call and fail on error because an R reference exists.

    Report only the exception type. Fail outside the ``except`` block to
    keep potentially sensitive exception text out of the report.
    """
    err: str | None = None
    try:
        return call()
    except Exception as exc:
        err = type(exc).__name__
    raise pytest.fail.Exception(
        f"{what} raised {err} (message not shown: it can quote data values)", pytrace=False
    )


def _defined_for_source(concept: str, source_name: str) -> bool:
    """Return whether ``_load_concept`` can select items for *concept*.

    A recursive concept needs a loadable sub-concept. Other concepts need
    an item of a supported class for the source. ``test_skip_vs_fail.py``
    checks these rules against the loader with the bundled dictionary.
    """
    cfg = load_concept_dict().get(concept)
    if cfg is None:
        return False
    if cfg.is_recursive:
        return any(_defined_for_source(sub, source_name) for sub in cfg.concepts or [])
    return any(it.class_ in _ITEM_LOADERS for it in lane_items(cfg, source_name))


def _has_values(df: pl.DataFrame, concept: str) -> bool:
    """True if the grid holds at least one non-missing value for *concept*."""
    if concept not in df.columns:
        return False
    col = df[concept]
    if col.dtype.is_float():
        col = col.fill_nan(None)
    return col.null_count() < col.len()


def _skip_if_undefined(r_df: pl.DataFrame, concept: str, source_name: str) -> None:
    """Skip an undefined pricu concept if R has no values for it.

    Any R value indicates a dictionary mismatch and fails the test.
    Messages omit values.
    """
    if _defined_for_source(concept, source_name):
        return
    if _has_values(r_df, concept):
        pytest.fail(f"{source_name}/{concept}: R has values but pricu defines no items")
    pytest.skip(f"'{concept}' is not defined for {source_name}; R's grid has no values for it")


def _minutes_to_duration(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Convert R difftime-as-minutes columns back to Duration('us')."""
    exprs = [
        (pl.col(c) * 60_000_000).cast(pl.Int64).cast(pl.Duration("us")).alias(c)
        for c in cols
        if c in df.columns and (df[c].dtype.is_float() or df[c].dtype.is_integer())
    ]
    return df.with_columns(exprs) if exprs else df


def _as_list(v: object) -> list[str]:
    """R metadata id_var may be a scalar or a list."""
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    return []


def _assert_clipped_match(
    r_df: pl.DataFrame,
    py_df: pl.DataFrame,
    *,
    concept: str,
    id_vars: list[str],
    index_var: object,
    source: str,
    interval_h: float,
    null_tol: float,
    value_tol: float = 0.001,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    test: str = "clipped",
) -> None:
    """Assert a stay-bounded grid matches R with one row per ``(id, index)``.

    1. Row counts must match exactly, since the grid is bounded to the stay
       windows, which match R.
    2. Values in cells both sides fill must agree. Only a small count of
       carry-forward tie-breaks is tolerated.
    3. Null patterns must agree within ``null_tol``. R's ``fill_gaps`` and
       ``slide(max)`` can carry values forward into more or fewer grid cells
       than pricu.

    Fail if only one side has the concept column or values. Skip if neither has them,
    since then no values were compared.
    Messages report only counts, column names and dtypes, never row values.
    Record counts in ``GRID_AGREEMENT`` before the assertions so failed
    comparisons also appear in the console report.
    """
    where = f"{source}/{concept} @ {interval_h}h"
    r_rows, py_rows = r_df.height, py_df.height
    assert r_rows == py_rows, f"{where}: row count R={r_rows} Py={py_rows}"
    in_r, in_py = concept in r_df.columns, concept in py_df.columns
    if not (in_r or in_py):
        pytest.skip(f"{where}: no '{concept}' column in either grid ({r_rows} rows)")
    assert in_r and in_py, (
        f"{where}: '{concept}' column only in {'R' if in_r else 'Py'} "
        f"(R columns {r_df.columns}, Py columns {py_df.columns})"
    )
    wanted = [*id_vars, index_var]
    keys = [k for k in wanted if isinstance(k, str) and k in r_df.columns and k in py_df.columns]
    assert id_vars and keys == wanted, (
        f"{where}: grid keys {wanted} not all present on both sides "
        f"(R columns {r_df.columns}, Py columns {py_df.columns})"
    )
    # Require unique keys so the join pairs grid rows one to one.
    r_dup, py_dup = r_rows - r_df.n_unique(subset=keys), py_rows - py_df.n_unique(subset=keys)
    assert r_dup == 0 and py_dup == 0, (
        f"{where}: {keys} not unique (surplus rows: R {r_dup}, Py {py_dup})"
    )
    j = r_df.select([*keys, pl.col(concept).alias("_r")]).join(
        py_df.select([*keys, pl.col(concept).alias("_py")]),
        on=keys,
        how="full",
        coalesce=True,
    )
    n = j.height

    overlap = j.filter(pl.col("_r").is_not_null() & pl.col("_py").is_not_null())
    n_overlap = overlap.height
    bad = 0
    if n_overlap:
        # Numeric concepts compare within tolerance; boolean / categorical
        # concepts (e.g. ventilation flags) compare by equality.
        if j.schema["_r"].is_numeric() and j.schema["_py"].is_numeric():
            mismatch = (pl.col("_r") - pl.col("_py")).abs() > (atol + rtol * pl.col("_r").abs())
        else:
            mismatch = pl.col("_r") != pl.col("_py")
        bad = overlap.filter(mismatch).height
    null_dis = j.filter(pl.col("_r").is_null() != pl.col("_py").is_null()).height
    GRID_AGREEMENT.append(
        GridAgreement(
            test=test,
            source=source,
            concept=concept,
            interval_h=interval_h,
            cells=n,
            overlap=n_overlap,
            value_disagree=bad,
            null_disagree=null_dis,
            value_tol=value_tol,
            null_tol=null_tol,
        )
    )

    if n_overlap:
        assert bad <= max(8, int(n_overlap * value_tol)), (
            f"{where}: {bad}/{n_overlap} value disagreements on the overlap "
            f"({bad / n_overlap:.2%} > tol {value_tol:.1%}, rtol={rtol}; "
            f"R dtype {j.schema['_r']}, Py dtype {j.schema['_py']})"
        )

    assert null_dis <= max(8, int(n * null_tol)), (
        f"{where}: null pattern differs on "
        f"{null_dis}/{n} cells ({null_dis / n:.1%}) > tol {null_tol:.0%} "
        f"(rows match exactly, values match on overlap)"
    )
    if n and not n_overlap:
        assert not null_dis, (
            f"{where}: no cell has a value on both sides, {null_dis}/{n} cells on one side only"
        )
        pytest.skip(f"{where}: no cell has a value on either side ({n} cells), nothing compared")


@pytest.fixture(scope="session")
def grid_r_reference(
    conda_bin: str,
    r_available: bool,  # noqa: ARG001 — ensures the R env is checked first
) -> Callable[[str, float], Path | None]:
    """Factory: generate R grid references for a (source, interval) (cached)."""
    from tests.comparison.lock_utils import file_lock

    out_dir = _TEST_CACHE_DIR / "grid_references"
    out_dir.mkdir(parents=True, exist_ok=True)
    r_import_dir = _TEST_CACHE_DIR / "r_import"
    r_import_dir.mkdir(parents=True, exist_ok=True)
    done: dict[tuple[str, float], Path | None] = {}

    def _gen(source: str, interval_h: float = _INTERVAL_H) -> Path | None:
        key = (source, interval_h)
        if key in done:
            return done[key]
        src_dir = out_dir / source / f"{interval_h:g}h"
        meta = src_dir / "_grid_metadata.json"
        failed = src_dir / "_grid_errors.json"  # concepts that R cannot compute
        lock = _TEST_CACHE_DIR / ".locks" / f"grid_{source}_{interval_h:g}h.lock"
        timeout = int(
            os.environ.get(
                "PRICU_GRID_R_TIMEOUT",
                _GRID_R_TIMEOUT_OVERRIDES.get(source, _GRID_R_TIMEOUT),
            )
        )
        with file_lock(lock):
            bind_lane(source)  # before anything in the cache changes
            digest = _grid_cache_key(source)
            stamp = src_dir / "_override_hash"
            built_with = stamp.read_text().strip() if stamp.exists() else ""
            stale = meta.exists() and built_with != digest
            if not lane_record.readonly():  # read-only runs keep the cache as it is
                if stale:
                    stamp.unlink(missing_ok=True)  # first, in case the run is killed
                    meta.unlink()
                if not meta.exists():
                    failed.unlink(missing_ok=True)
            regen = stale or not meta.exists()
            if not regen and interval_h == _INTERVAL_H:
                # Fill missing multivariate references. The R script skips cached grids.
                regen = (
                    not (src_dir / "mv_dyn.parquet").exists()
                    or not (src_dir / "mv_sta.parquet").exists()
                )
            if not regen:
                # A requested concept that R has not tried yet, or a lost file, would
                # otherwise skip silently. The R script only computes the missing ones.
                have, errors = _read_json_dict(meta), _read_json_dict(failed)
                keys = [k for k in ("stay_windows", "merged") if k in have]
                keys += [
                    f"clipped__{c}" for c in _clipped_concepts_for(interval_h) if c not in errors
                ]
                regen = any(not _has_ref(src_dir, have, k) for k in keys)
            if regen:
                assert _TEST_DATA_DIR is not None
                # A miss fails here under PRICU_R_REFERENCES_READONLY=1.
                note_cache(source, "grid", f"{interval_h:g}h", digest, False)
                cmd = rscript_command(
                    conda_bin,
                    _RICU_ENV_NAME,
                    _GRID_SCRIPT,
                    source,
                    [
                        str(r_data_root(_TEST_DATA_DIR, source, _TEST_CACHE_DIR)),
                        source,
                        str(out_dir.resolve()),
                        str(interval_h),
                        str(r_import_dir.resolve()),
                        *_clipped_concepts_for(interval_h),
                    ],
                )
                try:
                    r = run_reference_batch(cmd, src_dir, timeout, meta.name)
                    note_r_output(source, r)
                    if r.returncode != 0:
                        print(r.stderr[-2000:])
                    errors = _parse_clipped_errors(r.stdout)
                    _R_CLIPPED_ERRORS[key] = errors
                    if r.returncode == 0:
                        stamp.write_text(digest)
                        have, notes = _read_json_dict(meta), _read_json_dict(failed) | errors
                        for c in [c for c in notes if _has_ref(src_dir, have, f"clipped__{c}")]:
                            del notes[c]
                        failed.write_text(json.dumps(notes))
                    if errors:
                        print(
                            f"R grid reference: {len(errors)} clipped concept(s) failed "
                            f"for {source} @ {interval_h}h: {', '.join(sorted(errors))}"
                        )
                except subprocess.TimeoutExpired:
                    _R_GRID_TIMED_OUT.add(key)
                    print(f"R grid reference generation timed out for {source} @ {interval_h}h")
            else:
                note_cache(source, "grid", f"{interval_h:g}h", digest, True)
                if failed.exists():
                    _R_CLIPPED_ERRORS[key] = _read_json_dict(failed)
            done[key] = src_dir if meta.exists() else None
        return done[key]

    return probed(conda_bin, _gen)


def _load_grid_ref(src_dir: Path, key: str) -> tuple[pl.DataFrame, dict] | None:
    meta_path = src_dir / "_grid_metadata.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    if not isinstance(meta, dict) or key not in meta or meta[key].get("file") is None:
        return None
    parquet = src_dir / meta[key]["file"]
    if not parquet.exists():
        return None
    return pl.read_parquet(parquet), meta[key]


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_stay_windows_matches_r(
    source_name: str,
    grid_r_reference: Callable[[str, float], Path | None],
    import_source_for_comparison: Callable[[str], Path | None],
) -> None:
    """Python stay_windows matches R ricu::stay_windows (icustay level)."""
    src_dir = grid_r_reference(source_name, _INTERVAL_H)
    if src_dir is None:
        pytest.skip(f"R grid reference generation failed for {source_name}")
        return  # unreachable, helps mypy
    ref = _load_grid_ref(src_dir, "stay_windows")
    if ref is None:
        pytest.skip(f"R produced no stay_windows for {source_name}")
        return  # unreachable, helps mypy
    r_df, r_meta = ref
    r_df = _minutes_to_duration(r_df, ["start", "end"])

    data_dir = import_source_for_comparison(source_name)
    if data_dir is None:
        pytest.skip(f"No raw data for {source_name}")
    env = attach_src(source_name, data_dir=data_dir)
    py = _call_or_fail(
        f"stay_windows(icustay) for {source_name}",
        lambda: stay_windows(env, id_type="icustay", interval=timedelta(hours=1)),
    )

    result = compare_dataframes(
        r_df,
        py.df,
        concept="stay_windows",
        source=source_name,
        interval_hours=_INTERVAL_H,
        rtol=1e-4,
        atol=1e-4,
        key_vars=_as_list(r_meta.get("id_var")) or None,
        row_count_rtol=0.01,
    )
    assert result.match, result.summary()


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_merged_load_concepts_matches_r(
    source_name: str,
    grid_r_reference: Callable[[str, float], Path | None],
    import_source_for_comparison: Callable[[str], Path | None],
) -> None:
    """Python load_concepts(merge=True) matches R load_concepts(merge_data=TRUE)."""
    src_dir = grid_r_reference(source_name, _INTERVAL_H)
    if src_dir is None:
        pytest.skip(f"R grid reference generation failed for {source_name}")
        return  # unreachable, helps mypy
    ref = _load_grid_ref(src_dir, "merged")
    if ref is None:
        pytest.skip(f"R produced no merged table for {source_name}")
        return  # unreachable, helps mypy
    r_df, r_meta = ref
    r_df = prepare_r_df(r_df, r_meta)

    data_dir = import_source_for_comparison(source_name)
    if data_dir is None:
        pytest.skip(f"No raw data for {source_name}")
    env = attach_src(source_name, data_dir=data_dir)

    wide = load_concepts(
        _MERGED_CONCEPTS, env, interval=timedelta(hours=1), n_workers=comparison_n_workers()
    )
    assert not isinstance(wide, dict), "merge=True must return one table"
    py_df = wide.df

    # Align the index column name to R's so the join key matches.
    r_index = r_meta.get("index_var")
    if (
        isinstance(r_index, str)
        and hasattr(wide, "index_var")
        and wide.index_var != r_index
        and wide.index_var in py_df.columns
    ):
        py_df = py_df.rename({wide.index_var: r_index})

    key_vars = [k for k in (*_as_list(r_meta.get("id_var")), r_index) if isinstance(k, str)]
    min_rows = min(r_df.height, py_df.height) or py_df.height
    result = compare_dataframes(
        r_df,
        py_df,
        concept="merged",
        source=source_name,
        interval_hours=_INTERVAL_H,
        rtol=1e-4,
        atol=1e-4,
        key_vars=key_vars or None,
        row_count_rtol=0.02,
        max_diff_count=max(1, int(min_rows * 0.002)),
    )
    assert result.match, result.summary()


_CLIPPED_PARAMS = [
    pytest.param(s, c, _INTERVAL_H, id=f"{s}-{c}-1h")
    for s in _AVAILABLE
    for c in _clipped_concepts_for(_INTERVAL_H)  # honours PRICU_GRID_CONCEPTS
] + [
    pytest.param(s, c, _INTERVAL_30MIN, id=f"{s}-{c}-30min")
    for s in _AVAILABLE
    for c in _CLIPPED_30MIN
]


def _py_clipped_grid(
    source_name: str,
    concept: str,
    interval_h: float,
    import_source_for_comparison: Callable[[str], Path | None],
    no_data_reason: str | None = None,
) -> TsTable:
    """pricu's window-clipped grid of *concept* (dynamic part); an error fails the test.

    Without the source's data the test is skipped, with *no_data_reason* if given.
    """
    data_dir = import_source_for_comparison(source_name)
    if data_dir is None:
        pytest.skip(no_data_reason or f"No raw data for {source_name}")
    env = attach_src(source_name, data_dir=data_dir)
    dyn, _sta = _call_or_fail(
        f"extract_ts({concept}) for {source_name}",
        lambda: extract_ts(
            [concept],
            env,
            id_type="icustay",
            interval=timedelta(hours=interval_h),
            clip=True,
            # Disable the six-month cap to match R's uncapped expand().
            # test_cohort.py covers truncation at the cap.
            max_grid_span=None,
            n_workers=comparison_n_workers(),
        ),
    )
    return dyn


@pytest.mark.parametrize("source_name,concept,interval_h", _CLIPPED_PARAMS)
def test_clipped_grid_matches_r(
    source_name: str,
    concept: str,
    interval_h: float,
    grid_r_reference: Callable[[str, float], Path | None],
    import_source_for_comparison: Callable[[str], Path | None],
) -> None:
    """Compare Python ``extract_ts(clip=True)`` with R ``map_to_grid``.

    Require exact row counts on the stay-bounded grid and compare values
    where both sides fill a cell. Allow null-pattern differences within
    ``_CLIPPED_NULL_RTOL`` because R's ``fill_gaps`` and ``slide(max)`` can
    carry values across different cells.
    """
    src_dir = grid_r_reference(source_name, interval_h)
    if src_dir is None:
        pytest.skip(f"R grid reference generation failed for {source_name} @ {interval_h}h")
        return  # unreachable, helps mypy
    ref = _load_grid_ref(src_dir, f"clipped__{concept}")
    if ref is None:
        reason = _no_clipped_reason(source_name, concept, interval_h)
        if (source_name, interval_h) in _R_GRID_TIMED_OUT or (
            source_name,
            interval_h,
        ) not in _R_CLIPPED_ERRORS:
            pytest.skip(reason)
        if not _defined_for_source(concept, source_name):
            # Neither side defines items for the concept here, and pricu raises
            # for a concept it cannot load at all, as documented.
            pytest.skip(f"'{concept}' is not defined for {source_name}; {reason}")
        # If R returns no grid, require that pricu also has no values for the concept.
        dyn = _py_clipped_grid(
            source_name, concept, interval_h, import_source_for_comparison, reason
        )
        if _has_values(dyn.df, concept):
            pytest.fail(
                f"ricu produced no grid for {source_name}/{concept} @ {interval_h}h, "
                "but pricu's grid has values"
            )
        pytest.skip(
            f"no source data for {source_name}/{concept} @ {interval_h}h "
            f"(ricu and pricu both empty); {reason}"
        )
        return  # unreachable, helps mypy
    r_df, r_meta = ref
    r_index = r_meta.get("index_var")
    if isinstance(r_index, str):
        r_df = _minutes_to_duration(r_df, [r_index])

    _skip_if_undefined(r_df, concept, source_name)

    dyn = _py_clipped_grid(source_name, concept, interval_h, import_source_for_comparison)

    py_df = dyn.df
    if isinstance(r_index, str) and dyn.index_var != r_index and dyn.index_var in py_df.columns:
        py_df = py_df.rename({dyn.index_var: r_index})

    # The same null-pattern budget for every concept, unless overridden per source.
    default_tol = _CLIPPED_NULL_DEFAULT
    null_tol = _CLIPPED_NULL_RTOL.get((source_name, concept), default_tol)
    value_tol = _CLIPPED_VALUE_RTOL.get((source_name, concept), _CLIPPED_VALUE_DEFAULT)
    _assert_clipped_match(
        r_df,
        py_df,
        concept=concept,
        id_vars=_as_list(r_meta.get("id_var")),
        index_var=r_index,
        source=source_name,
        interval_h=interval_h,
        null_tol=null_tol,
        value_tol=value_tol,
    )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_multivariate_matches_r(
    source_name: str,
    grid_r_reference: Callable[[str, float], Path | None],
    import_source_for_comparison: Callable[[str], Path | None],
) -> None:
    """Compare end-to-end multivariate ``extract_ts`` against R.

    Unlike :func:`test_clipped_grid_matches_r` (one concept per node), this merges
    all of ``_MV_DYNAMIC`` into one wide table on the stay grid in a single pass.
    The R side follows a ricu-based pipeline: ``load_step(dynamic_vars)`` and then
    ``map_to_grid`` for ``dyn``, with static variables loaded separately for ``sta``.
    Both tables are compared.
    """
    src_dir = grid_r_reference(source_name, _INTERVAL_H)
    if src_dir is None:
        pytest.skip(f"R grid reference generation failed for {source_name}")
        return  # unreachable, helps mypy
    dyn_ref = _load_grid_ref(src_dir, "mv_dyn")
    if dyn_ref is None:
        pytest.skip(f"R produced no mv_dyn for {source_name}")
        return  # unreachable, helps mypy
    r_dyn, dyn_meta = dyn_ref
    r_index = dyn_meta.get("index_var")
    if isinstance(r_index, str):
        r_dyn = _minutes_to_duration(r_dyn, [r_index])

    # Filter undefined concepts from the Python request and require that R
    # return no values for them.
    defined = [c for c in _MV_DYNAMIC if _defined_for_source(c, source_name)]
    for concept in _MV_DYNAMIC:
        assert concept in defined or not _has_values(r_dyn, concept), (
            f"{source_name}/{concept}: R has values but pricu defines no items"
        )
    assert defined, f"{source_name}: no multivariate concept is defined"

    data_dir = import_source_for_comparison(source_name)
    if data_dir is None:
        pytest.skip(f"No raw data for {source_name}")
    env = attach_src(source_name, data_dir=data_dir)
    dyn, sta = _call_or_fail(
        f"extract_ts(multivariate) for {source_name}",
        lambda: extract_ts(
            defined,
            env,
            id_type="icustay",
            interval=timedelta(hours=_INTERVAL_H),
            clip=True,
            max_grid_span=None,
            static=_MV_STATIC,
            n_workers=comparison_n_workers(),
        ),
    )

    # Compare all dynamic variables on one stay grid.
    py_dyn = dyn.df
    if isinstance(r_index, str) and dyn.index_var != r_index and dyn.index_var in py_dyn.columns:
        py_dyn = py_dyn.rename({dyn.index_var: r_index})

    id_vars = _as_list(dyn_meta.get("id_var"))
    shared, compared = [], []
    for concept in defined:
        if concept not in r_dyn.columns and concept not in py_dyn.columns:
            continue  # absent on both sides
        # A column on one side only (e.g. a concept Python dropped) fails below.
        default_null = _CLIPPED_NULL_DEFAULT
        null_tol = _CLIPPED_NULL_RTOL.get((source_name, concept), default_null)
        value_tol = _CLIPPED_VALUE_RTOL.get((source_name, concept), _CLIPPED_VALUE_DEFAULT)
        shared.append(concept)
        try:
            _assert_clipped_match(
                r_dyn,
                py_dyn,
                concept=concept,
                id_vars=id_vars,
                index_var=r_index,
                source=source_name,
                interval_h=_INTERVAL_H,
                null_tol=null_tol,
                value_tol=value_tol,
                test="multivariate",
            )
        except pytest.skip.Exception:
            continue  # no value on either side; the other concepts are still compared
        compared.append(concept)
    assert shared, f"{source_name}: no shared dynamic columns in dyn to compare"

    # Compare static values once per stay.
    sta_ref = _load_grid_ref(src_dir, "mv_sta")
    if sta_ref is None and not compared:
        pytest.skip(f"{source_name}: no cell has a value on either side, nothing compared")
    if sta_ref is not None:
        r_sta, sta_meta = sta_ref
        assert sta.df.height <= py_dyn.height, "static table must not be grid-broadcast"
        res = compare_dataframes(
            r_sta,
            sta.df,
            concept="mv_sta",
            source=source_name,
            interval_hours=_INTERVAL_H,
            rtol=1e-4,
            atol=1e-4,
            key_vars=_as_list(sta_meta.get("id_var")) or None,
            row_count_rtol=0.01,
        )
        assert res.match, res.summary()
