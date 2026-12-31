"""DataFrame comparison utilities for R vs Python reference testing.

Handles normalization (column names, dtypes, sorting) and per-column
comparison with configurable tolerance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from pricu.config.models import ConceptClass, ConceptConfig


def _coerce_join_keys(
    r_df: pl.DataFrame, py_df: pl.DataFrame, key_vars: list[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Cast join key columns to a common type (e.g. R Int32 vs Py Float64)."""
    for k in key_vars:
        if k in r_df.columns and k in py_df.columns:
            r_dtype = r_df[k].dtype
            py_dtype = py_df[k].dtype
            if r_dtype == py_dtype:
                continue
            if r_dtype.is_numeric() and py_dtype.is_numeric():
                # Cast both to Float64 for safe comparison
                r_df = r_df.with_columns(pl.col(k).cast(pl.Float64))
                py_df = py_df.with_columns(pl.col(k).cast(pl.Float64))
            elif r_dtype.is_float() and isinstance(py_dtype, pl.Duration):
                # R difftime stored as Float64 minutes → Duration
                r_df = r_df.with_columns(
                    (pl.col(k) * 60_000_000).cast(pl.Int64).cast(pl.Duration("us")).alias(k)
                )
            elif isinstance(r_dtype, pl.Duration) and py_dtype.is_float():
                py_df = py_df.with_columns(
                    (pl.col(k) * 60_000_000).cast(pl.Int64).cast(pl.Duration("us")).alias(k)
                )
    return r_df, py_df


# How the values of a ComparisonResult were compared (``ComparisonResult.path``).
PATH_NONE = "none"
"""Stopped before any value comparison (no common columns, row counts out of tolerance)."""
PATH_UNIQUE_JOIN = "unique-key join"
"""Keys unique on both sides: inner join on the keys, values compared on matched rows."""
PATH_DUP_GROUPED = "duplicate-key grouped"
"""Duplicate keys, tolerated row-count diff: values compared within each key that has the
same number of rows on both sides (sorted, then positionally); other rows are unmatched."""
PATH_DUP_POSITIONAL = "duplicate-key positional"
"""Duplicate keys, equal row counts: both sides sorted and compared positionally."""
PATH_POSITIONAL = "positional"
"""No key columns: equal row counts required, all common columns compared positionally."""


# How many compared values may be beyond rtol/atol before a concept fails, as a
# fraction of the compared rows (``max_diff_count`` of ``compare_dataframes``).
VALUE_DIFF_PCT = 0.002
"""The budget of every concept, simple or recursive."""
ROW_COUNT_RTOL = 0.01
"""Row-count tolerance of the concept comparison (fraction of ricu's rows)."""


def value_diff_pct(
    source: str,
    concept: str,
    *,
    is_rec: bool,
    overrides: dict[tuple[str, str], float] | None = None,
) -> float:
    """Fraction of compared values allowed beyond rtol/atol for one concept.

    A per-``(source, concept)`` entry in *overrides* wins; otherwise
    ``VALUE_DIFF_PCT``, the same for every concept.
    """
    if overrides and (source, concept) in overrides:
        return overrides[(source, concept)]
    return VALUE_DIFF_PCT


def row_count_rtol(source: str, *, is_rec: bool) -> float:
    """Row-count tolerance of the concept comparison for one concept."""
    return ROW_COUNT_RTOL


def compared_exactly(cfg: ConceptConfig) -> bool:
    """Whether every value and every row of this concept must agree.

    The concepts of class ``integer_cncpt`` hold IDs. A close ID is another patient, so no
    tolerance applies.
    """
    return cfg.primary_class == ConceptClass.INTEGER


@dataclass(frozen=True)
class GridAgreement:
    """Counts of one per-stay grid comparison (no values), for the console report."""

    test: str  # "clipped" (one concept per grid) or "multivariate" (one wide grid)
    source: str
    concept: str
    interval_h: float
    cells: int  # grid cells (rows of the joined grid)
    overlap: int  # cells both sides fill
    value_disagree: int  # overlap cells beyond rtol/atol (or unequal, non-numeric)
    null_disagree: int  # cells filled on one side only
    value_tol: float
    null_tol: float


GRID_AGREEMENT: list[GridAgreement] = []
"""Filled by the grid tests, printed by ``conftest.pytest_terminal_summary``."""


def max_value_diffs(n_rows: int, pct: float) -> int:
    """``max_diff_count`` for *n_rows* compared rows at *pct* (at least 1)."""
    return max(1, int(n_rows * pct))


@dataclass
class ComparisonResult:
    """Result of comparing R and Python DataFrames for one concept.

    ``mismatches`` holds every message, informational notes included.
    ``failures`` holds only the messages that make the comparison fail. Both
    carry counts and difference statistics, never data values.
    """

    concept: str
    source: str
    interval_hours: float
    match: bool
    r_rows: int
    py_rows: int
    mismatches: list[str] = field(default_factory=list)
    row_diff: int | None = None  # abs(r_rows - py_rows) when join-based comparison used
    failures: list[str] = field(default_factory=list)
    path: str = PATH_NONE
    """How values were compared, one of the ``PATH_*`` constants."""
    value_cols: list[str] = field(default_factory=list)
    """Common non-key columns that were compared."""
    n_rows_compared: int = 0
    """Number of R/Py row pairs whose value columns were compared."""
    n_unmatched_r: int = 0
    """R rows without a counterpart: key absent from Py, or (duplicate keys) a key
    group whose size differs between R and Py. On the positional duplicate-key path
    these rows are still compared, positionally, against rows of other keys."""
    n_unmatched_py: int = 0
    """Python rows without a counterpart (see ``n_unmatched_r``)."""
    dup_keys: bool = False
    """Either side has duplicate join keys."""
    cols_only_r: list[str] = field(default_factory=list)
    cols_only_py: list[str] = field(default_factory=list)
    n_diff_exact: dict[str, int] = field(default_factory=dict)
    """Per compared value column: row pairs that differ at all (see ``ColumnDiff``)."""
    n_diff_beyond_tol: dict[str, int] = field(default_factory=dict)
    """Per compared value column: row pairs beyond ``rtol``/``atol`` (see ``ColumnDiff``)."""

    @property
    def n_values_differing(self) -> int:
        """Compared values that differ at all, summed over the value columns."""
        return sum(self.n_diff_exact.values())

    @property
    def n_values_beyond_tol(self) -> int:
        """Compared values beyond ``rtol``/``atol``, summed over the value columns."""
        return sum(self.n_diff_beyond_tol.values())

    def diff_counts(self) -> str:
        """Value-free difference counts, e.g. ``values differing: exact N / beyond tol M``.

        Counts are summed over the compared value columns. A per-column breakdown
        follows when more than one column differs. Empty when no values were
        compared.
        """
        if not self.values_compared:
            return ""
        text = (
            f"values differing: exact {self.n_values_differing:,} / "
            f"beyond tol {self.n_values_beyond_tol:,}"
        )
        differing = [c for c in self.value_cols if self.n_diff_exact.get(c)]
        if len(differing) > 1:
            per_col = ", ".join(
                f"{c} {self.n_diff_exact[c]:,}/{self.n_diff_beyond_tol.get(c, 0):,}"
                for c in differing
            )
            text += f" ({per_col})"
        return text

    @property
    def values_compared(self) -> bool:
        """At least one row pair was compared on at least one value column."""
        return bool(self.value_cols) and self.n_rows_compared > 0

    @property
    def n_unmatched_rows(self) -> int:
        """R plus Python rows without a counterpart."""
        return self.n_unmatched_r + self.n_unmatched_py

    def detail(self) -> str:
        """The first message explaining a failure (a note if there is no failure)."""
        if self.failures:
            return self.failures[0]
        return self.mismatches[0] if self.mismatches else "unknown mismatch"

    def marker(self, *, always: bool = False) -> str:
        """Compact, value-free description of how the values were compared.

        Lists the comparison path and the compared and unmatched row counts.
        Empty for a unique-key join with every row matched and the same columns,
        unless *always* is true.
        """
        plain = (
            self.path == PATH_UNIQUE_JOIN
            and self.n_unmatched_rows == 0
            and self.values_compared
            and not self.cols_only_r
            and not self.cols_only_py
        )
        if plain and not always:
            return ""
        parts = [self.path]
        if self.values_compared:
            parts.append(f"{self.n_rows_compared:,} rows compared")
        elif self.r_rows == 0 and self.py_rows == 0:
            parts.append("both empty")
        else:
            parts.append("no values compared")
        if self.n_unmatched_rows:
            label = (
                "key groups differ (compared across keys)"
                if self.path == PATH_DUP_POSITIONAL
                else "unmatched"
            )
            parts.append(f"{label} R {self.n_unmatched_r:,} / Py {self.n_unmatched_py:,}")
        if self.cols_only_r:
            parts.append(f"cols only in R {self.cols_only_r}")
        if self.cols_only_py:
            parts.append(f"cols only in Py {self.cols_only_py}")
        return "[" + "; ".join(parts) + "]"

    def summary(self) -> str:
        """Human-readable summary string."""
        status = "PASS" if self.match else "FAIL"
        row_info = f"R={self.r_rows} rows, Py={self.py_rows} rows"
        if self.row_diff is not None:
            row_info += f", diff={self.row_diff}"
        counts = self.diff_counts()
        lines = [
            f"{status}: {self.source}/{self.concept} @ {self.interval_hours}h ({row_info}) "
            + (f"{counts} " if counts else "")
            + self.marker(always=True)
        ]
        for m in self.mismatches:
            lines.append(f"  - {m}")
        return "\n".join(lines)


def load_r_reference(
    ref_dir: Path,
    source: str,
    concept: str,
    interval_hours: float,
) -> tuple[pl.DataFrame, dict] | None:
    """Load R reference Parquet and metadata for one concept.

    Returns:
        Tuple of (DataFrame, metadata_dict) or None if not found.
    """
    src_dir = ref_dir / source / f"{interval_hours:g}h"
    meta_path = src_dir / "_metadata.json"
    if not meta_path.exists():
        return None

    with open(meta_path) as f:
        all_meta = json.load(f)

    if concept not in all_meta:
        return None

    meta = all_meta[concept]
    if meta.get("file") is None:
        return None
    parquet_path = src_dir / meta["file"]
    if not parquet_path.exists():
        return None

    df = pl.read_parquet(parquet_path)
    return df, meta


def prepare_r_df(r_df: pl.DataFrame, meta: dict) -> pl.DataFrame:
    """Normalize an R reference DataFrame for comparison.

    - Converts time/duration columns from Float64 minutes to Duration("us").
    - Sorts by [id_var, index_var, dur_var] for deterministic ordering.
    """
    index_var = meta.get("index_var")
    # Aggregation can drop the win_tbl class, leaving index_var as {} in the
    # R export. Treat non-string metadata as missing and detect the time column.
    if not isinstance(index_var, str):
        index_var = None

    # If index_var is missing from metadata, try to detect it from known
    # time column names that exist in the DataFrame.
    if index_var is None:
        for candidate in (
            "index_var",
            "starttime",
            "charttime",
            "chartdate",
            "admittime",
            "intime",
            "nursingchartoffset",
            "drugstartoffset",
        ):
            if candidate in r_df.columns:
                index_var = candidate
                break

    # Convert index_var and dur_var from R's numeric minutes to Duration("us").
    dur_cols = []
    if index_var and index_var in r_df.columns:
        dur_cols.append(index_var)
    if "dur_var" in r_df.columns:
        dur_cols.append("dur_var")

    for col_name in dur_cols:
        col = r_df[col_name]
        if col.dtype.is_float() or col.dtype.is_integer():
            r_df = r_df.with_columns(
                (pl.col(col_name) * 60_000_000)
                .cast(pl.Int64)
                .cast(pl.Duration("us"))
                .alias(col_name)
            )

    # Sort deterministically — include dur_var as tiebreaker for win_tbl
    # concepts where multiple events can share the same (id, time).
    sort_cols = []
    id_var = meta.get("id_var")
    if id_var and id_var in r_df.columns:
        sort_cols.append(id_var)
    if index_var and index_var in r_df.columns:
        sort_cols.append(index_var)
    if "dur_var" in r_df.columns and "dur_var" not in sort_cols:
        sort_cols.append("dur_var")

    if sort_cols:
        r_df = r_df.sort(sort_cols)

    return r_df


def prepare_py_df(
    py_df: pl.DataFrame,
    meta_vars: list[str],
    val_var: str | None,
    concept_name: str,
) -> pl.DataFrame:
    """Normalize a Python result DataFrame for comparison.

    - Renames val_var → concept_name (to match R convention).
    - Sorts by meta_vars.
    """
    # Use the concept name for the value column to match R's convention.
    if val_var and val_var in py_df.columns and val_var != concept_name:
        py_df = py_df.rename({val_var: concept_name})

    if meta_vars:
        sort_cols = [c for c in meta_vars if c in py_df.columns]
        if sort_cols:
            py_df = py_df.sort(sort_cols)

    return py_df


def align_r_names(
    r_df: pl.DataFrame, r_meta: dict, py_table: object, concept_name: str
) -> pl.DataFrame:
    """Rename R's index and duration columns to match the pricu table.

    R references retain ricu's names, such as ``charttime``, ``dur_var``, and
    ``vent_dur``. The public pricu loaders use ``time`` and ``duration``.
    Rename after :func:`prepare_r_df` handles units and sorting.
    :func:`compare_dataframes` reports any remaining column-set mismatch.
    """
    r_idx = r_meta.get("index_var") if isinstance(r_meta.get("index_var"), str) else None
    py_idx = getattr(py_table, "index_var", None)
    if r_idx and isinstance(py_idx, str) and r_idx != py_idx and r_idx in r_df.columns:
        r_df = r_df.rename({r_idx: py_idx})
    py_dur = getattr(py_table, "dur_var", None)
    if isinstance(py_dur, str) and py_dur not in r_df.columns:
        rest = [c for c in r_df.columns if c not in (r_meta.get("id_var"), py_idx, concept_name)]
        if len(rest) != 1 and "dur_var" in rest:
            rest = ["dur_var"]
        if len(rest) == 1:  # R's dur_var / vent_dur
            r_df = r_df.rename({rest[0]: py_dur})
    return r_df


def compare_dataframes(
    r_df: pl.DataFrame,
    py_df: pl.DataFrame,
    concept: str,
    source: str,
    interval_hours: float,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-6,
    key_vars: list[str] | None = None,
    row_count_atol: int = 0,
    row_count_rtol: float = 0.0,
    max_diff_count: int = 0,
    exact: bool = False,
) -> ComparisonResult:
    """Compare R and Python DataFrames column-by-column.

    With *key_vars*, rows are matched on the keys (see :func:`_compare_joined`);
    without, row counts must be equal and all common columns are compared
    positionally. A column on one side only fails, and so does a comparison
    that compares no values, unless both tables are empty or neither has a
    column besides the keys.

    Args:
        r_df: Prepared R reference DataFrame.
        py_df: Prepared Python result DataFrame.
        concept: Concept name (for reporting).
        source: Source name (for reporting).
        interval_hours: Interval in hours (for reporting).
        rtol: Relative tolerance for numeric comparison.
        atol: Absolute tolerance for numeric comparison.
        key_vars: Columns to match rows on (e.g. [id_var, index_var]). When
            provided, rows are matched on these keys, also when row counts differ
            within tolerance.
        row_count_atol: Max allowed absolute row count difference for join fallback.
        row_count_rtol: Max allowed relative row count difference (fraction of R rows)
            for join fallback.
        max_diff_count: Max number of individual value differences allowed per column
            before it counts as a mismatch. Useful for tolerating tie-breaking diffs
            in aggregation (default 0 = exact match required).
        exact: Ignore every tolerance above. A value that differs, a row on one side
            only, a key without exactly one value and a comparison without a key or value
            column fail.

    Returns:
        ComparisonResult with match status, mismatch details and how the values
        were compared (``path``, ``n_rows_compared``, unmatched row counts).
    """
    if exact:
        rtol = atol = row_count_rtol = 0.0
        row_count_atol = max_diff_count = 0
    mismatches: list[str] = []

    # Column set check — compare on common columns
    r_cols = set(r_df.columns)
    py_cols = set(py_df.columns)
    common = sorted(r_cols & py_cols)

    if not common:
        msg = f"No common columns: R={sorted(r_cols)}, Py={sorted(py_cols)}"
        return ComparisonResult(
            concept=concept,
            source=source,
            interval_hours=interval_hours,
            match=False,
            r_rows=r_df.height,
            py_rows=py_df.height,
            mismatches=[msg],
            failures=[msg],
        )

    cols_only_r = sorted(r_cols - py_cols)
    cols_only_py = sorted(py_cols - r_cols)
    if cols_only_r:
        mismatches.append(f"Columns only in R: {cols_only_r}")
    if cols_only_py:
        mismatches.append(f"Columns only in Python: {cols_only_py}")
    column_msgs = list(mismatches)

    # Row count check
    abs_diff = abs(r_df.height - py_df.height)
    rel_diff = abs_diff / max(r_df.height, 1)
    use_keys = key_vars is not None and all(k in common for k in key_vars)

    if r_df.height != py_df.height:
        can_join = use_keys and (abs_diff <= row_count_atol or rel_diff <= row_count_rtol)
        if not can_join:
            msg = f"Row count mismatch: R={r_df.height}, Py={py_df.height}"
            mismatches.append(msg)
            return ComparisonResult(
                concept=concept,
                source=source,
                interval_hours=interval_hours,
                match=False,
                r_rows=r_df.height,
                py_rows=py_df.height,
                mismatches=mismatches,
                failures=[msg, *column_msgs],
                cols_only_r=cols_only_r,
                cols_only_py=cols_only_py,
            )

    # Match on keys when available so a key difference or tie can only affect
    # alignment within the affected keys.
    if use_keys:
        assert key_vars is not None  # narrowed by use_keys
        result = _compare_joined(
            r_df=r_df,
            py_df=py_df,
            common=common,
            key_vars=key_vars,
            concept=concept,
            source=source,
            interval_hours=interval_hours,
            abs_diff=abs_diff,
            rel_diff=rel_diff,
            mismatches=mismatches,
            rtol=rtol,
            atol=atol,
            max_diff_count=max_diff_count,
            cols_only_r=cols_only_r,
            cols_only_py=cols_only_py,
        )
        if exact:
            _require_every_row(result, r_df.select(common), py_df.select(common), key_vars)
        return result

    # Per-column comparison on common columns (no key_vars available).
    # One-sided columns fail this path.
    failures = list(column_msgs)
    if exact:
        failures.append(f"No common ID column to compare by: {key_vars}")
    diffs = [
        _column_diff(
            r_df[col], py_df[col], col, rtol=rtol, atol=atol, max_diff_count=max_diff_count
        )
        for col in common
    ]
    for d in diffs:
        if d.failure:
            mismatches.append(d.failure)
            failures.append(d.failure)

    return ComparisonResult(
        concept=concept,
        source=source,
        interval_hours=interval_hours,
        match=not failures,
        r_rows=r_df.height,
        py_rows=py_df.height,
        mismatches=mismatches,
        failures=failures,
        path=PATH_POSITIONAL,
        value_cols=common,
        n_rows_compared=r_df.height,
        cols_only_r=cols_only_r,
        cols_only_py=cols_only_py,
        n_diff_exact={d.col: d.n_exact for d in diffs},
        n_diff_beyond_tol={d.col: d.n_beyond_tol for d in diffs},
    )


def _require_every_row(
    result: ComparisonResult, r_df: pl.DataFrame, py_df: pl.DataFrame, key_vars: list[str]
) -> None:
    """Fail an exact comparison that left out a row, or where a key has not exactly one value."""
    messages = []
    for side, df in (("R", r_df), ("Py", py_df)):
        if df.select(key_vars).is_duplicated().any():
            messages.append(f"{side}: several rows for one key")
        if any(df.null_count().row(0)):
            messages.append(f"{side}: missing keys or values")
    if result.n_unmatched_rows:
        messages.append(
            f"Rows on one side only: R {result.n_unmatched_r}, Py {result.n_unmatched_py}"
        )
    if not result.value_cols:
        messages.append("No value column besides the keys")
    if messages:
        result.mismatches.extend(messages)
        result.failures.extend(messages)
        result.match = False


def _same_size_key_groups(
    r_sub: pl.DataFrame, py_sub: pl.DataFrame, key_vars: list[str]
) -> tuple[pl.Series, pl.Series]:
    """Row masks for R and Python: the row's key has as many rows on both sides.

    Null keys form a group like any other value. The masks are aligned with the
    rows of *r_sub* and *py_sub*.
    """
    side = "__cmp_is_r__"
    keys = pl.concat(
        [
            r_sub.select(key_vars).with_columns(pl.lit(True).alias(side)),
            py_sub.select(key_vars).with_columns(pl.lit(False).alias(side)),
        ],
        how="vertical_relaxed",
    )
    same = keys.select(
        pl.col(side),
        (pl.col(side).sum().over(key_vars) == (~pl.col(side)).sum().over(key_vars)).alias("same"),
    )
    return same.filter(pl.col(side))["same"], same.filter(~pl.col(side))["same"]


def _compare_joined(
    r_df: pl.DataFrame,
    py_df: pl.DataFrame,
    common: list[str],
    key_vars: list[str],
    concept: str,
    source: str,
    interval_hours: float,
    abs_diff: int,
    rel_diff: float,
    mismatches: list[str],
    rtol: float,
    atol: float,
    max_diff_count: int = 0,
    cols_only_r: list[str] | None = None,
    cols_only_py: list[str] | None = None,
) -> ComparisonResult:
    """Key-based comparison of the value columns (common non-key columns).

    * Keys unique on both sides (``PATH_UNIQUE_JOIN``): inner join on
      *key_vars*; values are compared on the matched rows.
    * Duplicate keys, equal row counts (``PATH_DUP_POSITIONAL``): both sides are
      sorted by keys, then value columns, and compared positionally.
    * Duplicate keys, row counts differ within tolerance (``PATH_DUP_GROUPED``):
      values are compared within each key that has the same number of rows on
      both sides, sorted by the value columns and paired positionally. The
      rows of the other keys (absent on one side, or a different number of
      rows) are unmatched.

    The same value tolerances apply on every path. Unmatched rows and a
    tolerated row-count difference are informational (counted in the result);
    a column on one side only and a comparison that compares no values fail.
    """
    cols_only_r = cols_only_r or []
    cols_only_py = cols_only_py or []
    if abs_diff > 0:
        mismatches.append(
            f"Row count differs: R={r_df.height}, Py={py_df.height} "
            f"(diff={abs_diff}, {rel_diff:.2%}) — comparing matched rows"
        )

    r_sub = r_df.select(common)
    py_sub = py_df.select(common)

    # Coerce join key types (e.g. R Int32 vs Py Float64 for icustay_id)
    r_sub, py_sub = _coerce_join_keys(r_sub, py_sub, key_vars)

    val_cols = [c for c in common if c not in key_vars]
    column_msgs = [m for m in mismatches if m.startswith("Columns only")]
    failures: list[str] = []
    row_diff: int | None = abs_diff

    r_key_count = r_sub.select(key_vars).n_unique()
    py_key_count = py_sub.select(key_vars).n_unique()
    dup_keys = r_key_count < r_sub.height or py_key_count < py_sub.height

    pairs: list[tuple[str, pl.Series, pl.Series]]
    if dup_keys:
        same_r, same_py = _same_size_key_groups(r_sub, py_sub, key_vars)
        n_unmatched_r = r_sub.height - int(same_r.sum())
        n_unmatched_py = py_sub.height - int(same_py.sum())
        # Sort by key columns first, then non-float columns, then floats
        # last — avoids tiny floating-point differences causing different
        # sort orders within duplicate key groups.
        non_key_nonfloat = [c for c in val_cols if not r_sub[c].dtype.is_float()]
        non_key_float = [c for c in val_cols if r_sub[c].dtype.is_float()]
        sort_order = key_vars + non_key_nonfloat + non_key_float
        if abs_diff == 0:
            # With equal row counts, compare the sorted tables by position. Keys are
            # not compared, so key groups whose sizes differ (n_unmatched_*) pair rows
            # with other keys.
            path = PATH_DUP_POSITIONAL
            row_diff = None
            r_cmp = r_sub.sort(sort_order)
            py_cmp = py_sub.sort(sort_order)
        else:
            # When row counts differ within tolerance, keep only key groups
            # with equal sizes so sorted rows align by key.
            path = PATH_DUP_GROUPED
            r_cmp = r_sub.filter(same_r).sort(sort_order)
            py_cmp = py_sub.filter(same_py).sort(sort_order)
            mismatches.append(
                f"Duplicate keys (R: {r_sub.height} rows / {r_key_count} unique keys, "
                f"Py: {py_sub.height} rows / {py_key_count} unique keys): values compared "
                f"within key groups of equal size ({r_cmp.height} rows); "
                f"{n_unmatched_r} R / {n_unmatched_py} Py rows in other key groups unmatched"
            )
        n_compared = r_cmp.height
        pairs = [(c, r_cmp[c], py_cmp[c]) for c in val_cols]
    else:
        path = PATH_UNIQUE_JOIN
        joined = r_sub.join(py_sub, on=key_vars, how="inner", suffix="_py")

        # Safety: joined rows should not exceed min of both sides
        if joined.height > min(r_df.height, py_df.height):
            msg = (
                f"Join produced more rows ({joined.height}) than expected "
                f"(min={min(r_df.height, py_df.height)}) — falling back to failure"
            )
            mismatches.append(msg)
            return ComparisonResult(
                concept=concept,
                source=source,
                interval_hours=interval_hours,
                match=False,
                r_rows=r_df.height,
                py_rows=py_df.height,
                row_diff=abs_diff,
                mismatches=mismatches,
                failures=[msg],
                path=path,
                value_cols=val_cols,
                cols_only_r=cols_only_r,
                cols_only_py=cols_only_py,
            )
        n_compared = joined.height
        n_unmatched_r = r_sub.height - joined.height
        n_unmatched_py = py_sub.height - joined.height
        pairs = [(c, joined[c], joined[f"{c}_py"]) for c in val_cols if f"{c}_py" in joined.columns]

    diffs = [
        _column_diff(r_col, py_col, col, rtol=rtol, atol=atol, max_diff_count=max_diff_count)
        for col, r_col, py_col in pairs
    ]
    for d in diffs:
        if d.failure:
            mismatches.append(d.failure)
            failures.append(d.failure)

    # No PASS without a value comparison: fail when the tables have value
    # columns and rows but no row pair was compared on a common value column.
    has_value_cols = bool(val_cols or cols_only_r or cols_only_py)
    has_rows = r_df.height > 0 or py_df.height > 0
    if has_value_cols and has_rows and (n_compared == 0 or not pairs):
        if not pairs:
            reason = "no common value column"
        elif path == PATH_DUP_GROUPED:
            reason = "no key has the same number of rows in R and Python"
        else:
            reason = f"no row matched on keys {key_vars}"
        msg = (
            f"No values compared: {reason} "
            f"(R: {r_df.height} rows / {r_key_count} keys, "
            f"Py: {py_df.height} rows / {py_key_count} keys)"
        )
        mismatches.append(msg)
        failures.append(msg)
    failures.extend(column_msgs)

    return ComparisonResult(
        concept=concept,
        source=source,
        interval_hours=interval_hours,
        match=not failures,
        r_rows=r_df.height,
        py_rows=py_df.height,
        row_diff=row_diff,
        mismatches=mismatches,
        failures=failures,
        path=path,
        value_cols=[c for c, _, _ in pairs],
        n_rows_compared=n_compared,
        n_unmatched_r=n_unmatched_r,
        n_unmatched_py=n_unmatched_py,
        dup_keys=dup_keys,
        cols_only_r=cols_only_r,
        cols_only_py=cols_only_py,
        n_diff_exact={d.col: d.n_exact for d in diffs},
        n_diff_beyond_tol={d.col: d.n_beyond_tol for d in diffs},
    )


def _compare_column(
    r_col: pl.Series,
    py_col: pl.Series,
    col_name: str,
    *,
    rtol: float,
    atol: float,
    max_diff_count: int = 0,
) -> str | None:
    """Compare two Series. Returns a mismatch message or None if they match.

    When *max_diff_count* > 0, up to that many individual value differences
    are tolerated (useful for tie-breaking diffs in aggregation).
    """
    return _column_diff(
        r_col, py_col, col_name, rtol=rtol, atol=atol, max_diff_count=max_diff_count
    ).failure


@dataclass
class ColumnDiff:
    """Value differences of one compared column (counts only, never values).

    Both counts are over the compared row pairs. A pair where exactly one
    side is null counts in both; a pair where both sides are null counts in
    neither.
    """

    col: str
    n_exact: int = 0
    """Pairs that are not exactly equal (any difference at all)."""
    n_beyond_tol: int = 0
    """Pairs that fail the comparison: beyond ``rtol``/``atol`` for numeric
    columns, any difference for the exactly compared types."""
    failure: str | None = None
    """The mismatch message when the column fails (counts exceed *max_diff_count*)."""


def _column_diff(
    r_col: pl.Series,
    py_col: pl.Series,
    col_name: str,
    *,
    rtol: float,
    atol: float,
    max_diff_count: int = 0,
) -> ColumnDiff:
    """Compare two aligned Series: difference counts plus the failure message, if any."""
    # The null pattern must match, up to *max_diff_count* rows: a tie-break in
    # an asof join can leave a boundary row null on one side only.
    r_null = r_col.is_null()
    py_null = py_col.is_null()
    n_null = int((r_null != py_null).sum() or 0)
    null_failure = None
    if n_null > max_diff_count:
        null_failure = (
            f"Column '{col_name}': null pattern differs "
            f"(R nulls={r_null.sum()}, Py nulls={py_null.sum()})"
        )

    # If all null, columns match (up to the null-pattern check)
    if r_null.all():
        return ColumnDiff(col_name, n_null, n_null, null_failure)

    # Value differences on the pairs where both sides are non-null.
    n_exact, n_beyond, failure = _value_diff(
        r_col, py_col, col_name, rtol=rtol, atol=atol, max_diff_count=max_diff_count
    )
    return ColumnDiff(col_name, n_null + n_exact, n_null + n_beyond, null_failure or failure)


def _count_true(mask: pl.Series) -> int:
    """Number of True entries (nulls are not counted)."""
    return int(mask.sum() or 0)


def _value_diff(
    r_col: pl.Series,
    py_col: pl.Series,
    col_name: str,
    *,
    rtol: float,
    atol: float,
    max_diff_count: int = 0,
) -> tuple[int, int, str | None]:
    """Differences on the pairs where both sides are non-null.

    Returns ``(n_exact, n_beyond_tol, failure)``. Only numeric columns have a
    tolerance; for every other type the two counts are equal.
    """
    # Numeric comparison (Float64, Int64)
    if (r_col.dtype.is_float() or r_col.dtype.is_integer()) and (
        py_col.dtype.is_float() or py_col.dtype.is_integer()
    ):
        return _compare_numeric(
            r_col, py_col, col_name, rtol=rtol, atol=atol, max_diff_count=max_diff_count
        )

    # Duration comparison — exact microsecond match
    if isinstance(r_col.dtype, pl.Duration) and isinstance(py_col.dtype, pl.Duration):
        return _compare_durations(r_col, py_col, col_name, "", max_diff_count=max_diff_count)

    # Compare naive timestamps because R exports POSIXct with a UTC timezone
    # and Python stores these timestamps without timezone metadata.
    if isinstance(r_col.dtype, pl.Datetime) and isinstance(py_col.dtype, pl.Datetime):
        r_naive = r_col.dt.replace_time_zone(None) if r_col.dtype.time_zone else r_col
        py_naive = py_col.dt.replace_time_zone(None) if py_col.dtype.time_zone else py_col
        n_diff = _count_true(r_naive != py_naive)
        if n_diff <= max_diff_count:
            return n_diff, n_diff, None
        return n_diff, n_diff, f"Column '{col_name}': {n_diff} Datetime values differ"

    # Convert R's numeric difftime minutes to match Python's Duration type.
    if (r_col.dtype.is_float() or r_col.dtype.is_integer()) and isinstance(
        py_col.dtype, pl.Duration
    ):
        r_dur = (r_col * 60_000_000).cast(pl.Int64).cast(pl.Duration("us"))
        return _compare_durations(
            r_dur, py_col, col_name, " (R as minutes→Duration)", max_diff_count=max_diff_count
        )

    # Type mismatch — try casting to common type before giving up
    if r_col.dtype != py_col.dtype:
        # Numeric types (e.g. R Int32 vs Py Int64/Float64): cast both to Float64
        if r_col.dtype.is_numeric() and py_col.dtype.is_numeric():
            return _compare_numeric(
                r_col, py_col, col_name, rtol=rtol, atol=atol, max_diff_count=max_diff_count
            )
        # Duration vs Float64 (Python minutes): convert and compare
        if isinstance(r_col.dtype, pl.Duration) and py_col.dtype.is_float():
            py_dur = (py_col * 60_000_000).cast(pl.Int64).cast(pl.Duration("us"))
            return _value_diff(
                r_col, py_dur, col_name, rtol=rtol, atol=atol, max_diff_count=max_diff_count
            )
        # Incomparable types: every pair with two values counts as differing.
        n_both = _count_true(r_col.is_not_null() & py_col.is_not_null())
        return (
            n_both,
            n_both,
            f"Column '{col_name}': dtype mismatch (R={r_col.dtype}, Py={py_col.dtype})",
        )

    # String / other — exact equality
    n_diff = _count_true(r_col != py_col)
    if n_diff <= max_diff_count:
        return n_diff, n_diff, None
    return n_diff, n_diff, f"Column '{col_name}': {n_diff} values differ (exact comparison)"


def _compare_durations(
    r_col: pl.Series,
    py_col: pl.Series,
    col_name: str,
    label: str,
    *,
    max_diff_count: int = 0,
) -> tuple[int, int, str | None]:
    """Exact microsecond comparison of two Duration Series (see :func:`_value_diff`)."""
    diff = (r_col.dt.total_microseconds() - py_col.dt.total_microseconds()).abs()
    n_diff = _count_true(diff > 0)
    if n_diff <= max_diff_count:
        return n_diff, n_diff, None
    max_diff = diff.drop_nulls().max()
    return (
        n_diff,
        n_diff,
        f"Column '{col_name}': Duration mismatch{label} — "
        f"{n_diff} values differ, max diff={max_diff!r}us",
    )


def _compare_numeric(
    r_col: pl.Series,
    py_col: pl.Series,
    col_name: str,
    *,
    rtol: float,
    atol: float,
    max_diff_count: int = 0,
) -> tuple[int, int, str | None]:
    """Compare numeric columns with tolerance: abs_diff <= atol OR rel_diff <= rtol.

    Returns ``(n_exact, n_beyond_tol, failure)`` over the pairs where both
    sides are non-null (see :func:`_value_diff`).
    """
    # Cast both to Float64 for uniform comparison
    r_f = r_col.cast(pl.Float64)
    py_f = py_col.cast(pl.Float64)

    abs_diff = (r_f - py_f).abs()
    # Relative diff: |r - py| / max(|r|, |py|, 1e-15)
    # Use a DataFrame context for pl.max_horizontal (Series-level not supported)
    tmp = pl.DataFrame({"_r": r_f.abs(), "_py": py_f.abs()})
    denom = tmp.select(pl.max_horizontal("_r", "_py").clip(lower_bound=1e-15)).to_series()
    rel_diff = abs_diff / denom

    # A value passes if EITHER absolute OR relative tolerance is met
    passes = (abs_diff <= atol) | (rel_diff <= rtol)
    # Nulls in abs_diff come from null input → already checked, treat as pass
    passes = passes.fill_null(True)

    n_fail = _count_true(~passes)
    # A pair beyond tolerance also counts as differing (e.g. NaN vs NaN,
    # which Polars treats as equal but the tolerance check fails).
    n_exact = _count_true((r_f != py_f).fill_null(False) | ~passes)
    if n_fail <= max_diff_count:
        return n_exact, n_fail, None

    max_abs: object = abs_diff.drop_nulls().max()
    max_rel: object = rel_diff.drop_nulls().max()
    return (
        n_exact,
        n_fail,
        f"Column '{col_name}': {n_fail} values exceed tolerance "
        f"(max abs_diff={max_abs!r}, max rel_diff={max_rel!r}, "
        f"atol={atol:.0e}, rtol={rtol:.0e})",
    )
