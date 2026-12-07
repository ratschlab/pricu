"""Unit tests for the value-difference counts and the value tolerance policy
of the R-vs-Python comparison (synthetic frames, no data, no R).

Not marked ``comparison``: they run in the default unit gate.

``compare_dataframes`` lets a concept pass with up to ``max_diff_count``
values beyond ``rtol``/``atol``: 0.2 % of the compared rows for every concept,
simple or recursive. Every comparison reports how many values differ at all and
how many are beyond tolerance.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl
import pytest

from tests.comparison import compare_utils as cu
from tests.comparison.compare_utils import compare_dataframes

H = timedelta(hours=1)
KEYS = ["stay_id", "charttime"]

# Distinctive values: no summary line or message may contain them.
_SENTINELS = (1234.5625, 2345.8125, 3456.0625)


def _assert_no_values(text: str) -> None:
    for v in _SENTINELS:
        assert f"{v}" not in text and f"{v:g}" not in text


def _score_frame(n: int, concept: str) -> pl.DataFrame:
    """*n* hourly rows of an integer per-timestep score, 100 rows per stay."""
    return pl.DataFrame(
        {
            "stay_id": [i // 100 for i in range(n)],
            "charttime": [(i % 100) * H for i in range(n)],
            concept: [i % 7 for i in range(n)],
        }
    )


def _off_by_one(df: pl.DataFrame, concept: str, n_wrong: int) -> pl.DataFrame:
    """*df* with the score of the first *n_wrong* rows (spread out) off by one."""
    step = df.height // n_wrong
    wrong = pl.int_range(pl.len()).is_in([i * step for i in range(n_wrong)])
    return df.with_columns(pl.when(wrong).then(pl.col(concept) + 1).otherwise(pl.col(concept)))


def _extensive_compare(
    r: pl.DataFrame,
    py: pl.DataFrame,
    concept: str,
    *,
    is_rec: bool = True,
    overrides: dict[tuple[str, str], float] | None = None,
    source: str = "hirid",
) -> cu.ComparisonResult:
    """``compare_dataframes`` with the tolerances of the extensive comparison."""
    pct = cu.value_diff_pct(source, concept, is_rec=is_rec, overrides=overrides)
    return compare_dataframes(
        r,
        py,
        concept,
        source,
        1.0,
        rtol=1e-4,
        atol=1e-4,
        key_vars=KEYS,
        row_count_rtol=cu.row_count_rtol(source, is_rec=is_rec),
        max_diff_count=cu.max_value_diffs(min(r.height, py.height), pct),
    )


# ---------------------------------------------------------------------------
# Difference counts
# ---------------------------------------------------------------------------


def _counts_frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Ten unique-key rows; Python differs from R as follows (val column):

    row 0: within tolerance (rel 1e-7); row 1: beyond tolerance;
    row 2: R null, Py value; row 3: both null; row 4: both NaN;
    rows 5-9 identical. The ``flag`` column differs on rows 0 and 1.
    """
    vals = [_SENTINELS[i % 3] for i in range(10)]
    r_vals: list[float | None] = list(vals)
    py_vals: list[float | None] = list(vals)
    py_vals[0] = vals[0] * (1 + 1e-7)
    py_vals[1] = vals[1] + 1.0
    r_vals[2] = None
    r_vals[3] = py_vals[3] = None
    r_vals[4] = py_vals[4] = float("nan")
    base = {"stay_id": list(range(10)), "charttime": [H] * 10}
    r = pl.DataFrame({**base, "val": r_vals, "flag": ["a"] * 10})
    py = pl.DataFrame({**base, "val": py_vals, "flag": ["b", "b"] + ["a"] * 8})
    return r, py


def test_counts_exact_vs_beyond_tolerance() -> None:
    r, py = _counts_frames()
    res = compare_dataframes(
        r, py, "val", "synthetic", 1.0, rtol=1e-4, atol=1e-4, key_vars=KEYS, max_diff_count=100
    )
    assert res.match  # everything within max_diff_count
    # val: 0 (exact only), 1, 2 (null vs value), 4 (NaN fails the tolerance check)
    assert res.n_diff_exact == {"val": 4, "flag": 2}
    assert res.n_diff_beyond_tol == {"val": 3, "flag": 2}
    assert (res.n_values_differing, res.n_values_beyond_tol) == (6, 5)
    assert res.diff_counts() == "values differing: exact 6 / beyond tol 5 (flag 2/2, val 4/3)"
    _assert_no_values(res.summary())


def test_counts_do_not_change_pass_fail() -> None:
    r, py = _counts_frames()
    for max_diff, match in ((1, False), (2, True)):
        res = compare_dataframes(
            r.drop("flag"),
            py.drop("flag"),
            "val",
            "synthetic",
            1.0,
            rtol=1e-4,
            atol=1e-4,
            key_vars=KEYS,
            max_diff_count=max_diff,
        )
        assert res.match is match
        # Counted the same way whether the column passes or fails. (Null-pattern
        # disagreements and values beyond tolerance have separate budgets.)
        assert (res.n_values_differing, res.n_values_beyond_tol) == (4, 3)


def test_counts_identical_tables() -> None:
    r = _score_frame(300, "mews")
    res = _extensive_compare(r, r, "mews")
    assert res.match
    assert res.n_diff_exact == {"mews": 0}
    assert res.diff_counts() == "values differing: exact 0 / beyond tol 0"


def test_counts_duration_and_positional_paths() -> None:
    r = pl.DataFrame({"dur_var": [H, 2 * H, 3 * H], "x": ["a", "b", "c"]})
    py = pl.DataFrame({"dur_var": [H, 2 * H, 4 * H], "x": ["a", "b", "c"]})
    res = compare_dataframes(r, py, "x", "synthetic", 1.0, max_diff_count=1)
    assert res.match and res.path == cu.PATH_POSITIONAL
    assert res.n_diff_exact == {"dur_var": 1, "x": 0}
    assert res.n_diff_beyond_tol == {"dur_var": 1, "x": 0}
    assert res.diff_counts() == "values differing: exact 1 / beyond tol 1"


def test_no_counts_without_value_comparison() -> None:
    r = _score_frame(100, "mews")
    res = _extensive_compare(r, r.head(50), "mews")  # row count far out of tolerance
    assert not res.match and not res.values_compared
    assert res.diff_counts() == ""


# ---------------------------------------------------------------------------
# Tolerance policy
# ---------------------------------------------------------------------------


def test_policy_defaults() -> None:
    assert cu.VALUE_DIFF_PCT == 0.002
    assert cu.ROW_COUNT_RTOL == 0.01
    for concept, is_rec in (("hr", False), ("pafi", True), ("vent_ind", True), ("mews", True)):
        assert cu.value_diff_pct("hirid", concept, is_rec=is_rec) == 0.002
        assert cu.row_count_rtol("hirid", is_rec=is_rec) == 0.01
    assert cu.max_value_diffs(0, 0.002) == 1
    assert cu.max_value_diffs(10_000, 0.002) == 20


@pytest.mark.parametrize("concept", ["mews", "news", "sofa_resp", "qsofa", "vent_ind", "pafi"])
def test_recursive_concepts_fail_at_045_pct(concept: str) -> None:
    """A small share of off-by-one values (above 0.2 %) fails for every concept."""
    n, n_wrong = 2_000, 9  # 0.45 %
    r = _score_frame(n, concept)
    res = _extensive_compare(r, _off_by_one(r, concept, n_wrong), concept)
    assert not res.match
    assert (res.n_values_differing, res.n_values_beyond_tol) == (n_wrong, n_wrong)
    assert f"Column '{concept}': 9 values exceed tolerance" in res.detail()


def test_within_budget_passes() -> None:
    r = _score_frame(2_000, "mews")
    res = _extensive_compare(r, _off_by_one(r, "mews", 4), "mews")  # 0.2 %
    assert res.match
    assert res.diff_counts() == "values differing: exact 4 / beyond tol 4"


def test_override_still_honoured() -> None:
    r = _score_frame(2_000, "mews")
    py = _off_by_one(r, "mews", 9)
    loose = {("hirid", "mews"): 0.01}
    assert cu.value_diff_pct("hirid", "mews", is_rec=True, overrides=loose) == 0.01
    assert _extensive_compare(r, py, "mews", overrides=loose).match
    # Only for that (source, concept).
    assert not _extensive_compare(r, py, "mews", overrides=loose, source="miiv").match
    # An override can also tighten a non-score rec concept.
    tight = {("hirid", "pafi"): 0.0}
    assert cu.value_diff_pct("hirid", "pafi", is_rec=True, overrides=tight) == 0.0


def test_extensive_overrides_use_the_policy() -> None:
    """The extensive comparison's overrides are (source, concept) -> fraction."""
    from tests.comparison import test_extensive_comparison as ext

    assert ext.value_diff_pct is cu.value_diff_pct
    for (source, concept), pct in ext._VALUE_DIFF_RTOL.items():
        assert isinstance(source, str) and isinstance(concept, str)
        assert 0.0 <= pct < 1.0


# ---------------------------------------------------------------------------
# Summary lines
# ---------------------------------------------------------------------------


def test_report_line_has_counts() -> None:
    from tests.comparison.conftest import _extensive_report_line

    r, py = _counts_frames()
    res = compare_dataframes(
        r, py, "val", "synthetic", 1.0, rtol=1e-4, atol=1e-4, key_vars=KEYS, max_diff_count=1
    )
    line = _extensive_report_line(res)
    assert line.startswith("  [FAIL] val")
    assert line.endswith("(diff=0)  values differing: exact 6 / beyond tol 5 (flag 2/2, val 4/3)")
    assert "values differing: exact 6 / beyond tol 5" in res.summary()
    _assert_no_values(line)
    _assert_no_values(res.summary())
    _assert_no_values("\n".join(res.mismatches))


def test_console_report_aggregates_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.comparison import conftest

    r = _score_frame(2_000, "mews")
    results = [
        _extensive_compare(r, r, "mews"),  # identical
        _extensive_compare(r, _off_by_one(r, "mews", 4), "mews"),  # pass with diffs
        _extensive_compare(r, _off_by_one(r, "mews", 9), "mews"),  # fail
        _extensive_compare(r, r.head(10), "mews"),  # no values compared
    ]
    monkeypatch.setattr(conftest, "_extensive_results", {"synthetic": results})
    monkeypatch.setattr(conftest, "_extensive_skipped", {})
    monkeypatch.setattr(conftest, "_extensive_nodata", {})
    lines: list[str] = []

    class _Reporter:
        def write_line(self, s: str) -> None:
            lines.append(s)

    conftest._print_extensive_console_report(_Reporter())
    text = "\n".join(lines)
    assert (
        "  Values differing: exact 13 / beyond tol 13  |  concepts with values compared: 3"
        "  |  any difference: 2  |  beyond tol: 2 (of them passing: 1)"
    ) in text
    concept_lines = [ln for ln in lines if ln.startswith(("  [PASS]", "  [FAIL]"))]
    assert sum("values differing: exact 4 / beyond tol 4" in ln for ln in concept_lines) == 1
    assert sum("values differing: exact 9 / beyond tol 9" in ln for ln in concept_lines) == 1
    assert sum("values differing:" in ln for ln in concept_lines) == 3
