"""Test the R and Python comparison helpers with synthetic frames in the default suite.

Window concepts such as ``dex`` can have several rows per ``(id, index)``
with different ``dur_var`` values. When a row-count difference is within
tolerance, ``compare_dataframes`` still compares values for each key with
equal group sizes on both sides.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import polars as pl
import pytest

from pricu.config.loader import load_concept_dict
from tests.comparison import compare_utils as cu
from tests.comparison.compare_utils import compare_dataframes

H = timedelta(hours=1)
KEYS = ["stay_id", "charttime"]

# Distinctive values: no summary line or message may contain them.
_SENTINELS = (1234.5625, 2345.8125, 3456.0625)


def _win_tbl(n_keys: int = 40) -> pl.DataFrame:
    """A dex-like win_tbl: every third key has two rows that differ in dur_var."""
    ids, times, durs, vals = [], [], [], []
    for k in range(n_keys):
        reps = 2 if k % 3 == 0 else 1
        for j in range(reps):
            ids.append(k // 4)
            times.append((k % 4) * H)
            durs.append(timedelta(minutes=30 * (j + 1) + k))
            vals.append(_SENTINELS[(k + j) % 3] + k)
    return pl.DataFrame({"stay_id": ids, "charttime": times, "dur_var": durs, "dex": vals})


def _extra_row(df: pl.DataFrame) -> pl.DataFrame:
    """*df* plus one row under a new key (a tolerated row-count difference)."""
    extra = pl.DataFrame(
        {
            "stay_id": [10_000],
            "charttime": [H],
            "dur_var": [timedelta(minutes=5)],
            "dex": [1.0],
        },
        schema=df.schema,
    )
    return pl.concat([df, extra])


def _compare(r: pl.DataFrame, py: pl.DataFrame, **kw: object) -> cu.ComparisonResult:
    opts: dict = {"rtol": 1e-4, "atol": 1e-4, "key_vars": KEYS, "row_count_rtol": 0.05}
    opts.update(kw)
    return compare_dataframes(r, py, "dex", "synthetic", 1.0, **opts)


def _assert_no_values(text: str) -> None:
    for v in _SENTINELS:
        assert f"{v}" not in text and f"{v:g}" not in text


# ---------------------------------------------------------------------------
# Duplicate keys, tolerated row-count difference
# ---------------------------------------------------------------------------


def test_dup_keys_tolerated_row_diff_wrong_values_fail() -> None:
    """Regression test: values off by a unit factor (1/60) must not pass unchecked."""
    r = _win_tbl()
    py = _extra_row(r.with_columns(pl.col("dex") / 60))
    assert r.select(KEYS).n_unique() < r.height  # duplicate keys
    res = _compare(r, py)
    assert not res.match, res.summary()


def test_dup_keys_tolerated_row_diff_correct_values_pass_with_counts() -> None:
    r = _win_tbl()
    py = _extra_row(r)
    res = _compare(r, py)
    assert res.match, res.summary()
    assert res.path == cu.PATH_DUP_GROUPED
    assert res.dup_keys
    assert res.values_compared
    assert res.n_rows_compared == r.height
    assert (res.n_unmatched_r, res.n_unmatched_py, res.n_unmatched_rows) == (0, 1, 1)
    assert res.value_cols == ["dex", "dur_var"]
    assert res.row_diff == 1


def test_dup_keys_wrong_values_fail_message_has_counts_only() -> None:
    r = _win_tbl()
    py = _extra_row(r.with_columns(pl.col("dex") / 60))
    res = _compare(r, py)
    assert any("Column 'dex'" in f and "exceed tolerance" in f for f in res.failures)
    assert res.detail().startswith("Column 'dex'")
    _assert_no_values(res.summary())


def test_dup_keys_rows_within_group_paired_by_sorted_values() -> None:
    """Row order inside a key group does not matter; dur_var orders the pairs."""
    r = _win_tbl()
    py = _extra_row(r.sort([*KEYS, "dur_var"], descending=True))
    res = _compare(r, py)
    assert res.match, res.summary()
    assert res.n_rows_compared == r.height


def test_dup_keys_group_size_mismatch_counts_whole_group_unmatched() -> None:
    r = _win_tbl()
    sid, t = r.group_by(KEYS).len().filter(pl.col("len") > 1).sort(KEYS).row(0)[:2]
    # Python loses one row of a two-row key group: that whole group is unmatched.
    in_group = (pl.col("stay_id") == sid) & (pl.col("charttime") == t)
    py = r.filter(~(in_group & (pl.int_range(pl.len()).over(KEYS) == 0)))
    res = _compare(r, py)
    assert res.match, res.summary()
    assert res.path == cu.PATH_DUP_GROUPED
    assert (res.n_unmatched_r, res.n_unmatched_py) == (2, 1)
    assert res.n_rows_compared == r.height - 2


def test_dup_keys_dur_var_mismatch_fails() -> None:
    r = _win_tbl()
    py = _extra_row(r.with_columns(pl.col("dur_var") + timedelta(minutes=1)))
    res = _compare(r, py)
    assert not res.match
    assert any("Column 'dur_var'" in f for f in res.failures)


def test_dup_keys_tolerances_apply() -> None:
    r = _win_tbl()
    # Within rtol/atol: pass.
    res = _compare(r, _extra_row(r.with_columns(pl.col("dex") * (1 + 1e-6))))
    assert res.match, res.summary()
    # Two wrong values: tolerated by max_diff_count=2, not by 1.
    bad = pl.int_range(pl.len()) < 2
    py = _extra_row(r.with_columns(pl.when(bad).then(pl.col("dex") + 7).otherwise(pl.col("dex"))))
    assert _compare(r, py, max_diff_count=2).match
    assert not _compare(r, py, max_diff_count=1).match


def test_dup_keys_no_equal_size_group_fails_no_values_compared() -> None:
    r = pl.DataFrame({"stay_id": [1, 1, 2, 2], "charttime": [H, H, H, H], "dex": [1.0] * 4})
    py = pl.DataFrame({"stay_id": [1, 1, 1, 2, 2, 2], "charttime": [H] * 6, "dex": [1.0] * 6})
    res = _compare(r, py, row_count_rtol=0.5)
    assert not res.match
    assert res.path == cu.PATH_DUP_GROUPED
    assert not res.values_compared
    assert res.detail().startswith("No values compared")
    assert "no values compared" in res.marker()


def test_dup_keys_bool_and_string_columns() -> None:
    r = pl.DataFrame(
        {
            "stay_id": [1, 1, 2, 3, 3],
            "charttime": [H, H, H, 2 * H, 2 * H],
            "vent_ind": [True, False, True, True, True],
            "unit": ["a", "b", "a", "c", "c"],
        }
    )
    py = pl.concat(
        [r, pl.DataFrame({"stay_id": [9], "charttime": [H], "vent_ind": [True], "unit": ["a"]})]
    )
    rtol_rows = 0.5
    res = compare_dataframes(
        r, py, "vent_ind", "synthetic", 1.0, key_vars=KEYS, row_count_rtol=rtol_rows
    )
    assert res.match, res.summary()
    assert res.n_rows_compared == 5
    flipped = py.with_columns(
        pl.when(pl.col("stay_id") == 2).then(~pl.col("vent_ind")).otherwise(pl.col("vent_ind"))
    )
    res = compare_dataframes(
        r, flipped, "vent_ind", "synthetic", 1.0, key_vars=KEYS, row_count_rtol=rtol_rows
    )
    assert not res.match
    assert any("Column 'vent_ind'" in f for f in res.failures)
    renamed = py.with_columns(pl.col("unit").replace({"c": "x"}))
    res = compare_dataframes(
        r, renamed, "vent_ind", "synthetic", 1.0, key_vars=KEYS, row_count_rtol=rtol_rows
    )
    assert not res.match
    assert any("Column 'unit'" in f for f in res.failures)


def test_dup_keys_r_minutes_vs_python_duration() -> None:
    """An R difftime column left as float minutes still compares to a Duration."""
    py = _win_tbl()
    r = py.with_columns(pl.col("dur_var").dt.total_minutes().cast(pl.Float64))
    res = _compare(r, _extra_row(py))
    assert res.match, res.summary()
    assert res.path == cu.PATH_DUP_GROUPED
    res = _compare(r, _extra_row(py.with_columns(pl.col("dur_var") * 2)))
    assert not res.match


def test_dup_keys_null_keys_form_a_group() -> None:
    r = pl.DataFrame(
        {
            "stay_id": [1, 1, None, None],
            "charttime": [H, H, None, None],
            "dex": [1.0, 2.0, 3.0, 4.0],
        }
    )
    py = pl.concat([r, pl.DataFrame({"stay_id": [7], "charttime": [H], "dex": [5.0]})])
    res = _compare(r, py, row_count_rtol=0.5)
    assert res.match, res.summary()
    assert res.n_rows_compared == 4
    res = _compare(r, py.with_columns(pl.col("dex") * 3), row_count_rtol=0.5)
    assert not res.match


# ---------------------------------------------------------------------------
# Unique keys and equal-count positional paths
# ---------------------------------------------------------------------------


def _unique() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "stay_id": [1, 1, 2, 2, 3],
            "charttime": [H, 2 * H, H, 2 * H, H],
            "dex": [1.5, 2.5, 3.5, 4.5, 5.5],
        }
    )


def test_unique_keys_equal_rows_pass_without_marker() -> None:
    r = _unique()
    res = _compare(r, r.sample(fraction=1.0, shuffle=True, seed=1))
    assert res.match
    assert res.path == cu.PATH_UNIQUE_JOIN
    assert not res.dup_keys
    assert (res.n_rows_compared, res.n_unmatched_rows) == (5, 0)
    assert res.row_diff == 0
    assert res.marker() == ""
    assert res.marker(always=True) == "[unique-key join; 5 rows compared]"


def test_unique_keys_tolerated_row_diff_compares_matched_rows() -> None:
    r = _unique()
    py = r.head(4)
    res = _compare(r, py, row_count_rtol=0.25)
    assert res.match
    assert res.path == cu.PATH_UNIQUE_JOIN
    assert (res.n_rows_compared, res.n_unmatched_r, res.n_unmatched_py) == (4, 1, 0)
    assert res.marker() == "[unique-key join; 4 rows compared; unmatched R 1 / Py 0]"
    res = _compare(r, py.with_columns(pl.col("dex") + 1), row_count_rtol=0.25)
    assert not res.match
    assert res.detail().startswith("Column 'dex'")


def test_unique_keys_row_diff_beyond_tolerance_fails() -> None:
    r = _unique()
    res = _compare(r, r.head(3), row_count_rtol=0.25)
    assert not res.match
    assert res.path == cu.PATH_NONE
    assert res.detail().startswith("Row count mismatch")


def test_unique_keys_no_matched_row_fails() -> None:
    """A join that matches nothing compares no values, so it fails."""
    r = _unique()
    py = r.with_columns(pl.col("charttime") + timedelta(minutes=30))
    res = _compare(r, py)
    assert not res.match
    assert not res.values_compared
    assert res.n_unmatched_rows == 2 * r.height
    assert res.detail().startswith("No values compared")


def test_one_sided_value_columns_only_fail() -> None:
    r = _unique()
    py = r.rename({"dex": "valuenum"})
    res = _compare(r, py)
    assert not res.match
    assert "no common value column" in res.detail()


@pytest.mark.parametrize("missing_in", ["R", "Python"])
def test_a_concept_on_one_side_only_fails(missing_in: str) -> None:
    """In a table of several concepts, the values of the others are still compared."""
    both = _unique().with_columns(pl.lit(1.0).alias("map"))
    one = both.drop("map")
    res = _compare(one, both) if missing_in == "R" else _compare(both, one)
    assert not res.match
    assert res.path == cu.PATH_UNIQUE_JOIN
    assert res.n_rows_compared == both.height
    assert res.failures == [f"Columns only in {'Python' if missing_in == 'R' else 'R'}: ['map']"]


def test_key_only_tables_pass() -> None:
    r = _unique().select(KEYS)
    res = _compare(r, r)
    assert res.match
    assert res.value_cols == []


def test_both_empty_pass() -> None:
    r = _unique().head(0)
    res = _compare(r, r)
    assert res.match
    assert "both empty" in res.marker(always=True)


def test_dup_keys_equal_rows_positional_unchanged() -> None:
    r = _win_tbl()
    py = r.sample(fraction=1.0, shuffle=True, seed=2)
    res = _compare(r, py)
    assert res.match
    assert res.path == cu.PATH_DUP_POSITIONAL
    assert res.row_diff is None
    assert res.n_rows_compared == r.height
    assert res.marker() == f"[duplicate-key positional; {r.height} rows compared]"
    assert not _compare(r, py.with_columns(pl.col("dex") / 60)).match
    # A one-sided column fails this path.
    res = _compare(r, py.with_columns(pl.lit(1).alias("extra")))
    assert not res.match
    assert res.detail().startswith("Columns only in Python")


def test_dup_keys_equal_rows_positional_reports_unequal_key_groups() -> None:
    """Positional comparison does not compare keys; unequal key groups are shown."""
    r = pl.DataFrame({"stay_id": [1, 1, 2], "charttime": [H, H, H], "dex": [1.0, 1.0, 1.0]})
    py = pl.DataFrame({"stay_id": [1, 2, 2], "charttime": [H, H, H], "dex": [1.0, 1.0, 1.0]})
    res = _compare(r, py)
    assert res.match  # equal values positionally
    assert res.path == cu.PATH_DUP_POSITIONAL
    assert (res.n_unmatched_r, res.n_unmatched_py) == (3, 3)
    assert "key groups differ (compared across keys) R 3 / Py 3" in res.marker()


def test_no_key_vars_positional_unchanged() -> None:
    r = _unique()
    res = compare_dataframes(r, r, "dex", "synthetic", 1.0)
    assert res.match
    assert res.path == cu.PATH_POSITIONAL
    assert res.n_rows_compared == r.height
    res = compare_dataframes(r, r.with_columns(pl.col("dex") + 1), "dex", "synthetic", 1.0)
    assert not res.match


# ---------------------------------------------------------------------------
# Terminal summary marker
# ---------------------------------------------------------------------------


def test_report_line_marks_duplicate_key_pass() -> None:
    from tests.comparison.conftest import _extensive_report_line

    r = _win_tbl()
    res = _compare(r, _extra_row(r))
    line = _extensive_report_line(res)
    assert line.startswith("  [PASS] dex")
    assert line.endswith(
        "(diff=1)  values differing: exact 0 / beyond tol 0  "
        f"[duplicate-key grouped; {r.height} rows compared; unmatched R 0 / Py 1]"
    )
    _assert_no_values(line)
    plain = _extensive_report_line(_compare(_unique(), _unique()))
    assert plain.endswith("(diff=0)  values differing: exact 0 / beyond tol 0")


def test_console_report_counts_marked_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.comparison import conftest

    r = _win_tbl()
    results = [
        _compare(r, _extra_row(r)),  # duplicate-key grouped pass
        _compare(_unique(), _unique()),  # plain pass, no marker
        _compare(r, _extra_row(r.with_columns(pl.col("dex") / 60))),  # fail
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
    assert "Passed: 2  |  Failed: 1" in text
    assert "Passes with a [marker]: 1  |  duplicate-key grouped: 1" in text
    pass_lines = [ln for ln in lines if ln.startswith("  [PASS]")]
    assert sum("[duplicate-key grouped;" in ln for ln in pass_lines) == 1
    fail_idx = next(i for i, ln in enumerate(lines) if ln.startswith("  [FAIL]"))
    assert lines[fail_idx + 1].strip().startswith("Column 'dex'")
    _assert_no_values(text)


class TestAlignRNames:
    """R's source-named index / duration columns map onto pricu's public names."""

    @staticmethod
    def _py(index_var: str = "time", dur_var: str | None = None) -> object:
        from pricu.core.tables import TsTable, WinTable

        cols: dict[str, list] = {"stay_id": [1], index_var: [H]}
        if dur_var:
            cols[dur_var] = [H]
        cols["dex"] = [1.0]
        df = pl.DataFrame(cols)
        if dur_var:
            return WinTable(
                df, id_vars=["stay_id"], index_var=index_var, interval=H, dur_var=dur_var
            )
        return TsTable(df, id_vars=["stay_id"], index_var=index_var, interval=H)

    def test_index_renamed_from_metadata(self) -> None:
        r = pl.DataFrame({"stay_id": [1], "charttime": [H], "hr": [1.0]})
        out = cu.align_r_names(r, {"id_var": "stay_id", "index_var": "charttime"}, self._py(), "hr")
        assert out.columns == ["stay_id", "time", "hr"]

    @pytest.mark.parametrize("r_dur", ["dur_var", "vent_dur"])
    def test_duration_renamed(self, r_dur: str) -> None:
        r = pl.DataFrame({"stay_id": [1], "starttime": [H], r_dur: [H], "dex": [1.0]})
        meta = {"id_var": "stay_id", "index_var": "starttime"}
        out = cu.align_r_names(r, meta, self._py(dur_var="duration"), "dex")
        assert out.columns == ["stay_id", "time", "duration", "dex"]

    def test_noop_for_idtable_and_matching_names(self) -> None:
        from pricu.core.tables import IdTable

        r = pl.DataFrame({"stay_id": [1], "age": [1.0]})
        py = IdTable(pl.DataFrame({"stay_id": [1], "age": [1.0]}), id_vars=["stay_id"])
        assert cu.align_r_names(r, {"id_var": "stay_id", "index_var": {}}, py, "age").columns == [
            "stay_id",
            "age",
        ]
        r2 = pl.DataFrame({"stay_id": [1], "time": [H], "hr": [1.0]})
        meta = {"id_var": "stay_id", "index_var": "time"}
        assert cu.align_r_names(r2, meta, self._py(), "hr").columns == r2.columns


# ---------------------------------------------------------------------------
# IDs as values: no tolerance
# ---------------------------------------------------------------------------


def _ids(n: int = 5_000) -> pl.DataFrame:
    ids = pl.int_range(20_000_000, 20_000_000 + n, eager=True)
    return pl.DataFrame({"stay_id": pl.int_range(n, eager=True), "admission_id": ids})


def _compare_ids(r: pl.DataFrame, py: pl.DataFrame, *, exact: bool = True) -> cu.ComparisonResult:
    """The call of the concept comparison, with the tolerances that other concepts have."""
    return compare_dataframes(
        r, py, "admission_id", "synthetic", 1.0,
        rtol=1e-4, atol=1e-4, key_vars=["stay_id"], row_count_rtol=0.01, max_diff_count=10,
        exact=exact,
    )  # fmt: skip


def _one_off(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(admission_id=pl.col("admission_id") + (pl.col("stay_id") == 7))


def _swapped(df: pl.DataFrame) -> pl.DataFrame:
    other = pl.col("admission_id") + pl.when(stay_id=7).then(1).when(stay_id=8).then(-1).otherwise(
        0
    )
    return df.with_columns(admission_id=other)


def test_equal_ids_pass_exactly() -> None:
    res = _compare_ids(_ids().cast(pl.Float64), _ids().reverse())
    assert res.match, res.summary()
    assert res.n_rows_compared == 5_000


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_one_off, id="one-off-by-one"),
        pytest.param(_swapped, id="two-swapped"),
        pytest.param(lambda d: d.filter(pl.col("stay_id") != 7), id="one-row-missing"),
        pytest.param(
            lambda d: d.with_columns(stay_id=pl.col("stay_id").replace(7, 9_999)), id="other-key"
        ),
    ],
)
def test_one_wrong_id_fails(change: Callable[[pl.DataFrame], pl.DataFrame]) -> None:
    for r, py in ((_ids(), change(_ids())), (change(_ids()), _ids())):
        assert not _compare_ids(r, py).match
        assert _compare_ids(r, py, exact=False).match  # so the tolerances would hide it


def test_two_ids_or_none_for_one_stay_fail() -> None:
    twice = pl.concat([_ids(), _ids(1).with_columns(pl.col("admission_id") + 1)])
    for name in ("stay_id", "admission_id"):
        missing = _ids().with_columns(pl.when(pl.col("stay_id") != 7).then(pl.col(name)))
        for df in (twice, missing):
            assert not _compare_ids(df, df).match
            assert _compare_ids(df, df, exact=False).match


def test_ids_without_a_key_or_a_value_fail() -> None:
    for col in ("stay_id", "admission_id"):
        assert not _compare_ids(_ids().select(col), _ids().select(col)).match


def test_ids_are_the_concepts_compared_exactly() -> None:
    exact = {name for name, cfg in load_concept_dict().items() if cu.compared_exactly(cfg)}
    assert exact == {"patient_id", "admission_id", "hospital_id"}
