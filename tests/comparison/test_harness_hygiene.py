"""Failure messages of the comparison harness carry no row values.

Synthetic frames, no data, no R. Not marked ``comparison``: they run in the
default unit gate. The harness runs on credentialed clinical data, and its
messages end up in logs and JUnit reports, so a mismatch may report counts,
column names and dtypes, but never ids, times or values.
"""

from __future__ import annotations

import ast
import importlib
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from tests.comparison import test_grid_comparison as tgrid
from tests.comparison import test_id_tables_comparison as tid

H = timedelta(hours=1)

# Distinctive ids and minute offsets: no message may contain them.
_IDS = [987_001, 987_002, 987_003, 987_004]
_MINUTES = [4_321, 5_432, 6_543, 7_654]


def _assert_no_sentinels(text: str) -> None:
    for s in [*_IDS, *_MINUTES]:
        assert str(s) not in text, f"row value {s} leaked into: {text}"


# --- id tables ---------------------------------------------------------------


def _id_table(ids: list[int], start_min: list[int], end_min: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "stay_id": ids,
            "stay_id_start": [timedelta(minutes=m) for m in start_min],
            "stay_id_end": [timedelta(minutes=m) for m in end_min],
            "hadm_id": [i + 1 for i in ids],
        }
    )


def test_id_table_identical_tables_match() -> None:
    r = _id_table(_IDS, _MINUTES, [m + 60 for m in _MINUTES])
    assert tid._compare_id_table(r, r.clone(), ["stay_id"], r.columns[1:], label="t") == []


def test_id_table_messages_are_aggregate_only() -> None:
    r = _id_table(_IDS, _MINUTES, [m + 60 for m in _MINUTES])
    # Py: one id missing, one extra id, end times shifted by 2 h, hadm_id differs.
    py = _id_table([*_IDS[:3], 987_999], _MINUTES, [m + 180 for m in _MINUTES]).with_columns(
        pl.col("hadm_id") + 7
    )
    msgs = tid._compare_id_table(r, py, ["stay_id"], r.columns[1:], label="id_windows(toy)")
    text = "\n".join(msgs)
    _assert_no_sentinels(text)
    assert "987999" not in text
    assert "1 of 4 R rows have no Py row" in text
    assert "1 of 4 Py rows have no R row" in text
    assert "column 'stay_id_end' differs by more than 1 min on 3 of 3 matched rows" in text
    assert "R - Py from -120 to -120 min" in text
    assert "column 'hadm_id' differs on 3 of 3 matched rows" in text
    assert "R dtype Int64, Py dtype Int64" in text


def test_id_table_datetime_and_null_messages_are_aggregate_only() -> None:
    r = pl.DataFrame(
        {"stay_id": _IDS, "intime": [datetime(2100, 1, 1) + timedelta(minutes=m) for m in _MINUTES]}
    )
    py = r.with_columns(pl.col("intime") + pl.duration(hours=1))
    msgs = tid._compare_id_table(r, py, ["stay_id"], ["intime"], label="id_origin(toy)")
    text = "\n".join(msgs)
    _assert_no_sentinels(text)
    assert "2100" not in text
    assert "Datetime differs on 4 of 4 matched rows (R - Py from -60 to -60 min" in text

    first_null = pl.when(pl.col("stay_id") == _IDS[0]).then(None).otherwise(pl.col("intime"))
    py_null = r.with_columns(first_null.alias("intime"))
    msgs = tid._compare_id_table(r, py_null, ["stay_id"], ["intime"], label="id_origin(toy)")
    text = "\n".join(msgs)
    _assert_no_sentinels(text)
    assert "null pattern differs on 1 of 4 matched rows (R nulls=0, Py nulls=1" in text


# --- clipped grid ------------------------------------------------------------


def _grid(values: list[float | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "stay_id": [_IDS[0]] * 2 + [_IDS[1]] * 2,
            "time": [0 * H, H, 0 * H, H],
            "hr": values,
        }
    )


def _clipped(r: pl.DataFrame, py: pl.DataFrame, **kw: object) -> None:
    args: dict[str, object] = {
        "concept": "hr",
        "id_vars": ["stay_id"],
        "index_var": "time",
        "source": "toy",
        "interval_h": 1.0,
        "null_tol": 0.0,
        "value_tol": 0.0,
    }
    args.update(kw)
    tgrid._assert_clipped_match(r, py, **args)  # type: ignore[arg-type]


def test_clipped_identical_grids_pass() -> None:
    g = _grid([4321.5, None, 5432.5, 6543.5])
    _clipped(g, g.clone())


def test_clipped_concept_on_one_side_fails() -> None:
    g = _grid([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(AssertionError, match="'hr' column only in R"):
        _clipped(g, g.drop("hr"))
    with pytest.raises(AssertionError, match="'hr' column only in Py"):
        _clipped(g.drop("hr"), g)


def test_clipped_concept_on_neither_side_skips() -> None:
    g = _grid([1.0, 2.0, 3.0, 4.0]).drop("hr")
    with pytest.raises(pytest.skip.Exception, match="no 'hr' column in either grid"):
        _clipped(g, g.clone())


def test_clipped_missing_key_fails() -> None:
    g = _grid([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(AssertionError, match="grid keys"):
        _clipped(g, g.rename({"time": "t"}))
    with pytest.raises(AssertionError, match="grid keys"):
        _clipped(g, g.clone(), id_vars=[])
    with pytest.raises(AssertionError, match="grid keys"):
        _clipped(g, g.clone(), index_var=None)


def test_clipped_duplicate_keys_fail() -> None:
    g = _grid([1.0, 2.0, 3.0, 4.0])
    dup = g.with_columns(pl.lit(0 * H).alias("time"))  # 2 rows per stay at time 0
    with pytest.raises(AssertionError, match=r"not unique \(surplus rows: R 2, Py 2\)"):
        _clipped(dup, dup.clone())
    with pytest.raises(AssertionError, match=r"surplus rows: R 0, Py 2"):
        _clipped(g, dup)


def test_clipped_failure_messages_are_aggregate_only() -> None:
    # 12 cells: more than the 8 value disagreements the check always tolerates.
    r = pl.DataFrame(
        {
            "stay_id": [i for i in _IDS for _ in range(3)],
            "time": [k * H for _ in _IDS for k in range(3)],
            "hr": [float(m + k) for m in _MINUTES for k in range(3)],
        }
    )
    with pytest.raises(AssertionError) as exc:
        _clipped(r, r.with_columns(pl.col("hr") + 1.0))
    text = str(exc.value)
    _assert_no_sentinels(text)
    assert "12/12 value disagreements on the overlap" in text
    with pytest.raises(AssertionError) as exc:
        _clipped(r, r.head(11))
    text = str(exc.value)
    _assert_no_sentinels(text)
    assert "row count R=12 Py=11" in text


# --- the data-backed modules ------------------------------------------------

# Every module that compares pricu with R on dataset files (discovered, so a new
# one is covered without editing this list).
_DATA_MODULES = sorted(p.stem for p in Path(__file__).parent.glob("test_*_comparison.py"))


def test_data_backed_modules_discovered() -> None:
    assert "test_grid_comparison" in _DATA_MODULES
    assert "test_id_tables_comparison" in _DATA_MODULES


@pytest.mark.parametrize("module", _DATA_MODULES)
def test_data_backed_modules_are_not_assert_rewritten(module: str) -> None:
    mod = importlib.import_module(f"tests.comparison.{module}")
    assert mod.__doc__ is not None and "PYTEST_DONT_REWRITE" in mod.__doc__
    # pytest's rewriter adds this alias to every module it rewrites.
    assert "@pytest_ar" not in vars(mod)


@pytest.mark.parametrize("module", _DATA_MODULES)
def test_exception_text_stays_out_of_reports(module: str) -> None:
    """Exception text can quote data values (e.g. a failed cast), so no message
    formats a caught exception, and no ``pytest.fail`` runs inside an ``except``
    block, where the caught exception would be chained into the report."""
    tree = ast.parse((Path(__file__).parent / f"{module}.py").read_text())
    for handler in ast.walk(tree):
        if not isinstance(handler, ast.ExceptHandler):
            continue
        for node in ast.walk(handler):
            if (
                handler.name
                and isinstance(node, ast.FormattedValue)
                and isinstance(node.value, ast.Name)
                and node.value.id == handler.name
            ):
                pytest.fail(f"{module}:{node.lineno} formats the caught exception")
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "pytest.fail":
                pytest.fail(f"{module}:{node.lineno} calls pytest.fail inside an except block")
