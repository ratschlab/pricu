"""Equivalence checks for the vectorised step-function scorer."""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Callable
from datetime import timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from pricu.core import ts_utils
from pricu.core.tables import IdTable, TsTable
from pricu.core.ts_utils import map_vals
from pricu.data.callbacks import concept_callbacks as cc


def map_vals_loop_oracle(
    pts: list[int | None], vals: list[float]
) -> Callable[[pl.Series], pl.Series]:
    """A plain per-element scorer, used as an independent oracle."""
    assert len(pts) == len(vals) + 1

    def scorer(x: pl.Series) -> pl.Series:
        values = x.to_list()
        result: list[int | None] = []
        for v in values:
            if v is None:
                result.append(None)
            else:
                idx = bisect.bisect_left(vals, v)
                result.append(pts[idx])
        return pl.Series(x.name, result, dtype=pl.Int32)

    return scorer


def test_boundaries_duplicates_nulls_and_nan() -> None:
    x = pl.Series("score", [None, -1.0, 1.0, 2.0, 3.0, math.nan, math.inf])
    actual = map_vals([None, 1, 2, 3], [1.0, 1.0, 2.0])(x)
    assert actual.dtype == pl.Int32
    assert actual.name == "score"
    assert actual.to_list() == [None, None, None, 2, 3, None, 3]


@pytest.mark.parametrize("vals", [[], [0.0], [1.0, 1.0, 2.0], [8.0, 11.0, 20.0, 24.0]])
@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32, pl.Int32, pl.Int64, pl.UInt64])
def test_seeded_numeric_equivalence(vals: list[float], dtype: pl.DataType) -> None:
    rng = random.Random(983)
    pts: list[int | None] = [rng.choice([None, -2, 0, 1, 3]) for _ in range(len(vals) + 1)]
    values: list[int | float | None] = [None, 0, 1, 2, 8, 11, 20, 24]
    values += [rng.randint(0, 30) for _ in range(500)]
    if dtype.is_float():
        values += [math.nan, math.inf, -math.inf, 1.0000001192092896]
    x = pl.Series("v", values, dtype=dtype)
    assert_series_equal(
        map_vals(pts, vals)(x), map_vals_loop_oracle(pts, vals)(x), check_exact=True
    )


def test_float32_threshold_compares_at_float64_precision() -> None:
    x = pl.Series("v", [1.0, 1.0000001192092896], dtype=pl.Float32)
    actual = map_vals([0, 1], [1.00000006])(x)
    assert actual.to_list() == [0, 1]


@pytest.mark.parametrize(
    "x,vals",
    [
        (pl.Series("v", [2**53 - 1, 2**53, 2**53 + 1]), [float(2**53)]),
        (pl.Series("v", [-(2**53) - 1, -(2**53), -(2**53) + 1]), [float(-(2**53))]),
        (pl.Series("v", [2**64 - 2, 2**64 - 1], dtype=pl.UInt64), [2**64 - 1]),
    ],
)
def test_large_integer_comparisons_keep_python_precision(x: pl.Series, vals: list[float]) -> None:
    pts: list[int | None] = [0, 1]
    assert_series_equal(map_vals(pts, vals)(x), map_vals_loop_oracle(pts, vals)(x))


@pytest.mark.parametrize(
    "x,pts,vals",
    [
        (pl.Series("v", [], dtype=pl.Float64), [1, 2], [0.0]),
        (pl.Series("v", [None, None], dtype=pl.Null), [1, 2], [0.0]),
        (pl.Series("v", ["a", None], dtype=pl.String), [1], []),
        (pl.Series("v", [0.0, 1.0, math.nan]), [1, 2, 3], [math.nan, 1.0]),
        (pl.Series("v", [0, 1, 2]), [1, 2, 3], [2.0, 1.0]),
    ],
)
def test_empty_and_unusual_inputs(x: pl.Series, pts: list[int | None], vals: list[float]) -> None:
    assert_series_equal(map_vals(pts, vals)(x), map_vals_loop_oracle(pts, vals)(x))


def _score_tables(names: list[str]) -> dict[str, IdTable | TsTable]:
    observations: dict[str, list[float | str | bool | None]] = {
        "hr": [40.0, 50.0, 91.0, None, 130.0],
        "temp": [34.9, 35.0, 36.2, 38.4, 39.1],
        "resp": [8.0, 11.0, 20.0, 24.0, 30.0],
        "o2sat": [90.0, 92.0, 94.0, 95.0, 97.0],
        "sbp": [69.0, 90.0, 100.0, 199.0, 220.0],
        "avpu": ["A", "V", "P", "U", None],
        "supp_o2": [True, False, None, True, False],
    }
    tables: dict[str, IdTable | TsTable] = {}
    for name in names:
        df = pl.DataFrame(
            {
                "stay_id": [1] * 5,
                "charttime": [timedelta(hours=i) for i in range(5)],
                name: observations[name],
            }
        )
        tables[name] = TsTable(
            df, id_vars=["stay_id"], index_var="charttime", interval=timedelta(hours=1)
        )
    return tables


@pytest.mark.parametrize(
    "callback,names",
    [
        (cc.news_score, ["hr", "avpu", "supp_o2", "o2sat", "temp", "sbp", "resp"]),
        (cc.mews_score, ["hr", "avpu", "temp", "sbp", "resp"]),
    ],
    ids=["NEWS", "MEWS"],
)
def test_downstream_scores_match_loop_oracle(
    monkeypatch: pytest.MonkeyPatch,
    callback: Callable[..., TsTable | IdTable],
    names: list[str],
) -> None:
    tables = _score_tables(names)
    actual = callback(tables, interval=timedelta(hours=1))
    with monkeypatch.context() as patch:
        patch.setattr(ts_utils, "map_vals", map_vals_loop_oracle)
        expected = callback(tables, interval=timedelta(hours=1))
    assert isinstance(actual, TsTable)
    assert isinstance(expected, TsTable)
    assert actual.df.height == 5
    assert_frame_equal(actual.df, expected.df, check_exact=True)
