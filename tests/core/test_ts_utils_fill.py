"""Tests for NA-aware helpers in ``ts_utils``.

``replace_na_fill`` (bounded LOCF/NOCB), ``min_or_na`` and ``sum_na``.
"""

from __future__ import annotations

import polars as pl
import pytest

from pricu.core.ts_utils import min_or_na, replace_na_fill, sum_na


class TestReplaceNaFillUnbounded:
    def test_locf_fills_all_gaps_forward(self) -> None:
        s = pl.Series("x", [None, 1.0, None, None, 2.0, None])
        out = replace_na_fill(s, "locf")
        assert out.to_list() == [None, 1.0, 1.0, 1.0, 2.0, 2.0]

    def test_nocb_fills_all_gaps_backward(self) -> None:
        s = pl.Series("x", [None, 1.0, None, None, 2.0, None])
        out = replace_na_fill(s, "nocb")
        assert out.to_list() == [1.0, 1.0, 2.0, 2.0, 2.0, None]


class TestReplaceNaFillBounded:
    def test_locf_stops_after_max_n(self) -> None:
        s = pl.Series("x", [1.0, None, None, None, 5.0, None])
        out = replace_na_fill(s, "locf", 2)
        # The limit caps how many consecutive nulls after a value are filled.
        assert out.to_list() == [1.0, 1.0, 1.0, None, 5.0, 5.0]

    def test_locf_leading_nulls_stay_null(self) -> None:
        s = pl.Series("x", [None, None, 3.0])
        assert replace_na_fill(s, "locf", 5).to_list() == [None, None, 3.0]

    def test_nocb_stops_after_max_n(self) -> None:
        s = pl.Series("x", [None, None, None, 4.0, None])
        out = replace_na_fill(s, "nocb", 2)
        assert out.to_list() == [None, 4.0, 4.0, 4.0, None]

    def test_zero_steps_fills_nothing(self) -> None:
        s = pl.Series("x", [1.0, None, 2.0])
        assert replace_na_fill(s, "locf", 0).to_list() == [1.0, None, 2.0]

    def test_keeps_name_and_dtype(self) -> None:
        s = pl.Series("lact", [1, None, None], dtype=pl.Int32)
        out = replace_na_fill(s, "locf", 1)
        assert out.name == "lact"
        assert out.dtype == pl.Int32
        assert out.to_list() == [1, 1, None]


class TestMinOrNa:
    def test_ignores_nulls(self) -> None:
        assert min_or_na(pl.Series([3.0, None, 1.5])) == pytest.approx(1.5)

    def test_all_null_is_none(self) -> None:
        assert min_or_na(pl.Series([None, None], dtype=pl.Float64)) is None


class TestSumNa:
    def test_ignores_nulls(self) -> None:
        assert sum_na(pl.Series([1, None, 2])) == 3

    def test_all_null_is_none_not_zero(self) -> None:
        assert sum_na(pl.Series([None], dtype=pl.Int64)) is None
