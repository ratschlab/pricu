"""Edge cases of cohort filtering in ``_merge_patid`` and of the ``slide`` fast path.

Cohort keys are normalised before they are deduplicated, and ``slide`` dispatches its
fast path on function identity, not name. Synthetic data only.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import polars as pl
import pytest

from pricu.core import ts_utils
from pricu.core.merge import _merge_patid
from pricu.core.tables import IdTable, TsTable
from pricu.core.ts_utils import _slide_fast, max_or_na, min_or_na, slide, sum_na

H = timedelta(hours=1)


# --- cohort keys are cast to the table's id dtype before they are deduplicated


def _int_table() -> IdTable:
    return IdTable(pl.DataFrame({"id": [1, 1, 2, 3], "v": [10, 11, 20, 30]}), id_vars=["id"])


def test_merge_patid_spellings_collapsing_on_cast_do_not_duplicate_rows() -> None:
    # "1" and "01" are two spellings of the same id; after the cast to Int64
    # they are the same key and must not multiply the table's rows.
    out = _merge_patid(_int_table(), ["1", "01", "2"], "id")
    assert sorted(out.df["v"].to_list()) == [10, 11, 20]


def test_merge_patid_float_keys_collapsing_on_cast_do_not_duplicate_rows() -> None:
    out = _merge_patid(_int_table(), pl.Series("id", [1.0, 1.4, 2.0]), "id")
    assert sorted(out.df["v"].to_list()) == [10, 11, 20]


def test_merge_patid_string_ids_and_idtable_cohort() -> None:
    cohort = IdTable(pl.DataFrame({"id": ["1", "01", "3"]}), id_vars=["id"], validate=False)
    out = _merge_patid(_int_table(), cohort, "id")
    assert out.df["v"].to_list() == [10, 11, 30]


def test_merge_patid_keeps_all_rows_of_a_matching_id_in_order() -> None:
    # Several rows per id, interleaved, with two identical rows: every row of a
    # cohort id survives exactly once, in the table's own row order, however often
    # the id is repeated or spelled in the cohort.
    df = pl.DataFrame({"id": [2, 1, 2, 3, 1, 2, 2], "v": [7, 1, 5, 3, 4, 5, 9]})
    tbl = IdTable(df, id_vars=["id"], validate=False, _finalize=False)
    out = _merge_patid(tbl, ["2", "02", "2", "1", "01"], "id")
    expected = tbl.df.filter(pl.col("id").is_in([1, 2]))
    assert expected.height == 6
    assert out.df.equals(expected)


def test_merge_patid_tstable_keeps_subclass_and_rows() -> None:
    # Interleaved ids with an exact duplicate row; built unsorted (_finalize=False,
    # which _rebuild also uses), so the result must equal the filtered source rows.
    hours = [0, 0, 1, 0, 1, 1, 2]
    df = pl.DataFrame(
        {
            "id": [2, 1, 2, 3, 1, 2, 2],
            "t": [timedelta(hours=h) for h in hours],
            "v": [7, 1, 5, 3, 4, 5, 9],
        },
        schema_overrides={"t": pl.Duration("us")},
    )
    tbl = TsTable(df, id_vars=["id"], index_var="t", interval=H, validate=False, _finalize=False)
    out = _merge_patid(tbl, pl.Series("x", [1.0, 1.4, 2.0]), "id")
    expected = tbl.df.filter(pl.col("id").is_in([1, 2]))
    assert isinstance(out, TsTable)
    assert expected.height == 6
    assert out.df.equals(expected)


def test_merge_patid_plain_duplicates_control() -> None:
    # Control: exact duplicates in the key list (and in the table) already work.
    out = _merge_patid(_int_table(), [1, 1, 2], "id")
    assert sorted(out.df["v"].to_list()) == [10, 11, 20]


# --- slide fast path dispatches on identity, not __name__ ------------------


def _ts(vals: list[float]) -> TsTable:
    df = pl.DataFrame(
        {"id": [1] * len(vals), "t": [timedelta(hours=i) for i in range(len(vals))], "v": vals},
        schema={"id": pl.Int64, "t": pl.Duration("us"), "v": pl.Float64},
    )
    return TsTable(df, id_vars=["id"], index_var="t", interval=H)


def test_slide_reaches_the_fast_path_and_only_takes_it_for_the_reducers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public ``slide`` calls ``_slide_fast``: a real reducer uses it, a look-alike does not."""
    results: list[bool] = []
    real = ts_utils._slide_fast

    def spy(*args: Any, **kwargs: Any) -> pl.DataFrame | None:
        out = real(*args, **kwargs)
        results.append(out is not None)
        return out

    monkeypatch.setattr(ts_utils, "_slide_fast", spy)

    def lookalike(s: pl.Series) -> Any:
        return s.max()

    lookalike.__name__ = "max_or_na"
    slide(_ts([3.0, 1.0, 2.0]), {"v": max_or_na}, before=H)
    slide(_ts([3.0, 1.0, 2.0]), {"v": lookalike}, before=H)
    assert results == [True, False]


def test_slide_user_function_named_max_or_na_is_not_replaced() -> None:
    def max_or_na(s: pl.Series) -> Any:  # same name, different meaning
        return s.min()

    out = slide(_ts([3.0, 1.0, 2.0]), {"v": max_or_na}, before=H)
    # window [t - 1h, t]: [3], [3, 1], [1, 2] -> min = 3, 1, 1 (built-in max gives 3, 3, 2)
    assert out.df["v"].to_list() == [3.0, 1.0, 1.0]


def test_slide_user_function_named_sum_na_is_not_replaced() -> None:
    def sum_na(s: pl.Series) -> float:
        return float(len(s))

    out = slide(_ts([3.0, 1.0, 2.0]), {"v": sum_na}, before=H)
    assert out.df["v"].to_list() == [1.0, 2.0, 2.0]


def test_slide_user_function_named_min_or_na_is_not_replaced() -> None:
    def min_or_na(s: pl.Series) -> Any:
        return s.max()

    out = slide(_ts([3.0, 1.0, 2.0]), {"v": min_or_na}, before=H)
    assert out.df["v"].to_list() == [3.0, 3.0, 2.0]


def test_slide_fast_path_only_for_the_module_reducers() -> None:
    def max_or_na_like(s: pl.Series) -> Any:
        return s.max()

    max_or_na_like.__name__ = "max_or_na"
    df = _ts([3.0, 1.0, 2.0]).df
    assert _slide_fast(df, ["id"], "t", {"v": max_or_na_like}, H) is None
    for fn in (max_or_na, min_or_na, sum_na):
        assert _slide_fast(df, ["id"], "t", {"v": fn}, H) is not None
