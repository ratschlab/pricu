"""Unit tests for ``pricu.core.merge`` — wide-merge and cohort-filter helpers.

Covers the table-algebra functions (``_merge_tables`` / ``_merge_two`` /
``_rebuild`` / ``_drop_sub_cols``), the ``_merge_patid`` cohort filter, and their
use in the ``concept_callbacks`` package.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl
import pytest

from pricu.core.merge import (
    _drop_sub_cols,
    _merge_patid,
    _merge_tables,
    _merge_two,
    _rebuild,
)
from pricu.core.tables import IdTable, TsTable, WinTable

H = timedelta(hours=1)
DUR_US = pl.Duration("us")


def _id(ids: list[int], **cols: list) -> IdTable:
    data = {"sid": ids, **cols}
    return IdTable(pl.DataFrame(data), id_vars=["sid"])


def _ts(ids: list[int], times: list[timedelta], **cols: list) -> TsTable:
    df = pl.DataFrame(
        {"sid": ids, "t": times, **cols},
        schema={"sid": pl.Int64, "t": DUR_US, **dict.fromkeys(cols, pl.Float64)},
    )
    return TsTable(df, id_vars=["sid"], index_var="t", interval=H)


# ---------------------------------------------------------------------------
# Import identity — callback topic modules use the core objects directly.
# ---------------------------------------------------------------------------
def test_shim_identity() -> None:
    from pricu.data.callbacks.concept_callbacks import _common, basic

    assert _common._merge_tables is _merge_tables
    assert basic._rebuild is _rebuild
    assert basic._drop_sub_cols is _drop_sub_cols


# ---------------------------------------------------------------------------
# _merge_patid
# ---------------------------------------------------------------------------
class TestMergePatid:
    def test_none_is_identity(self) -> None:
        tbl = _id([1, 2, 3], v=[1.0, 2.0, 3.0])
        assert _merge_patid(tbl, None, "sid") is tbl

    def test_list_cohort_inner_joins(self) -> None:
        out = _merge_patid(_id([1, 2, 3, 4], v=[1.0, 2.0, 3.0, 4.0]), [1, 3], "sid")
        assert sorted(out.df["sid"].to_list()) == [1, 3]

    def test_series_cohort(self) -> None:
        out = _merge_patid(_id([1, 2, 3], v=[1.0, 2.0, 3.0]), pl.Series([2]), "sid")
        assert out.df["sid"].to_list() == [2]

    def test_idtable_cohort(self) -> None:
        cohort = _id([1, 3])
        out = _merge_patid(_id([1, 2, 3], v=[1.0, 2.0, 3.0]), cohort, "sid")
        assert sorted(out.df["sid"].to_list()) == [1, 3]

    def test_dataframe_cohort_named_col(self) -> None:
        cohort = pl.DataFrame({"sid": [2, 3], "extra": ["x", "y"]})
        out = _merge_patid(_id([1, 2, 3], v=[1.0, 2.0, 3.0]), cohort, "sid")
        assert sorted(out.df["sid"].to_list()) == [2, 3]
        assert "extra" not in out.df.columns  # only the id column is used

    def test_single_col_dataframe_joins_by_position(self) -> None:
        cohort = pl.DataFrame({"other_name": [1, 2]})
        out = _merge_patid(_id([1, 2, 3], v=[1.0, 2.0, 3.0]), cohort, "sid")
        assert sorted(out.df["sid"].to_list()) == [1, 2]

    def test_missing_ids_yield_empty(self) -> None:
        out = _merge_patid(_id([1, 2, 3], v=[1.0, 2.0, 3.0]), [999], "sid")
        assert out.df.height == 0
        assert out.df.columns == ["sid", "v"]  # schema intact

    def test_duplicate_cohort_ids_do_not_multiply(self) -> None:
        out = _merge_patid(_id([1, 2], v=[1.0, 2.0]), [1, 1, 2, 2], "sid")
        assert out.df.height == 2  # duplicate cohort keys preserve source row multiplicity

    def test_cohort_superset(self) -> None:
        out = _merge_patid(_id([1, 2, 3], v=[1.0, 2.0, 3.0]), list(range(1, 11)), "sid")
        assert sorted(out.df["sid"].to_list()) == [1, 2, 3]

    def test_dtype_mismatch_coerced(self) -> None:
        """Float cohort keys are coerced to the table's Int64 id dtype."""
        out = _merge_patid(_id([1, 2, 3], v=[1.0, 2.0, 3.0]), [1.0, 2.0], "sid")
        assert sorted(out.df["sid"].to_list()) == [1, 2]

    def test_preserves_table_type(self) -> None:
        ts = _ts([1, 2, 3], [H, H, H], hr=[60.0, 70.0, 80.0])
        out = _merge_patid(ts, [1, 2], "sid")
        assert isinstance(out, TsTable)
        assert out.index_var == "t" and out.interval == H

    def test_empty_cohort_list(self) -> None:
        out = _merge_patid(_id([1, 2], v=[1.0, 2.0]), [], "sid")
        assert out.df.height == 0

    def test_unknown_type_raises(self) -> None:
        with pytest.raises(TypeError):
            _merge_patid(_id([1], v=[1.0]), 42, "sid")  # type: ignore[arg-type]

    def test_idtable_cohort_without_id_col_and_compound_id_raises(self) -> None:
        """Require a matching ``id_col`` for a cohort ``IdTable`` with a compound ID."""
        cohort_df = pl.DataFrame({"subject_id": [1, 2], "hadm_id": [10, 20]})
        cohort = IdTable(cohort_df, id_vars=["subject_id", "hadm_id"])
        with pytest.raises(ValueError, match="no 'stay_id' column"):
            _merge_patid(_id([1, 2], v=[1.0, 2.0]), cohort, "stay_id")

    def test_idtable_cohort_single_id_renames_by_position(self) -> None:
        """Align a cohort ``IdTable`` with a single ID by position, as in ricu."""
        cohort = IdTable(pl.DataFrame({"subject_id": [1, 3]}), id_vars=["subject_id"])
        # Rename the single cohort key to the table's id_col before filtering.
        out = _merge_patid(_id([1, 2, 3], v=[1.0, 2.0, 3.0]), cohort, "sid")
        assert sorted(out.df["sid"].to_list()) == [1, 3]


# ---------------------------------------------------------------------------
# _merge_two
# ---------------------------------------------------------------------------
class TestMergeTwo:
    def test_ts_x_ts(self) -> None:
        left = _ts([1, 1], [timedelta(0), H], hr=[60.0, 61.0])
        right = _ts([1, 1], [timedelta(0), H], map=[80.0, 81.0])
        out = _merge_two(left, right)
        assert isinstance(out, TsTable)
        assert {"hr", "map"}.issubset(out.df.columns)
        assert out.df.height == 2

    def test_ts_x_id_broadcasts_and_keeps_null_index(self) -> None:
        """Broadcast static values across time rows and retain ID-only rows."""
        ts = _ts([1, 1, 2], [timedelta(0), H, timedelta(0)], hr=[60.0, 61.0, 70.0])
        idt = _id([1, 2, 3], age=[50.0, 60.0, 70.0])
        out = _merge_two(ts, idt)
        assert isinstance(out, TsTable)
        # Broadcast age across the stay's time rows.
        s1 = out.df.filter(pl.col("sid") == 1)
        assert s1["age"].to_list() == [50.0, 50.0]
        # An ID-only row keeps a null time index.
        s3 = out.df.filter(pl.col("sid") == 3)
        assert s3.height == 1 and s3["t"].to_list() == [None]

    def test_id_x_id(self) -> None:
        out = _merge_two(_id([1, 2], age=[1.0, 2.0]), _id([1, 2], sex=[0.0, 1.0]))
        assert isinstance(out, IdTable) and not isinstance(out, TsTable)
        assert {"age", "sex"}.issubset(out.df.columns)

    def test_units_propagate_through_merge(self) -> None:
        """Each operand's ``units`` dict must survive into the merged table."""
        left = _ts([1, 1], [timedelta(0), H], hr=[60.0, 61.0])
        right = _ts([1, 1], [timedelta(0), H], map=[80.0, 81.0])
        left.units = {"hr": "/min"}
        right.units = {"map": "mm_hg"}
        out = _merge_two(left, right)
        assert out.units == {"hr": "/min", "map": "mm_hg"}

    def test_units_collision_left_wins(self) -> None:
        """When both sides annotate the same column, the accumulating left wins."""
        left = _ts([1], [H], hr=[60.0])
        right = _ts([1], [H], hr=[61.0])
        left.units = {"hr": "/min"}
        right.units = {"hr": "bpm"}
        # _merge_two drops the conflicting right-side data column; units stay left.
        out = _merge_two(left, right)
        assert out.units == {"hr": "/min"}

    def test_idtable_bin_mode_preserved_through_merge(self) -> None:
        from pricu.core.tables import BinMode

        left = _id([1, 2], v=[1.0, 2.0])
        right = _id([1, 2], w=[3.0, 4.0])
        left.bin_mode = BinMode.RIGHT
        right.bin_mode = BinMode.RIGHT
        out = _merge_two(left, right)
        assert isinstance(out, IdTable) and not isinstance(out, TsTable)
        assert out.bin_mode == BinMode.RIGHT

    def test_idtable_bin_mode_mismatch_raises(self) -> None:
        from pricu.core.tables import BinMode

        left = _id([1, 2], v=[1.0, 2.0])
        right = _id([1, 2], w=[3.0, 4.0])
        left.bin_mode = BinMode.LEFT
        right.bin_mode = BinMode.RIGHT
        with pytest.raises(ValueError, match="different bin_mode"):
            _merge_two(left, right)

    def test_idtable_bin_mode_one_side_none_inherits_other(self) -> None:
        """A pure-id operand with no bin_mode tag inherits the other side's mode."""
        from pricu.core.tables import BinMode

        left = _id([1, 2], v=[1.0, 2.0])  # bin_mode=None (default)
        right = _id([1, 2], w=[3.0, 4.0])
        right.bin_mode = BinMode.RIGHT
        out = _merge_two(left, right)
        assert out.bin_mode == BinMode.RIGHT

    def test_units_dropped_by_drop_sub_cols(self) -> None:
        from pricu.core.merge import _drop_sub_cols

        ts = _ts([1], [H], a=[1.0], b=[2.0])
        ts.units = {"a": "u_a", "b": "u_b"}
        out = _drop_sub_cols(ts, ["a"])
        assert out.units == {"b": "u_b"}

    def test_units_filtered_by_rebuild(self) -> None:
        ts = _ts([1], [H], a=[1.0], b=[2.0])
        ts.units = {"a": "u_a", "b": "u_b"}
        out = _rebuild(ts, ts.df.drop("a"))
        assert out.units == {"b": "u_b"}

    def test_mismatched_bin_mode_raises(self) -> None:
        """Raise when time series tables have different ``bin_mode`` values."""
        from pricu.core.tables import BinMode

        left_df = pl.DataFrame(
            {"sid": [1], "t": [timedelta(0)], "hr": [60.0]},
            schema={"sid": pl.Int64, "t": DUR_US, "hr": pl.Float64},
        )
        right_df = pl.DataFrame(
            {"sid": [1], "t": [timedelta(0)], "map": [80.0]},
            schema={"sid": pl.Int64, "t": DUR_US, "map": pl.Float64},
        )
        left = TsTable(left_df, id_vars=["sid"], index_var="t", interval=H, bin_mode=BinMode.LEFT)
        right = TsTable(
            right_df, id_vars=["sid"], index_var="t", interval=H, bin_mode=BinMode.RIGHT
        )
        with pytest.raises(ValueError, match="different bin_mode"):
            _merge_two(left, right)

    def test_matching_right_bin_mode_propagates(self) -> None:
        """Merging two ``RIGHT``-binned time series tables preserves that mode."""
        from pricu.core.tables import BinMode

        left = TsTable(
            pl.DataFrame(
                {"sid": [1], "t": [timedelta(0)], "hr": [60.0]},
                schema={"sid": pl.Int64, "t": DUR_US, "hr": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="t",
            interval=H,
            bin_mode=BinMode.RIGHT,
        )
        right = TsTable(
            pl.DataFrame(
                {"sid": [1], "t": [timedelta(0)], "map": [80.0]},
                schema={"sid": pl.Int64, "t": DUR_US, "map": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="t",
            interval=H,
            bin_mode=BinMode.RIGHT,
        )
        out = _merge_two(left, right)
        assert isinstance(out, TsTable) and out.bin_mode == BinMode.RIGHT
        assert {"hr", "map"}.issubset(out.df.columns)

    def test_equal_times_alone_do_not_merge(self) -> None:
        left = _ts([1], [H], hr=[60.0])
        df = _ts([1], [H], map=[80.0]).df.rename({"sid": "other_id"})
        right = TsTable(df, id_vars=["other_id"], index_var="t", interval=H)
        with pytest.raises(ValueError, match="No shared id"):
            _merge_two(left, right)

    def test_index_var_name_alignment(self) -> None:
        """ts tables with different index_var names are aligned before join."""
        left = TsTable(
            pl.DataFrame(
                {"sid": [1], "ta": [timedelta(0)], "hr": [60.0]},
                schema={"sid": pl.Int64, "ta": DUR_US, "hr": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="ta",
            interval=H,
        )
        right = TsTable(
            pl.DataFrame(
                {"sid": [1], "tb": [timedelta(0)], "map": [80.0]},
                schema={"sid": pl.Int64, "tb": DUR_US, "map": pl.Float64},
            ),
            id_vars=["sid"],
            index_var="tb",
            interval=H,
        )
        out = _merge_two(left, right)
        assert out.df.height == 1  # aligned on the (renamed) single time index
        assert {"hr", "map"}.issubset(out.df.columns)


# ---------------------------------------------------------------------------
# _merge_tables
# ---------------------------------------------------------------------------
class TestMergeTables:
    def test_single_table_passthrough(self) -> None:
        ts = _ts([1], [H], hr=[60.0])
        assert _merge_tables([ts]) is ts

    def test_multiple_ts(self) -> None:
        out = _merge_tables(
            [
                _ts([1, 2], [H, H], hr=[60.0, 70.0]),
                _ts([1, 2], [H, H], map=[80.0, 90.0]),
                _ts([1, 2], [H, H], glu=[5.0, 6.0]),
            ]
        )
        assert {"hr", "map", "glu"}.issubset(out.df.columns)
        assert out.df.height == 2

    def test_empty_table_contributes_null_column(self) -> None:
        empty = _ts([], [], lact=[])
        out = _merge_tables([_ts([1, 2], [H, H], hr=[60.0, 70.0]), empty])
        assert "lact" in out.df.columns
        assert out.df["lact"].null_count() == out.df.height

    # ---------------------------------------------------------------------------
    # _rebuild / _drop_sub_cols
    # ---------------------------------------------------------------------------
    @pytest.mark.parametrize("filled", [True, False])
    def test_only_values_of_an_empty_table_reach_the_result(self, filled: bool) -> None:
        """An empty input can have other id and time columns."""
        table = _ts([1], [H], hr=[60.0]) if filled else _ts([], [], hr=[])
        df = pl.DataFrame(
            schema={"other_id": pl.Int64, "index_var": DUR_US, "map": pl.Float64},
        )
        empty = TsTable(df, id_vars=["other_id"], index_var="index_var", interval=H)
        out = _merge_tables([table, empty])
        assert out.columns == ["sid", "t", "hr", "map"]
        assert out.df["map"].null_count() == len(out) == filled


class TestRebuild:
    def test_rebuild_preserves_tstable(self) -> None:
        ts = _ts([1, 2], [H, H], hr=[60.0, 70.0])
        out = _rebuild(ts, ts.df.with_columns(pl.lit(1.0).alias("x")))
        assert isinstance(out, TsTable)
        assert out.index_var == "t"

    def test_rebuild_wintable_degrades_when_dur_dropped(self) -> None:
        df = pl.DataFrame(
            {"sid": [1], "t": [timedelta(0)], "d": [H], "v": [1.0]},
            schema={"sid": pl.Int64, "t": DUR_US, "d": DUR_US, "v": pl.Float64},
        )
        wt = WinTable(df, id_vars=["sid"], index_var="t", interval=H, dur_var="d")
        out = _rebuild(wt, wt.df.drop("d"))
        assert isinstance(out, TsTable) and not isinstance(out, WinTable)

    def test_drop_sub_cols(self) -> None:
        ts = _ts([1], [H], a=[1.0], b=[2.0], c=[3.0])
        out = _drop_sub_cols(ts, ["a", "c"])
        assert "a" not in out.df.columns and "c" not in out.df.columns
        assert "b" in out.df.columns

    def test_rebuild_preserves_idtable_bin_mode(self) -> None:
        from pricu.core.merge import _rebuild
        from pricu.core.tables import BinMode

        tbl = _id([1, 2], v=[1.0, 2.0])
        tbl.bin_mode = BinMode.RIGHT
        out = _rebuild(tbl, tbl.df.with_columns(pl.lit(1.0).alias("x")))
        assert isinstance(out, IdTable) and not isinstance(out, TsTable)
        assert out.bin_mode == BinMode.RIGHT

    def test_drop_sub_cols_preserves_idtable_bin_mode(self) -> None:
        from pricu.core.tables import BinMode

        tbl = _id([1], a=[1.0], b=[2.0])
        tbl.bin_mode = BinMode.RIGHT
        out = _drop_sub_cols(tbl, ["a"])
        assert isinstance(out, IdTable) and not isinstance(out, TsTable)
        assert out.bin_mode == BinMode.RIGHT
        assert out.df.columns == ["sid", "b"]

    def test_merge_patid_preserves_bin_mode(self) -> None:
        from pricu.core.tables import BinMode

        tbl = _id([1, 2, 3], v=[1.0, 2.0, 3.0])
        tbl.bin_mode = BinMode.RIGHT
        out = _merge_patid(tbl, [1, 2], "sid")
        assert isinstance(out, IdTable)
        assert out.bin_mode == BinMode.RIGHT


# ---------------------------------------------------------------------------
# Row order of the pairwise full join (R's merge(all = TRUE) is keyed).
# ---------------------------------------------------------------------------
class TestMergeTwoOrder:
    def test_rows_sorted_by_key(self) -> None:
        left = _ts([2, 1, 2], [H, 2 * H, 0 * H], a=[1.0, 2.0, 3.0])
        right = _ts([3, 1, 2], [H, 0 * H, H], b=[4.0, 5.0, 6.0])
        out = _merge_two(left, right).df
        assert out["sid"].to_list() == [1, 1, 2, 2, 3]
        assert out["t"].to_list() == [0 * H, 2 * H, 0 * H, H, H]
        assert out["a"].to_list() == [None, 2.0, 3.0, 1.0, None]
        assert out["b"].to_list() == [5.0, None, None, 6.0, 4.0]

    def test_duplicate_keys_keep_left_then_right_order(self) -> None:
        left = _ts([1, 1], [H, H], a=[2.0, 1.0])
        right = _ts([1, 1], [H, H], b=[4.0, 3.0])
        out = _merge_two(left, right).df
        assert out["a"].to_list() == [2.0, 2.0, 1.0, 1.0]
        assert out["b"].to_list() == [4.0, 3.0, 4.0, 3.0]

    def test_independent_of_thread_count(self, tmp_path: pytest.TempPathFactory) -> None:
        """Row contents and order are stable across Polars thread counts and repeated runs."""
        import os
        import subprocess
        import sys
        from pathlib import Path

        import pricu

        code = (
            "import hashlib\n"
            "from datetime import timedelta\n"
            "import polars as pl\n"
            "from pricu.core.merge import _merge_two\n"
            "from pricu.core.tables import TsTable\n"
            "n = 200_000\n"
            "def ts(k, col):\n"
            "    df = pl.DataFrame({'sid': [(i * k) % 5_000 for i in range(n)],\n"
            "                       't': [timedelta(hours=(i * 7 + k) % 97) for i in range(n)],\n"
            "                       col: [float(i) for i in range(n)]})\n"
            "    df = df.unique(['sid', 't'], keep='first', maintain_order=True)\n"
            "    return TsTable(df, id_vars=['sid'], index_var='t', interval=timedelta(hours=1))\n"
            "out = _merge_two(ts(3, 'a'), ts(7, 'b')).df\n"
            "print(out.height, hashlib.sha256(str(out.hash_rows(seed=3).to_list()).encode())"
            ".hexdigest())\n"
        )
        script = Path(str(tmp_path)) / "merge_order.py"
        script.write_text(code)
        src = Path(pricu.__file__).parents[1]

        def run(threads: int) -> str:
            env = {**os.environ, "POLARS_MAX_THREADS": str(threads), "PYTHONPATH": str(src)}
            res = subprocess.run(
                [sys.executable, str(script)], env=env, capture_output=True, text=True, check=True
            )
            return res.stdout.strip()

        results = {run(1), run(8), run(8)}
        assert len(results) == 1, results
