"""Error paths and degraded rebuilds of the table classes and merge helpers.

Covers the validation errors raised by ``IdTable`` / ``TsTable`` / ``WinTable``
construction, the ``_reconstruct`` fallbacks when a polars operation drops
metadata columns, and the argument checks of ``_merge_two`` / ``_merge_patid``
and ``standardize_time_names``.
"""

from __future__ import annotations

from datetime import timedelta
from typing import cast

import polars as pl
import pytest

from pricu.core.merge import _drop_sub_cols, _merge_patid, _merge_tables, _merge_two
from pricu.core.tables import (
    IdTable,
    TsTable,
    WinTable,
    standardize_time_names,
    wrap_callback_result,
)

H = timedelta(hours=1)
DUR_US = pl.Duration("us")


def _ts(ids: list[int], hours: list[int], val: list[float] | None = None) -> TsTable:
    df = pl.DataFrame(
        {
            "sid": ids,
            "t": [timedelta(hours=h) for h in hours],
            "val": val if val is not None else [float(h) for h in hours],
        },
        schema={"sid": pl.Int64, "t": DUR_US, "val": pl.Float64},
    )
    return TsTable(df, id_vars=["sid"], index_var="t", interval=H)


def _win() -> WinTable:
    df = pl.DataFrame(
        {
            "sid": [1, 1],
            "t": [timedelta(0), timedelta(hours=2)],
            "dur": [timedelta(hours=1), timedelta(hours=3)],
            "val": [1.0, 2.0],
        },
        schema={"sid": pl.Int64, "t": DUR_US, "dur": DUR_US, "val": pl.Float64},
    )
    return WinTable(df, id_vars=["sid"], index_var="t", dur_var="dur", interval=H)


# ── IdTable / TsTable / WinTable validation ─────────────────────────────────


class TestIdTableValidation:
    def test_rejects_non_frame_input(self) -> None:
        with pytest.raises(TypeError, match="Expected DataFrame or dict"):
            IdTable([1, 2, 3])  # type: ignore[arg-type, unused-ignore]

    def test_missing_id_var(self) -> None:
        with pytest.raises(ValueError, match="not in columns"):
            IdTable(pl.DataFrame({"a": [1]}), id_vars=["b"])

    def test_duplicate_id_vars(self) -> None:
        with pytest.raises(ValueError, match="must be unique"):
            IdTable(pl.DataFrame({"a": [1]}), id_vars=["a", "a"])

    def test_dict_input_defaults_to_first_column_as_id(self) -> None:
        tbl = IdTable({"x": [2, 1], "v": [0.5, 0.25]})
        assert tbl.id_vars == ["x"]


class TestTsTableValidation:
    def test_index_var_inferred_from_single_duration_column(self) -> None:
        df = pl.DataFrame(
            {"sid": [1, 1], "t": [timedelta(0), H]}, schema={"sid": pl.Int64, "t": DUR_US}
        )
        tbl = TsTable(df, id_vars=["sid"], interval=H)
        assert tbl.index_var == "t"

    def test_ambiguous_duration_columns_need_index_var(self) -> None:
        df = pl.DataFrame(
            {"sid": [1], "a": [timedelta(0)], "b": [H]},
            schema={"sid": pl.Int64, "a": DUR_US, "b": DUR_US},
        )
        with pytest.raises(ValueError, match="exactly one Duration column"):
            TsTable(df, id_vars=["sid"], interval=H)

    def test_index_var_not_in_columns(self) -> None:
        df = pl.DataFrame({"sid": [1], "t": [timedelta(0)]}, schema={"sid": pl.Int64, "t": DUR_US})
        with pytest.raises(ValueError, match="index_var 'u' not in columns"):
            TsTable(df, id_vars=["sid"], index_var="u", interval=H)

    def test_index_var_cannot_be_an_id_var(self) -> None:
        df = pl.DataFrame({"sid": [1], "t": [timedelta(0)]}, schema={"sid": pl.Int64, "t": DUR_US})
        with pytest.raises(ValueError, match="cannot be in id_vars"):
            TsTable(df, id_vars=["sid", "t"], index_var="t", interval=H)

    def test_times_off_the_interval_grid(self) -> None:
        df = pl.DataFrame(
            {"sid": [1, 1], "t": [timedelta(0), timedelta(minutes=30)]},
            schema={"sid": pl.Int64, "t": DUR_US},
        )
        with pytest.raises(ValueError, match="do not obey interval"):
            TsTable(df, id_vars=["sid"], index_var="t", interval=H)

    def test_interval_cannot_be_inferred_from_single_rows(self) -> None:
        df = pl.DataFrame(
            {"sid": [1, 2], "t": [timedelta(0), H]}, schema={"sid": pl.Int64, "t": DUR_US}
        )
        with pytest.raises(ValueError, match="Cannot infer interval"):
            TsTable(df, id_vars=["sid"], index_var="t")

    def test_interval_inferred_as_smallest_positive_step(self) -> None:
        df = pl.DataFrame(
            {"sid": [1, 1, 1], "t": [timedelta(0), timedelta(minutes=30), 3 * H]},
            schema={"sid": pl.Int64, "t": DUR_US},
        )
        assert TsTable(df, id_vars=["sid"], index_var="t").interval == timedelta(minutes=30)


class TestWinTableValidation:
    def _df(self, **extra: pl.Series) -> pl.DataFrame:
        df = pl.DataFrame({"sid": [1], "t": [timedelta(0)]}, schema={"sid": pl.Int64, "t": DUR_US})
        return df.with_columns(**extra) if extra else df

    def test_dur_var_inferred(self) -> None:
        df = self._df(d=pl.Series([H], dtype=DUR_US))
        tbl = WinTable(df, id_vars=["sid"], index_var="t", interval=H)
        assert tbl.dur_var == "d"

    def test_missing_duration_column(self) -> None:
        with pytest.raises(ValueError, match="non-index Duration column"):
            WinTable(self._df(), id_vars=["sid"], index_var="t", interval=H)

    def test_dur_var_not_in_columns(self) -> None:
        df = self._df(d=pl.Series([H], dtype=DUR_US))
        with pytest.raises(ValueError, match="dur_var 'x' not in columns"):
            WinTable(df, id_vars=["sid"], index_var="t", dur_var="x", interval=H)

    def test_dur_var_must_be_duration(self) -> None:
        df = self._df(d=pl.Series([1.0]))
        with pytest.raises(ValueError, match="must be Duration type"):
            WinTable(df, id_vars=["sid"], index_var="t", dur_var="d", interval=H)


# ── _reconstruct fallbacks via polars delegation ────────────────────────────


class TestReconstructDegrades:
    def test_ts_select_without_ids_returns_plain_frame(self) -> None:
        out = _ts([1, 1], [0, 1]).select("val")
        assert isinstance(out, pl.DataFrame)
        assert out["val"].to_list() == [0.0, 1.0]

    def test_win_drops_to_ts_then_id(self) -> None:
        win = _win()
        no_dur = win.drop("dur")
        assert type(no_dur) is TsTable
        assert no_dur.index_var == "t"
        no_time = win.drop(["dur", "t"])
        assert type(no_time) is IdTable
        assert no_time.id_vars == ["sid"]
        assert isinstance(win.select("val"), pl.DataFrame)

    def test_win_keeps_type_and_units_for_kept_columns(self) -> None:
        win = _win()
        win.units = {"val": "mg", "gone": "x"}
        out = win.filter(pl.col("val") > 1.0)
        assert isinstance(out, WinTable)
        assert out.dur_var == "dur"
        assert out.units == {"val": "mg"}
        assert len(out) == 1

    def test_failed_reconstruction_returns_raw_frame(self) -> None:
        tbl = _ts([1], [0])

        def boom(df: pl.DataFrame, **kwargs: object) -> None:
            raise ValueError("no")

        tbl._reconstruct = boom  # type: ignore[method-assign, assignment, unused-ignore]
        assert isinstance(tbl.select(["sid", "t"]), pl.DataFrame)
        assert isinstance(tbl[["sid", "t"]], pl.DataFrame)
        grouped = tbl.group_by("sid").agg(pl.col("val").sum())
        assert isinstance(grouped, pl.DataFrame)

    def test_group_by_wrapper_passes_through_attributes(self) -> None:
        tbl = _ts([1, 2], [0, 1])
        gb = tbl.group_by("sid")
        # a non-callable attribute of the underlying GroupBy is returned as-is
        assert gb.maintain_order is False
        out = gb.agg(pl.col("val").max())
        assert isinstance(out, IdTable)
        assert sorted(out.df["sid"].to_list()) == [1, 2]


class TestWrapCallbackResult:
    def test_typed_and_none_results_pass_through(self) -> None:
        src = _ts([1], [0])
        assert wrap_callback_result(None, src) is None
        assert wrap_callback_result(src, src) is src

    def test_bare_frame_rewrapped_with_source_metadata(self) -> None:
        src = _ts([1], [0])
        out = wrap_callback_result(src.df, src)
        assert isinstance(out, TsTable)
        assert out.index_var == "t"

    def test_other_values_pass_through(self) -> None:
        src = _ts([1], [0])
        assert wrap_callback_result([1, 2], src) == [1, 2]  # type: ignore[arg-type, unused-ignore]


class TestStandardizeTimeNames:
    def test_clash_with_existing_time_column(self) -> None:
        df = pl.DataFrame(
            {"sid": [1], "t": [timedelta(0)], "time": [1.0]},
            schema={"sid": pl.Int64, "t": DUR_US, "time": pl.Float64},
        )
        tbl = TsTable(df, id_vars=["sid"], index_var="t", interval=H)
        with pytest.raises(ValueError, match="already present"):
            standardize_time_names(tbl)

    def test_already_public_names_returns_same_object(self) -> None:
        df = pl.DataFrame(
            {"sid": [1], "time": [timedelta(0)]}, schema={"sid": pl.Int64, "time": DUR_US}
        )
        tbl = TsTable(df, id_vars=["sid"], index_var="time", interval=H)
        assert standardize_time_names(tbl) is tbl


# ── merge helpers ───────────────────────────────────────────────────────────


class TestMergeErrors:
    def test_all_empty_inputs_union_columns_as_null(self) -> None:
        a = _ts([], [], [])
        b = cast(TsTable, _ts([], [], []).rename({"val": "other"}))
        out = _merge_tables([a, b])
        assert len(out) == 0
        assert {"val", "other"} <= set(out.columns)
        assert out.schema["other"] == pl.Float64

    def test_no_shared_columns(self) -> None:
        left = IdTable(pl.DataFrame({"a": [1], "x": [1.0]}), id_vars=["a"])
        right = IdTable(pl.DataFrame({"b": [1], "y": [2.0]}), id_vars=["b"])
        with pytest.raises(ValueError, match="No shared meta_vars"):
            _merge_two(left, right)

    def test_id_merge_aligns_int_and_float_keys(self) -> None:
        left = IdTable(pl.DataFrame({"a": [1.0, 2.0], "x": [1.0, 2.0]}), id_vars=["a"])
        right = IdTable(pl.DataFrame({"a": [2, 3], "y": [5.0, 6.0]}), id_vars=["a"])
        out = _merge_two(left, right)
        assert out.schema["a"] == pl.Int64
        rows = {r["a"]: (r["x"], r["y"]) for r in out.df.iter_rows(named=True)}
        assert rows == {1: (1.0, None), 2: (2.0, 5.0), 3: (None, 6.0)}

    def test_mixed_id_and_ts_merge_on_shared_ids(self) -> None:
        ts = _ts([1, 1], [0, 1])
        ids = IdTable(pl.DataFrame({"sid": [1], "w": [70.0]}), id_vars=["sid"])
        out = _merge_two(ts, ids)
        assert isinstance(out, TsTable)
        assert out.df["w"].to_list() == [70.0, 70.0]

    def test_drop_sub_cols_noop_and_win(self) -> None:
        win = _win()
        assert _drop_sub_cols(win, ["absent"]) is win
        win.units = {"val": "mg"}
        out = _drop_sub_cols(win, ["val"])
        assert isinstance(out, WinTable)
        assert "val" not in out.columns
        assert out.units is None


class TestMergePatidErrors:
    def _tbl(self) -> IdTable:
        return IdTable(pl.DataFrame({"id": [1, 2, 3], "v": [1.0, 2.0, 3.0]}), id_vars=["id"])

    def test_multi_id_cohort_without_matching_column(self) -> None:
        cohort = IdTable(pl.DataFrame({"a": [1], "b": [2]}), id_vars=["a", "b"])
        with pytest.raises(ValueError, match="patient_ids IdTable has no 'id'"):
            _merge_patid(self._tbl(), cohort, "id")

    def test_multi_column_frame_without_matching_column(self) -> None:
        with pytest.raises(ValueError, match="patient_ids DataFrame has no 'id'"):
            _merge_patid(self._tbl(), pl.DataFrame({"a": [1], "b": [2]}), "id")

    def test_single_column_frame_renamed_by_position(self) -> None:
        out = _merge_patid(self._tbl(), pl.DataFrame({"stay": [3, 1]}), "id")
        assert out.df["id"].to_list() == [1, 3]

    def test_unsupported_cohort_type(self) -> None:
        with pytest.raises(TypeError, match="patient_ids must be"):
            _merge_patid(self._tbl(), {1, 2}, "id")  # type: ignore[arg-type, unused-ignore]

    def test_table_without_id_column(self) -> None:
        with pytest.raises(ValueError, match="table has no id column 'x'"):
            _merge_patid(self._tbl(), [1], "x")

    def test_incompatible_key_dtype(self) -> None:
        with pytest.raises(ValueError, match="incompatible"):
            _merge_patid(self._tbl(), ["not-a-number"], "id")
