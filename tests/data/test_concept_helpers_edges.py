"""Edge cases of the concept-loading helpers in ``pricu.data.concepts``.

Pure functions on synthetic frames: the cohort memo token, type coercion,
duplicate aggregation, aggregate resolution for recursive concepts, table
rebuilds and concept-callback resolution.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from pricu.config.models import ConceptConfig
from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data.callbacks.concept_callbacks import CONCEPT_CALLBACKS
from pricu.data.concepts import (
    _aggregate_duplicates,
    _detect_agg_function,
    _force_type,
    _patid_token,
    _rebuild_table,
    _resolve_aggregate,
    _resolve_concept_callback,
    _resolve_rec_aggregate,
    load_rec_concept,
)

H = timedelta(hours=1)
DUR_US = pl.Duration("us")


def _cfg(**kw: object) -> ConceptConfig:
    return ConceptConfig(name="c", description="d", **kw)  # type: ignore[arg-type]


class TestPatidToken:
    def test_equivalent_cohorts_share_a_token(self) -> None:
        frame = pl.DataFrame({"stay": [3, 1]})
        assert _patid_token(frame) == _patid_token(pl.Series([1, 3]))
        assert _patid_token(frame) == _patid_token([1, 3])
        assert _patid_token([1, 2]) != _patid_token([1, 3])

    def test_idtable_without_id_column_uses_first_column(self) -> None:
        tbl = IdTable(pl.DataFrame({"stay": [1, 3]}), id_vars=["stay"])
        tbl.id_vars = ["other"]
        assert _patid_token(tbl) == _patid_token([1, 3])

    def test_unknown_or_unhashable_cohort_disables_memo(self) -> None:
        # A fresh hashable token prevents memo reuse across calls.
        unknown = _patid_token({1, 2})  # type: ignore[arg-type]
        assert unknown != _patid_token({1, 2})  # type: ignore[arg-type]
        # an object column cannot be counted or hashed by polars
        opaque = pl.Series([object(), object()], dtype=pl.Object)
        first, second = _patid_token(opaque), _patid_token(opaque)
        assert first is not None
        assert first != second
        assert len({unknown, first, second}) == 3


class TestForceType:
    def test_list_column_is_kept(self) -> None:
        df = pl.DataFrame({"v": [["a", "b"]]})
        assert _force_type(df, "v", pl.String()).schema["v"] == pl.List(pl.String)

    def test_temporal_to_int_is_skipped(self) -> None:
        df = pl.DataFrame({"v": [datetime(2000, 1, 1)]})
        assert _force_type(df, "v", pl.Int64()).schema["v"] == pl.Datetime("us")

    def test_duration_to_float_gives_minutes(self) -> None:
        df = pl.DataFrame({"v": [timedelta(minutes=90), None]}, schema={"v": DUR_US})
        out = _force_type(df, "v", pl.Float64())
        assert out["v"].to_list() == [90.0, None]


class TestAggregation:
    def test_mixed_numeric_and_string_uses_numeric_rule(self) -> None:
        df = pl.DataFrame({"x": [1.0], "s": ["a"]})
        assert _detect_agg_function(df, ["x", "s"]) == "median"

    def test_truly_mixed_types_raise(self) -> None:
        df = pl.DataFrame({"x": [1.0], "b": [True]})
        with pytest.raises(ValueError, match="mixed data types"):
            _detect_agg_function(df, ["x", "b"])

    def test_meta_only_frame_is_deduplicated(self) -> None:
        df = pl.DataFrame({"id": [1, 1, 2], "t": [0, 0, 1]})
        out = _aggregate_duplicates(df, ["id", "t"], None)
        assert out.sort("id").rows() == [(1, 0), (2, 1)]

    def test_undetectable_mix_falls_back_to_first(self) -> None:
        df = pl.DataFrame({"id": [1, 1], "x": [1.0, 3.0], "b": [True, False]})
        out = _aggregate_duplicates(df, ["id"], None)
        assert out.rows() == [(1, 1.0, True)]

    def test_string_side_columns_dropped_for_numeric_rule(self) -> None:
        df = pl.DataFrame({"id": [1, 1], "x": [1.0, 3.0], "s": ["a", "b"]})
        out = _aggregate_duplicates(df, ["id"], None)
        assert out.columns == ["id", "x"]
        assert out["x"].to_list() == [2.0]

    def test_list_aggregate_resolves_to_autodetect(self) -> None:
        assert _resolve_aggregate(_cfg(aggregate=["sum", "max"]), None) is None

    @pytest.mark.parametrize(
        ("aggregate", "index", "expected"),
        [
            (None, 0, None),
            ("max", 1, "max"),
            ([["sum"], ["max"]], 0, "sum"),
            ([[False], [True]], 0, False),
            ([["a", "b"]], 0, None),
            ([[True]], 0, None),
            (["max"], 3, None),
        ],
    )
    def test_rec_aggregate_per_sub(self, aggregate: object, index: int, expected: object) -> None:
        assert _resolve_rec_aggregate(_cfg(aggregate=aggregate), None, index) == expected


class TestRebuildTable:
    def _win(self) -> WinTable:
        df = pl.DataFrame(
            {"id": [1], "t": [timedelta(0)], "d": [H], "v": [1.0]},
            schema={"id": pl.Int64, "t": DUR_US, "d": DUR_US, "v": pl.Float64},
        )
        return WinTable(df, id_vars=["id"], index_var="t", dur_var="d", interval=H)

    def test_win_without_duration_degrades_to_ts(self) -> None:
        win = self._win()
        out = _rebuild_table(win, win.df.drop("d"))
        assert type(out) is TsTable
        assert out.index_var == "t"

    def test_win_without_time_degrades_to_id(self) -> None:
        win = self._win()
        out = _rebuild_table(win, win.df.drop(["d", "t"]))
        assert type(out) is IdTable

    def test_id_table_keeps_units_of_kept_columns(self) -> None:
        tbl = IdTable(pl.DataFrame({"id": [1], "v": [1.0], "w": [2.0]}), id_vars=["id"])
        tbl.units = {"v": "kg", "w": "cm"}
        out = _rebuild_table(tbl, tbl.df.drop("w"))
        assert type(out) is IdTable
        assert out.units == {"v": "kg"}


class TestConceptCallbackResolution:
    def test_parameterised_callback_is_evaluated(self) -> None:
        assert "miiv_year_correction_callback" in CONCEPT_CALLBACKS
        cb = _resolve_concept_callback("miiv_year_correction_callback('_yrs', 'yrs')")
        sub = {
            name: IdTable(pl.DataFrame({"id": [1], name: [val]}), id_vars=["id"])
            for name, val in [("_admityear", 2150), ("_anchoryear", 2148), ("_yrs", 60)]
        }
        out = cb(sub)
        # the factory was called with both names: the result column is the second
        assert isinstance(out, IdTable)
        assert set(out.columns) == {"id", "yrs"}
        assert out.df["yrs"].to_list() == [62]

    def test_unknown_callback(self) -> None:
        with pytest.raises(ValueError, match="Failed to resolve concept callback"):
            _resolve_concept_callback("no_such_callback(1)")

    def test_non_callable_result(self) -> None:
        with pytest.raises(ValueError, match="did not evaluate to a callable"):
            _resolve_concept_callback("1 + 1")

    def test_rec_concept_needs_sub_concepts(self) -> None:
        with pytest.raises(ValueError, match="has no sub-concepts"):
            load_rec_concept("c", _cfg(class_="rec_cncpt"), env=None)  # type: ignore[arg-type]
