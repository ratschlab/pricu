"""Synthetic unit tests for time-window concept callbacks.

Covers ``susp_inf``, ``supp_o2``, ``vent_window`` and the non-time-series path of
``_match_fio2`` (through ``pafi``). Inputs are small
hand-built tables with expectations based on the callback docstrings.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import polars as pl
import pytest

from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data.callbacks import concept_callbacks as cc

H = timedelta(hours=1)
MIN = timedelta(minutes=1)
ID = "stay_id"
T = "charttime"

SubTables = dict[str, IdTable | TsTable]


def _ts(
    name: str,
    rows: list[tuple[int, float, Any]],
    dtype: Any = pl.Float64,
    *,
    interval: timedelta = H,
    idx: str = T,
    id_dtype: Any = pl.Int64,
) -> TsTable:
    """Time series table from ``(id, hours, value)`` rows."""
    df = pl.DataFrame(
        {
            ID: [r[0] for r in rows],
            idx: [timedelta(hours=r[1]) for r in rows],
            name: [r[2] for r in rows],
        },
        schema={ID: id_dtype, idx: pl.Duration("us"), name: dtype},
    )
    return TsTable(df, id_vars=[ID], index_var=idx, interval=interval)


def _id(name: str, rows: list[tuple[int, Any]], dtype: Any = pl.Float64) -> IdTable:
    df = pl.DataFrame(
        {ID: [r[0] for r in rows], name: [r[1] for r in rows]},
        schema={ID: pl.Int64, name: dtype},
    )
    return IdTable(df, id_vars=[ID])


def _rows(tbl: IdTable | TsTable, col: str) -> list[tuple[int, float, Any]]:
    idx = tbl.index_var
    df = tbl.df.sort([ID, idx])
    return [
        (i, t.total_seconds() / 3600, v)
        for i, t, v in zip(df[ID].to_list(), df[idx].to_list(), df[col].to_list(), strict=True)
    ]


# ── susp_inf ─────────────────────────────────────────────────────────────


class TestBaseSuspInf:
    def test_different_index_names_and_id_dtypes(self) -> None:
        sub: SubTables = {
            "abx_ind": _ts(
                "abx_ind", [(1, 0, True)], pl.Boolean, idx="starttime", id_dtype=pl.Int32
            ),
            "samp": _ts("samp", [(1, 10, True)], pl.Boolean),
        }
        out = cc.susp_inf(sub)
        assert isinstance(out, TsTable)
        # the result uses the sampling table's time column and the antibiotic time
        assert out.index_var == T
        assert out.df[ID].dtype == pl.Int64
        assert _rows(out, "susp_inf") == [(1, 0.0, True)]


# ── supp_o2 (base) ───────────────────────────────────────────────────────


class TestBaseSuppO2:
    def test_time_series_vent_window_with_other_index(self) -> None:
        vent = _ts("vent_window", [(1, 0, True)], pl.Boolean, idx="starttime")
        fio2 = _ts("fio2", [(1, 1, 21.0), (1, 2, 40.0)])
        out = cc.supp_o2({"vent_window": vent, "fio2": fio2})
        assert isinstance(out, TsTable)
        assert set(out.columns) == {ID, T, "supp_o2"}
        assert _rows(out, "supp_o2") == [(1, 0.0, True), (1, 1.0, False), (1, 2.0, True)]

    def test_id_table_fio2(self) -> None:
        vent = _id("vent_window", [(1, True)], pl.Boolean)
        fio2 = _id("fio2", [(1, 21.0), (2, 50.0), (3, 21.0)])
        out = cc.supp_o2({"vent_window": vent, "fio2": fio2})
        assert isinstance(out, IdTable)
        got = dict(zip(out.df[ID].to_list(), out.df["supp_o2"].to_list(), strict=True))
        assert got == {1: True, 2: True, 3: False}


# ── vent_window ──────────────────────────────────────────────────────────


def _vw(
    *,
    start: TsTable | IdTable | None = None,
    end: TsTable | None = None,
    mech: TsTable | None = None,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    sub: SubTables = {
        "vent_start": start if start is not None else _ts("vent_start", [], pl.Boolean),
        "vent_end": end if end is not None else _ts("vent_end", [], pl.Boolean),
        "mech_vent": mech if mech is not None else _ts("mech_vent", [], pl.String),
    }
    return cc.vent_window(sub, interval=interval)


class TestVentWindow:
    def test_mech_vent_series_rebinned(self) -> None:
        mech = _ts(
            "mech_vent", [(1, 0, "inv"), (1, 0.5, "inv"), (1, 1.5, None)], pl.String, interval=MIN
        )
        out = _vw(mech=mech, interval=H)
        assert isinstance(out, TsTable)
        assert out.interval == H
        assert "mech_vent" not in out.columns
        # a missing mech_vent value is not ventilation
        assert sorted(_rows(out, "vent_window")) == [
            (1, 0.0, True),
            (1, 0.0, True),
            (1, 1.0, False),
        ]

    def test_mech_vent_series_without_interval(self) -> None:
        mech = _ts("mech_vent", [(1, 2, "inv")], pl.String)
        out = _vw(mech=mech)
        assert _rows(out, "vent_window") == [(1, 2.0, True)]

    def test_start_only_uses_match_window(self) -> None:
        start = _ts("vent_start", [(1, 1, True), (1, 3, False)], pl.Boolean)
        out = _vw(start=start)
        assert isinstance(out, WinTable)
        assert out.dur_var == "vent_dur"
        df = out.df
        assert df[T].to_list() == [H]
        assert df["vent_dur"].to_list() == [timedelta(hours=6)]
        assert df["vent_window"].to_list() == [True]

    def test_start_only_rebinned_to_final_interval(self) -> None:
        start = _ts("vent_start", [(1, 1.5, True), (1, 1.75, True)], pl.Boolean, interval=MIN)
        out = cc.vent_window(
            {
                "vent_start": start,
                "vent_end": _ts("vent_end", [], pl.Boolean, interval=MIN),
                "mech_vent": _ts("mech_vent", [], pl.String, interval=MIN),
            },
            interval=H,
            match_win=timedelta(minutes=150),
        )
        assert isinstance(out, WinTable)
        assert out.interval == H
        # The starts share a bin and the duration is floored to whole hours.
        assert out.df[T].to_list() == [H]
        assert out.df["vent_dur"].to_list() == [2 * H]

    def test_start_only_id_table(self) -> None:
        start = _id("vent_start", [(1, True)], pl.Boolean)
        out = _vw(start=start)
        assert isinstance(out, IdTable)
        assert set(out.columns) == {ID, "vent_window"}
        assert out.df["vent_window"].to_list() == [True]

    def test_no_true_starts_gives_empty_window_table(self) -> None:
        start = _ts("vent_start", [(1, 0, False)], pl.Boolean)
        end = _ts("vent_end", [(1, 2, True)], pl.Boolean)
        out = _vw(start=start, end=end, interval=2 * H)
        assert isinstance(out, WinTable)
        assert len(out) == 0
        assert out.interval == 2 * H
        assert out.df["vent_dur"].dtype == pl.Duration("us")

    def test_all_empty_falls_back_to_empty_series(self) -> None:
        out = _vw(interval=2 * H)
        assert isinstance(out, TsTable)
        assert len(out) == 0
        assert out.interval == 2 * H
        assert "vent_window" in out.columns
        assert not {"vent_start", "vent_end", "mech_vent"} & set(out.columns)


@pytest.mark.parametrize("dtypes", [(pl.Float64, pl.Int64), (pl.Int64, pl.Float64)])
def test_pafi_with_ids_stored_as_floats(dtypes: tuple[Any, Any]) -> None:
    sub: SubTables = {
        "po2": _ts("po2", [(1, 0, 80.0), (2, 0, 60.0)], id_dtype=dtypes[0]),
        "fio2": _ts("fio2", [(1, 0, 40.0), (2, 0, 60.0)], id_dtype=dtypes[1]),
    }
    out = cc.pafi(sub).df
    assert dict(out.select(ID, "pafi").iter_rows()) == pytest.approx({1: 200.0, 2: 100.0})


# ── _match_fio2 on non time-series tables (via pafi) ─────────────────────


class TestPafiIdTables:
    def test_missing_fio2_defaults_to_room_air(self) -> None:
        sub: SubTables = {
            "po2": _id("po2", [(1, 80.0), (2, 42.0)]),
            "fio2": _id("fio2", [(1, 40.0)]),
        }
        out = cc.pafi(sub)
        assert isinstance(out, IdTable)
        got = dict(zip(out.df[ID].to_list(), out.df["pafi"].to_list(), strict=True))
        assert got == {1: pytest.approx(200.0), 2: pytest.approx(200.0)}

    def test_without_fix_missing_fio2_row_dropped(self) -> None:
        sub: SubTables = {
            "po2": _id("po2", [(1, 80.0), (2, 42.0)]),
            "fio2": _id("fio2", [(1, 40.0)]),
        }
        out = cc.pafi(sub, fix_na_fio2=False)
        assert out.df[ID].to_list() == [1]
