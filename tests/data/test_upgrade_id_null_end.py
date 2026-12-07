"""Synthetic tests for ``_change_id`` rolling upgrade with missing window ends.

R's ``upgrade_id.ts_tbl()`` assigns each row to a target window with
``map[x, on = c(id, time), roll = -Inf, rollends = TRUE]``.  In data.table a
missing end (e.g. a MIMIC-III ``icustays`` row with null ``outtime``) sorts
before every finite end.  Such a window never captures a row through the
forward roll, but when *all* windows of a source id have missing ends,
``rollends`` still assigns every row of that id to the last of them.

The expected assignments below were checked against data.table 1.x with
CRAN ricu 0.6.3's join expression on the same synthetic maps.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl
import pytest

from pricu.config.models import IdLevelConfig, SourceConfig
from pricu.data import concepts as concepts_mod

_SRC_CFG = SourceConfig(
    name="synthetic",
    id_cfg={
        "patient": IdLevelConfig(id="pid", position=1, start="dob", end="dod", table="pat"),
        "hadm": IdLevelConfig(id="hid", position=2, start="admit", end="disch", table="adm"),
        "icustay": IdLevelConfig(id="sid", position=3, start="intime", end="outtime", table="icu"),
    },
    tables={},
)


def _mins(values: list[int | None]) -> pl.Series:
    return pl.Series(
        [None if v is None else timedelta(minutes=v) for v in values],
        dtype=pl.Duration("us"),
    )


def _id_map(
    hid: list[int], sid: list[int], shift: list[int], end: list[int | None]
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "hid": hid,
            "sid": sid,
            "__shift__": _mins(list(shift)),
            "__end__": _mins(end),
        }
    )


def _upgrade(
    monkeypatch: pytest.MonkeyPatch, id_map: pl.DataFrame, data: pl.DataFrame
) -> pl.DataFrame:
    # Another admission with a finite window: the rolling path is only taken
    # when at least one window end is known.
    filler = _id_map([99], [999], [0], [50])
    full_map = pl.concat([id_map, filler])
    monkeypatch.setattr(concepts_mod, "_build_id_map", lambda *a, **k: full_map)
    out = concepts_mod._change_id(
        data,
        source_id_var="hid",
        target_id_var="sid",
        time_vars=["t"],
        env=None,  # type: ignore[arg-type]
        adapter=None,  # type: ignore[arg-type]
        src_cfg=_SRC_CFG,
        index_var="t",
    )
    return out.sort("val")


def _data(hid: int, times: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {"hid": [hid] * len(times), "t": _mins(list(times)), "val": list(range(len(times)))}
    )


_TIMES = [-5, 5, 15, 25, 100]


def test_single_window_with_missing_end_keeps_all_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The only window of an admission has a null end: R keeps every row."""
    id_map = _id_map([1], [10], [3], [None])
    out = _upgrade(monkeypatch, id_map, _data(1, _TIMES))

    assert out.height == len(_TIMES)
    assert out["sid"].to_list() == [10] * len(_TIMES)
    # Times are re-expressed relative to the window start (t - shift).
    assert out["t"].to_list() == [timedelta(minutes=t - 3) for t in _TIMES]


def test_missing_end_window_ignored_when_finite_window_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """data.table case: windows (NA, 20) -> every row goes to the finite one."""
    id_map = _id_map([1, 1], [10, 11], [0, 0], [None, 20])
    out = _upgrade(monkeypatch, id_map, _data(1, _TIMES))
    assert out["sid"].to_list() == [11] * len(_TIMES)


def test_missing_end_between_finite_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """data.table case: windows (10, NA, 20) -> NA window never selected."""
    id_map = _id_map([1, 1, 1], [10, 11, 12], [0, 0, 0], [10, None, 20])
    out = _upgrade(monkeypatch, id_map, _data(1, _TIMES))
    assert out["sid"].to_list() == [10, 10, 12, 12, 12]


def test_all_windows_missing_end_pick_last_in_id_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """data.table case: two NA-end windows -> rollends picks the last (by id)."""
    id_map = _id_map([1, 1], [11, 10], [0, 0], [None, None])
    out = _upgrade(monkeypatch, id_map, _data(1, _TIMES))
    assert out["sid"].to_list() == [11] * len(_TIMES)


def test_unmapped_source_id_still_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows whose source id has no window at all are still dropped."""
    id_map = _id_map([1], [10], [0], [None])
    data = pl.concat(
        [_data(1, [5]), _data(2, [5]).with_columns(pl.lit(1, dtype=pl.Int64).alias("val"))]
    )
    out = _upgrade(monkeypatch, id_map, data)
    assert out["sid"].to_list() == [10]
