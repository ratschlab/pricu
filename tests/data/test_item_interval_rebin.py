"""An item with its own interval returns its result at the caller's interval.

R's ``do_itm_load.itm`` loads an item at ``coalesce(interval(x), interval)`` and
runs its callback there; ``load_concepts.itm`` then calls
``change_interval(res, interval, index_var(res))`` for ts tables, i.e. it snaps
the index back to the caller's interval (a no-op when the intervals are equal).
Without that last step the result keeps the item's interval, e.g. CRAN ``abx`` on
MIMIC-III (``prescriptions``, 1 min, ``+720 min`` callback) would return
off-the-hour rows when loaded at 1 h.

All tests go through ``load_item`` → ``_load_standard_item`` on a mock
``mimic_demo`` source (ICU admission at 00:00, so offsets are clock minutes).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_src_cfg
from pricu.config.models import ItemClass, ItemConfig
from pricu.core.tables import BinMode, IdTable, TsTable, WinTable
from pricu.data.adapters import MimicAdapter
from pricu.data.callbacks import registry
from pricu.data.concepts import load_item

H = timedelta(hours=1)
M = timedelta(minutes=1)
SRC = "mimic_demo"
ADMIT = datetime(2023, 1, 1)


def _mock_env(tables: dict[str, pl.DataFrame]) -> Any:
    """A SourceEnv stand-in serving in-memory frames (as in test_concepts.py)."""
    cfg = load_src_cfg(SRC)

    class _Tbl:
        def __init__(self, df: pl.DataFrame) -> None:
            self.df = df

        def lazy(self) -> pl.LazyFrame:
            return self.df.lazy()

    class _Env:
        config = cfg

        def __getitem__(self, key: str) -> _Tbl:
            return _Tbl(tables[key])

    return _Env()


def _icustays() -> pl.DataFrame:
    return pl.DataFrame(
        {"icustay_id": [1, 2], "intime": [ADMIT, ADMIT], "outtime": [ADMIT + 4 * 24 * H] * 2}
    )


def _table(name: str, rows: dict[str, list]) -> pl.DataFrame:
    """Frame with every column of the mimic_demo table; unspecified ones are null."""
    n = len(next(iter(rows.values())))
    cols = load_src_cfg(SRC).tables[name].ricu_col_names
    return pl.DataFrame({c: rows.get(c, [None] * n) for c in cols})


def _chartevents(stays: list[int], minutes: list[int]) -> pl.DataFrame:
    times = [ADMIT + m * M for m in minutes]
    return _table(
        "chartevents",
        {
            "icustay_id": stays,
            "itemid": [211] * len(stays),
            "charttime": times,
            "storetime": times,
            "valuenum": [float(i) for i in range(len(stays))],
            "valueuom": ["bpm"] * len(stays),
        },
    )


def _shift(minutes: int) -> Callable[..., Any]:
    """Shift the index by *minutes* and set the value TRUE (R's ``mimic_abx_presc``)."""

    def cb(df: Any, val_var: str | None = None, index_var: str | None = None, **_: Any) -> Any:
        assert val_var is not None and index_var is not None
        return df.with_columns(
            (pl.col(index_var) + pl.duration(minutes=minutes)).alias(index_var),
            pl.lit(True).alias(val_var),
        )

    return cb


@pytest.fixture(autouse=True)
def _shift_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry._NAMESPACE, "shift_720", _shift(720))
    monkeypatch.setitem(registry._NAMESPACE, "shift_30", _shift(30))


def _item(**kw: Any) -> ItemConfig:
    return ItemConfig(
        class_=ItemClass.SEL,  # type: ignore[call-arg]
        table="chartevents",
        sub_var="itemid",
        ids=[211],
        **kw,
    )


def _load(item: ItemConfig, df: pl.DataFrame, **kw: Any) -> IdTable | TsTable:
    table = item.table
    assert table is not None
    env = _mock_env({table: df, "icustays": _icustays()})
    return load_item(item, env, MimicAdapter(env.config), "icustay_id", **kw)


def _minutes(tbl: TsTable) -> list[int]:
    return (tbl.df[tbl.index_var].dt.total_microseconds() // 60_000_000).to_list()


# Stay 1 at 01:10, 01:50, 02:05 and stay 2 at 03:00; +720 min gives
# 13:10, 13:50, 14:05, 15:00.
STAYS = [1, 1, 1, 2]
OFFSETS = [70, 110, 125, 180]


def test_own_interval_rebinned_to_caller_interval() -> None:
    """The abx case: 1 min item, +720 min callback, loaded at 1 h."""
    item = _item(interval="00:01:00", callback="shift_720")
    out = _load(item, _chartevents(STAYS, OFFSETS), interval=H)

    assert isinstance(out, TsTable)
    assert out.interval == H
    assert all(m % 60 == 0 for m in _minutes(out))
    # 13:10 and 13:50 share the 13:00 bin; both rows stay (no item-level
    # aggregation, as in R: the concept level aggregates).
    assert out.df["icustay_id"].to_list() == STAYS
    assert _minutes(out) == [780, 780, 840, 900]
    assert out.df["valuenum"].to_list() == [True] * 4


def test_own_interval_right_mode_ceils() -> None:
    item = _item(interval="00:01:00", callback="shift_720")
    out = _load(item, _chartevents(STAYS, OFFSETS), interval=H, bin_mode=BinMode.RIGHT)

    assert isinstance(out, TsTable)
    assert out.interval == H
    assert _minutes(out) == [840, 840, 900, 900]


def test_own_interval_irregular_mode_keeps_times() -> None:
    """IRREGULAR never snaps; only the interval metadata goes back to the caller's."""
    item = _item(interval="00:01:00", callback="shift_720")
    out = _load(item, _chartevents(STAYS, OFFSETS), interval=H, bin_mode=BinMode.IRREGULAR)

    assert isinstance(out, TsTable)
    assert out.interval == H
    assert _minutes(out) == [m + 720 for m in OFFSETS]


def test_without_own_interval_unchanged() -> None:
    """No item interval: binned at 1 h before the callback, not re-binned after it.

    The +30 min shift leaves the index off the hour; R's change_interval is a
    no-op here too, because the table is already at the caller's interval.
    """
    item = _item(callback="shift_30")
    out = _load(item, _chartevents(STAYS, OFFSETS), interval=H)

    assert isinstance(out, TsTable)
    assert out.interval == H
    assert _minutes(out) == [90, 90, 150, 210]


def test_own_interval_equal_to_caller_unchanged() -> None:
    item = _item(interval="01:00:00", callback="shift_30")
    out = _load(item, _chartevents(STAYS, OFFSETS), interval=H)

    assert isinstance(out, TsTable)
    assert out.interval == H
    assert _minutes(out) == [90, 90, 150, 210]


def test_callback_output_on_the_hour_unchanged() -> None:
    """Own interval, callback output already on the hour: same rows and values."""
    on_hour = [60, 120, 120, 180]
    item = _item(interval="00:01:00", callback="shift_720")
    out = _load(item, _chartevents(STAYS, on_hour), interval=H)

    assert isinstance(out, TsTable)
    assert out.interval == H
    assert out.df.height == len(on_hour)
    assert _minutes(out) == [m + 720 for m in on_hour]
    assert out.df["valuenum"].to_list() == [True] * 4


def test_dex_carevue_item_snaps_index_only() -> None:
    """The dex CareVue item: grp_mount_to_rate at 1 min, then the index to 1 h.

    dur_var and the rate keep the item's 1 min resolution (R re-bins only
    ``index_var(res)``).
    """
    times = [ADMIT + m * M for m in (70, 100, 125)]
    df = _table(
        "inputevents_cv",
        {
            "icustay_id": [1, 1, 1],
            "itemid": [30016, 30016, 30016],
            "linkorderid": [7, 7, 8],
            "charttime": times,
            "storetime": times,
            "amount": [10.0, 20.0, 5.0],
            "amountuom": ["ml", "ml", "ml"],
        },
    )
    item = ItemConfig(
        class_=ItemClass.SEL,  # type: ignore[call-arg]
        table="inputevents_cv",
        sub_var="itemid",
        ids=[30016, 30017],
        grp_var="linkorderid",
        val_var="amount",
        unit_var="amountuom",
        target="ts_tbl",
        interval="00:01:00",
        callback="combine_callbacks(grp_mount_to_rate(mins(1L), hours(1L)), dex_to_10(30017L, 2))",
    )
    out = _load(item, df, interval=H, target="win_tbl")

    assert isinstance(out, TsTable)
    assert out.interval == H
    # group 7: 01:10-01:40 -> start 01:00, dur 30 + 60 min; group 8: 02:05 -> 02:00, 1 min
    assert _minutes(out) == [60, 120]
    assert (out.df["dur_var"].dt.total_microseconds() // 60_000_000).to_list() == [90, 1]
    assert out.df["amount"].to_list() == pytest.approx([30.0 / 90.0, 5.0])
    assert out.df["amountuom"].to_list() == ["ml/min", "ml/min"]


def test_win_tbl_result_stays_win_tbl() -> None:
    item = _item(interval="00:01:00", callback="ts_to_win_tbl(mins(30L))", target="win_tbl")
    out = _load(item, _chartevents(STAYS, OFFSETS), interval=H, target="win_tbl")

    assert isinstance(out, WinTable)
    assert out.interval == H
    assert out.dur_var == "dur_var"
    assert _minutes(out) == [60, 60, 120, 180]
    assert (out.df["dur_var"].dt.total_microseconds() // 60_000_000).to_list() == [30] * 4


def test_id_tbl_target_untouched() -> None:
    """id_tbl: time columns stay at the item's interval (R re-bins ts tables only)."""
    item = _item(interval="00:01:00", target="id_tbl")
    out = _load(item, _chartevents(STAYS, OFFSETS), interval=H, target="id_tbl")

    assert isinstance(out, IdTable) and not isinstance(out, TsTable)
    minutes = (out.df["charttime"].dt.total_microseconds() // 60_000_000).to_list()
    assert minutes == OFFSETS


def test_dex_concept_keeps_rows_that_differ_in_dur_var() -> None:
    """Concept level: a win_tbl concept aggregates by (id, index, dur_var), as R does.

    Two CareVue dex orders start at 01:10 and 01:40, so after the item's re-bin
    both start at 01:00, with different durations. R aggregates a win_tbl by its
    meta_vars (id, index, dur_var) and keeps both rows; grouping by (id, index)
    alone would merge them. The MetaVision table has no dex rows here, so the
    CareVue item (a ts_tbl with a callback-made dur_var) decides the table type.
    """
    from pricu.data.concepts import load_concept

    cv_times = [ADMIT + m * M for m in (70, 100, 100)]
    cv = _table(
        "inputevents_cv",
        {
            "icustay_id": [1, 1, 1],
            "itemid": [30016, 30016, 30016],
            "linkorderid": [7, 7, 8],
            "charttime": cv_times,
            "storetime": cv_times,
            "amount": [10.0, 20.0, 5.0],
            "amountuom": ["ml", "ml", "ml"],
        },
    )
    t0 = ADMIT + 2 * H
    mv = _table(
        "inputevents_mv",
        {
            "icustay_id": [1],
            "itemid": [999],  # not a dex item: filtered out
            "starttime": [t0],
            "endtime": [t0 + H],
            "storetime": [t0],
            "comments_date": [t0],
            "amount": [1.0],
            "amountuom": ["ml"],
            "rate": [1.0],
            "rateuom": ["mL/hour"],
        },
    )
    env = _mock_env({"inputevents_cv": cv, "inputevents_mv": mv, "icustays": _icustays()})
    out = load_concept("dex", env, interval=H)

    assert isinstance(out, WinTable)
    assert out.interval == H
    assert (out.index_var, out.dur_var) == ("time", "duration")
    assert _minutes(out) == [60, 60]
    # order 7: 01:10-01:40 -> 30 + 60 min; order 8: a single charting -> 1 min
    assert sorted((out.df["duration"].dt.total_microseconds() // 60_000_000).to_list()) == [1, 90]
