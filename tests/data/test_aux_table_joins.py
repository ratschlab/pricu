"""Joins of an auxiliary table to a time series in ``gcs`` (sedation) and ``blood_cell_ratio``.

A join on shared column names falls back to the ID alone when the time column names
differ. It then pairs every row of a stay with every auxiliary row of that stay. The
callbacks therefore align the time columns explicitly. They join on IDs alone only for
static auxiliary data.

The fixtures share timestamps across stays, so both the ID and the time column must
constrain each join.
"""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import polars as pl
import pytest

from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data.callbacks.concept_callbacks import gcs, supp_o2
from pricu.data.callbacks.general import blood_cell_ratio

H = timedelta(hours=1)
DUR = pl.Duration("us")
HOURS = [0 * H, 1 * H, 2 * H]


def _ts(sids: list[int], times: list[timedelta], index_var: str, **values: list[float]) -> TsTable:
    data: dict[str, list[int] | list[timedelta] | list[float]] = {"sid": sids, index_var: times}
    data.update(values)
    schema: dict[str, pl.DataType | type[pl.DataType]] = {"sid": pl.Int64, index_var: DUR}
    schema.update(dict.fromkeys(values, pl.Float64))
    return TsTable(
        pl.DataFrame(data, schema=schema), id_vars=["sid"], index_var=index_var, interval=H
    )


# ---------------------------------------------------------------------------
# gcs
# ---------------------------------------------------------------------------

_COMPONENTS = {"egcs": 4.0, "vgcs": 5.0, "mgcs": 6.0, "tgcs": 10.0}


def _gcs_inputs(
    sed_index: str,
    sed_rows: list[tuple[int, int]],
    sed_flag: bool = True,
    score_index: str = "chart_time",
) -> dict[str, IdTable | TsTable]:
    """Build scores with timestamps shared across stays and sedation as (stay, hour) rows."""
    sids = [1, 1, 1, 2, 2, 2]
    tables: dict[str, IdTable | TsTable] = {
        name: _ts(sids, HOURS * 2, score_index, **{name: [val] * 6})
        for name, val in _COMPONENTS.items()
    }
    sed = pl.DataFrame(
        {
            "sid": [s for s, _ in sed_rows],
            sed_index: [h * H for _, h in sed_rows],
            "ett_gcs": [sed_flag] * len(sed_rows),
        },
        schema={"sid": pl.Int64, sed_index: DUR, "ett_gcs": pl.Boolean},
    )
    tables["ett_gcs"] = TsTable(sed, id_vars=["sid"], index_var=sed_index, interval=H)
    return tables


def _gcs_by_stay_hour(out: IdTable | TsTable) -> dict[tuple[int, timedelta], list[float]]:
    assert isinstance(out, TsTable)
    res: dict[tuple[int, timedelta], list[float]] = {}
    for sid, t, g in out.df.select("sid", out.index_var, "gcs").iter_rows():
        res.setdefault((sid, t), []).append(g)
    return res


# Stagger sedation across stays to distinguish matches by ID and time.
_GCS_EXPECTED = {
    (1, 0 * H): [10.0],
    (1, 1 * H): [15.0],
    (1, 2 * H): [10.0],
    (2, 0 * H): [10.0],
    (2, 1 * H): [10.0],
    (2, 2 * H): [15.0],
}


def test_gcs_sedation_same_time_name_baseline() -> None:
    """Control: identical time names join on id + time."""
    out = gcs(_gcs_inputs("chart_time", [(1, 1), (2, 2), (1, 3)]), interval=H)
    assert _gcs_by_stay_hour(out) == _GCS_EXPECTED


def test_gcs_sedation_different_time_names_joins_on_id_and_time() -> None:
    """A differently named sedation time column must still match by time."""
    out = gcs(_gcs_inputs("sed_time", [(1, 1), (2, 2), (1, 3)]), interval=H)
    assert out.df.height == 6, "rows duplicated by an id-only join"
    assert _gcs_by_stay_hour(out) == _GCS_EXPECTED


def test_gcs_sedation_duplicate_rows_do_not_multiply_scores() -> None:
    """Several sedation rows at the same time must not duplicate score rows."""
    out = gcs(_gcs_inputs("chart_time", [(1, 1), (1, 1), (1, 1), (2, 2)]), interval=H)
    assert out.df.height == 6
    assert _gcs_by_stay_hour(out) == _GCS_EXPECTED


def test_gcs_sedation_window_with_different_time_name() -> None:
    """A sedation WinTable with its own time column name is expanded and aligned."""
    inputs = _gcs_inputs("chart_time", [])
    win = pl.DataFrame(
        {"sid": [1, 2], "sed_start": [1 * H, 2 * H], "sed_dur": [1 * H, 0 * H]},
        schema={"sid": pl.Int64, "sed_start": DUR, "sed_dur": DUR},
    ).with_columns(pl.lit(True).alias("ett_gcs"))
    inputs["ett_gcs"] = WinTable(
        win, id_vars=["sid"], index_var="sed_start", dur_var="sed_dur", interval=H
    )
    out = gcs(inputs, interval=H)
    assert out.df.height == 6
    assert _gcs_by_stay_hour(out) == {**_GCS_EXPECTED, (1, 2 * H): [15.0]}


def test_gcs_sedation_decoy_column_named_like_score_time() -> None:
    """Use the declared sedation time key even when another column matches the score time name."""
    inputs = _gcs_inputs("sed_time", [(1, 1), (2, 2)])
    sed = inputs["ett_gcs"]
    inputs["ett_gcs"] = TsTable(
        sed.df.with_columns((pl.col("sed_time") + 5 * H).alias("chart_time")),
        id_vars=["sid"],
        index_var="sed_time",
        interval=H,
    )
    out = gcs(inputs, interval=H)
    assert _gcs_by_stay_hour(out) == _GCS_EXPECTED


def test_gcs_flag_name_avoids_sedation_columns_too() -> None:
    """The temporary flag name must not collide with the sedation time column either."""
    out = gcs(
        _gcs_inputs("ett_gcs_1", [(1, 1), (2, 2)], score_index="ett_gcs"),
        interval=H,
    )
    assert _gcs_by_stay_hour(out) == _GCS_EXPECTED


def test_gcs_static_sedation_duplicates_do_not_multiply_scores() -> None:
    """Static (id-only) sedation rows join on the ids and keep the score row count."""
    inputs = _gcs_inputs("chart_time", [])
    inputs["ett_gcs"] = IdTable(
        pl.DataFrame({"sid": [1, 1, 1], "ett_gcs": [True, True, True]}), id_vars=["sid"]
    )
    out = gcs(inputs, interval=H)
    assert out.df.height == 6
    assert _gcs_by_stay_hour(out) == {
        (1, 0 * H): [15.0],
        (1, 1 * H): [15.0],
        (1, 2 * H): [15.0],
        (2, 0 * H): [10.0],
        (2, 1 * H): [10.0],
        (2, 2 * H): [10.0],
    }


def test_gcs_score_time_named_like_sedation_flag() -> None:
    """A score time column called ett_gcs must not clash with the sedation flag."""
    out = gcs(_gcs_inputs("sed_time", [(1, 1), (2, 2)], score_index="ett_gcs"), interval=H)
    assert isinstance(out, TsTable)
    assert out.index_var == "ett_gcs"
    assert out.df.columns == ["sid", "ett_gcs", "gcs"]
    assert _gcs_by_stay_hour(out) == _GCS_EXPECTED


@pytest.mark.parametrize("flag", [True, False])
def test_gcs_sedation_mismatched_id_columns_raise(flag: bool) -> None:
    """The key check does not depend on the sedation values."""
    inputs = _gcs_inputs("chart_time", [(1, 1)], sed_flag=flag)
    sed = inputs["ett_gcs"]
    inputs["ett_gcs"] = TsTable(
        sed.df.rename({"sid": "stay"}), id_vars=["stay"], index_var="chart_time", interval=H
    )
    with pytest.raises(ValueError, match="id columns"):
        gcs(inputs, interval=H)


def test_gcs_static_scores_with_time_series_sedation_raise() -> None:
    """Scores without a time column cannot take a time-series sedation table."""
    static = {
        name: IdTable(pl.DataFrame({"sid": [1, 2], name: [val] * 2}), id_vars=["sid"])
        for name, val in _COMPONENTS.items()
    }
    sed = _gcs_inputs("chart_time", [(1, 1)])["ett_gcs"]
    with pytest.raises(ValueError, match="time column"):
        gcs({**static, "ett_gcs": sed}, interval=H)


def test_gcs_static_scores_raise_like_ricu() -> None:
    """Components without a time column raise: ricu defines gcs for time series only."""
    static = {
        name: IdTable(pl.DataFrame({"sid": [1, 2], name: [val] * 2}), id_vars=["sid"])
        for name, val in _COMPONENTS.items()
    }
    static["ett_gcs"] = IdTable(pl.DataFrame({"sid": [1], "ett_gcs": [True]}), id_vars=["sid"])
    with pytest.raises(ValueError, match="time column"):
        gcs(static, interval=H)


def test_gcs_empty_static_components_give_empty_score() -> None:
    """Empty components yield an empty GCS score so sources can omit GCS items."""
    empty = {
        name: IdTable(pl.DataFrame(schema={"sid": pl.Int64, name: pl.Float64}), id_vars=["sid"])
        for name in [*_COMPONENTS, "ett_gcs"]
    }
    out = gcs(empty, interval=H)
    assert len(out) == 0 and "gcs" in out.df.columns


# ---------------------------------------------------------------------------
# blood_cell_ratio
# ---------------------------------------------------------------------------


def _bcr_frame(index_var: str = "chart_time") -> pl.DataFrame:
    """Build synthetic stays with shared timestamps."""
    return pl.DataFrame(
        {
            "sid": [1, 1, 2, 2],
            index_var: [0 * H, 1 * H, 0 * H, 1 * H],
            "val": [10.0, 10.0, 10.0, 10.0],
            "unit": ["x"] * 4,
        },
        schema={
            "sid": pl.Int64,
            index_var: DUR,
            "val": pl.Float64,
            "unit": pl.String,
        },
    )


def _bcr_wbc(wbc_index: str) -> TsTable:
    return _ts([1, 1, 2, 2], [0 * H, 1 * H, 0 * H, 1 * H], wbc_index, wbc=[100.0, 50.0, 20.0, 40.0])


def _run_bcr(
    monkeypatch: pytest.MonkeyPatch,
    wbc: IdTable | TsTable,
    df: pl.DataFrame | None = None,
    index_var: str | None = "chart_time",
) -> pl.DataFrame:
    import pricu.data.concepts as concepts_mod

    monkeypatch.setattr(concepts_mod, "_load_concept", lambda name, env, **kw: wbc)
    out = blood_cell_ratio(
        _bcr_frame() if df is None else df,
        val_var="val",
        unit_var="unit",
        env=SimpleNamespace(config=SimpleNamespace(id_cfg={"stay": SimpleNamespace(id="sid")})),
        id_var="sid",
        index_var=index_var,
        interval=H,
    )
    assert out is not None
    return out


def test_blood_cell_ratio_same_index_name_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _run_bcr(monkeypatch, _bcr_wbc("chart_time"))
    assert out.sort("sid", "chart_time")["val"].to_list() == [10.0, 20.0, 50.0, 25.0]


def test_blood_cell_ratio_different_index_names_uses_matching_wbc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With differing index names each row needs the WBC of its own stay and time."""
    out = _run_bcr(monkeypatch, _bcr_wbc("wbc_time"))
    assert out.height == 4
    assert out.sort("sid", "chart_time")["val"].to_list() == [10.0, 20.0, 50.0, 25.0]


def test_blood_cell_ratio_duplicate_wbc_times_do_not_multiply_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wbc = _ts(
        [1, 1, 1, 2, 2],
        [0 * H, 0 * H, 1 * H, 0 * H, 1 * H],
        "wbc_time",
        wbc=[100.0, 100.0, 50.0, 20.0, 40.0],
    )
    out = _run_bcr(monkeypatch, wbc)
    assert out.height == 4
    assert out.sort("sid", "chart_time")["val"].to_list() == [10.0, 20.0, 50.0, 25.0]


def test_blood_cell_ratio_wbc_decoy_column_before_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the ``wbc`` column as denominator, not the first non-key column, and the
    declared time key, not a decoy column named like the data's time."""
    wbc = _bcr_wbc("wbc_time")
    decoy = wbc.df.with_columns((pl.col("wbc_time") + 5 * H).alias("chart_time"))
    wbc = TsTable(
        decoy.select("sid", "wbc_time", "chart_time", "wbc"),
        id_vars=["sid"],
        index_var="wbc_time",
        interval=H,
    )
    out = _run_bcr(monkeypatch, wbc)
    assert out.sort("sid", "chart_time")["val"].to_list() == [10.0, 20.0, 50.0, 25.0]


def test_blood_cell_ratio_data_time_named_wbc(monkeypatch: pytest.MonkeyPatch) -> None:
    """A data time column called like the denominator column must not clash."""
    df = _bcr_frame("wbc")
    out = _run_bcr(monkeypatch, _bcr_wbc("wbc_time"), df=df, index_var="wbc")
    assert out.sort("sid", "wbc")["val"].to_list() == [10.0, 20.0, 50.0, 25.0]


def test_blood_cell_ratio_without_index_var_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A time-series wbc cannot be joined to data without a time column."""
    with pytest.raises(ValueError, match="time column"):
        _run_bcr(monkeypatch, _bcr_wbc("chart_time"), index_var=None)


def test_blood_cell_ratio_mismatched_id_columns_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    wbc = _bcr_wbc("chart_time")
    wbc = TsTable(
        wbc.df.rename({"sid": "stay"}), id_vars=["stay"], index_var="chart_time", interval=H
    )
    with pytest.raises(ValueError, match="id columns"):
        _run_bcr(monkeypatch, wbc)


@pytest.mark.parametrize("index_var", ["chart_time", None, "wbc"])
def test_blood_cell_ratio_static_wbc_joins_on_id(
    monkeypatch: pytest.MonkeyPatch, index_var: str | None
) -> None:
    """Join a static ``wbc`` table on ID regardless of the data's time index."""
    wbc = IdTable(pl.DataFrame({"sid": [1, 2], "wbc": [50.0, 20.0]}), id_vars=["sid"])
    if index_var is None:
        df = _bcr_frame().drop("chart_time")
    else:
        df = _bcr_frame(index_var)
    out = _run_bcr(monkeypatch, wbc, df=df, index_var=index_var)
    assert out.sort("sid")["val"].to_list() == [20.0, 20.0, 50.0, 50.0]
    assert out.columns == df.columns


# ---------------------------------------------------------------------------
# helper and supp_o2
# ---------------------------------------------------------------------------


def test_align_join_keys() -> None:
    from pricu.core.ts_utils import align_join_keys

    right = pl.DataFrame({"sid": [1], "t2": [0 * H], "x": [1], "t1": [5]})
    aligned, keys = align_join_keys(right, ["sid"], "t2", ["sid"], "t1", ["x"])
    assert keys == ["sid", "t1"]
    # Select keys and value first to avoid a collision with the unrelated "t1" column.
    assert aligned.columns == ["sid", "t1", "x"]
    assert aligned["t1"].to_list() == [0 * H]
    # static right side: ids only
    _, keys = align_join_keys(right.drop("t2"), ["sid"], None, ["sid"], "t1", ["x"])
    assert keys == ["sid"]
    with pytest.raises(ValueError, match="time column"):
        align_join_keys(right, ["sid"], "t2", ["sid"], None, ["x"])
    with pytest.raises(ValueError, match="id columns"):
        align_join_keys(right, ["sid"], "t2", ["stay"], "t1", ["x"])
    with pytest.raises(ValueError, match="key name"):
        align_join_keys(right, ["sid"], "t2", ["sid"], "t1", ["t1"])
    # the time-name check only applies when the right side has a time key
    static, keys = align_join_keys(right.drop("t2"), ["sid"], None, ["sid"], "t1", ["t1"])
    assert keys == ["sid"]
    assert static.columns == ["sid", "t1"]


def test_supp_o2_aligns_differing_time_names() -> None:
    """supp_o2 already renames the window's time column to fio2's (no fallback)."""
    fio2 = _ts([1, 1], [0 * H, 1 * H], "chart_time", fio2=[21.0, 21.0])
    vent_df = pl.DataFrame(
        {"sid": [1], "vent_start": [1 * H], "vent_dur": [0 * H], "vent_window": [True]},
        schema={
            "sid": pl.Int64,
            "vent_start": DUR,
            "vent_dur": DUR,
            "vent_window": pl.Boolean,
        },
    )
    vent = WinTable(
        vent_df, id_vars=["sid"], index_var="vent_start", dur_var="vent_dur", interval=H
    )
    out = supp_o2({"vent_window": vent, "fio2": fio2}, interval=H)
    assert out.df.sort("chart_time")["supp_o2"].to_list() == [False, True]
