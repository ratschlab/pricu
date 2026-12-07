"""Regression tests for the core table API: ``clone``, ``drop``/``rename``, ``join``, units."""

import typing
from datetime import timedelta
from unittest.mock import MagicMock

import polars as pl
import pytest

from pricu.core import BinMode, IdTable, TsTable, WinTable
from pricu.core.ts_utils import locf, max_or_na, slide

H = timedelta(hours=1)


# One case per code path of ``slide``; the last field is how many times the rolling
# helper ``_slide_fast`` is expected to return a result for it.
SLIDE_PATHS = pytest.mark.parametrize(
    ("agg", "left_closed", "full_window", "rolling_results"),
    [
        pytest.param(locf, True, False, 0, id="locf-fast-path"),
        pytest.param(max_or_na, True, False, 1, id="rolling-fast-path"),
        pytest.param(max_or_na, False, False, 1, id="rolling-left-open"),
        pytest.param(max_or_na, True, True, 0, id="slow-path"),
    ],
)


@pytest.fixture
def rolling_spy(monkeypatch: pytest.MonkeyPatch) -> list[pl.DataFrame]:
    """Record the results ``ts_utils._slide_fast`` returns (``None`` means it declined)."""
    from pricu.core import ts_utils

    results: list[pl.DataFrame] = []
    real = ts_utils._slide_fast

    def spy(*args: typing.Any, **kwargs: typing.Any) -> pl.DataFrame | None:
        out: pl.DataFrame | None = real(*args, **kwargs)
        if out is not None:
            results.append(out)
        return out

    monkeypatch.setattr(ts_utils, "_slide_fast", spy)
    return results


def _ts(units: dict[str, str] | None = None) -> TsTable:
    return TsTable(
        {
            "id": [1, 1, 1],
            "time": [timedelta(0), H, 3 * H],
            "hr": [80.0, 85.0, 90.0],
        },
        id_vars=["id"],
        index_var="time",
        interval=H,
        units=units,
    )


def _win() -> WinTable:
    return WinTable(
        {"id": [1, 2], "start": [timedelta(0), H], "dur": [2 * H, 3 * H], "v": [1, 2]},
        id_vars=["id"],
        index_var="start",
        dur_var="dur",
        interval=H,
        bin_mode=BinMode.RIGHT,
        units={"v": "mg"},
    )


# -- clone ------------------------------------------------------------------


def test_clone_tstable_keeps_metadata() -> None:
    tbl = _ts({"hr": "bpm"})
    cloned = tbl.clone()
    assert isinstance(cloned, TsTable)
    assert cloned.id_vars == ["id"]
    assert cloned.index_var == "time"
    assert cloned.interval == H
    assert cloned.bin_mode == tbl.bin_mode
    assert cloned.units == {"hr": "bpm"}
    assert cloned.df.equals(tbl.df)


def test_clone_wintable_keeps_metadata() -> None:
    tbl = _win()
    cloned = tbl.clone()
    assert isinstance(cloned, WinTable)
    assert cloned.index_var == "start"
    assert cloned.dur_var == "dur"
    assert cloned.interval == H
    assert cloned.bin_mode == BinMode.RIGHT
    assert cloned.units == {"v": "mg"}
    assert cloned.df.equals(tbl.df)


def test_clone_idtable_keeps_bin_mode_and_units() -> None:
    tbl = IdTable({"id": [1], "v": [2]}, id_vars=["id"], units={"v": "mg"}, bin_mode=BinMode.LEFT)
    cloned = tbl.clone()
    assert cloned.bin_mode == BinMode.LEFT
    assert cloned.units == {"v": "mg"}


def test_clone_is_independent_of_the_original() -> None:
    tbl = _ts({"hr": "bpm"})
    cloned = tbl.clone()
    assert cloned.units is not None
    cloned.units["hr"] = "other"
    cloned.id_vars.append("hr")
    assert tbl.units == {"hr": "bpm"}
    assert tbl.id_vars == ["id"]


def test_clone_does_not_resort_or_drop_null_key_rows() -> None:
    """A valid intermediate table (built without finalization) clones unchanged."""
    df = pl.DataFrame({"id": [2, None, 1], "v": [1, 2, 3]})
    tbl = IdTable(df, id_vars=["id"], validate=False, _finalize=False)
    cloned = tbl.clone()
    assert cloned.df.equals(df)


def test_clone_keeps_cleared_id_vars() -> None:
    """Cloning copies the metadata as it is; it does not re-default the first column as id."""
    tbl = IdTable({"id": [1, 2], "v": [3, 4]}, id_vars=["id"])
    tbl.id_vars.clear()
    cloned = tbl.clone()
    assert cloned.id_vars == []
    assert cloned.df.equals(tbl.df)


def test_clone_wintable_keeps_cleared_id_vars_and_dur_var() -> None:
    tbl = _win()
    tbl.id_vars.clear()
    cloned = tbl.clone()
    assert isinstance(cloned, WinTable)
    assert cloned.id_vars == []
    assert cloned.dur_var == "dur"


def test_clone_keeps_attributes_added_by_a_subclass() -> None:
    class Labelled(IdTable):
        def __init__(self, *args: typing.Any, label: list[str], **kwargs: typing.Any) -> None:
            super().__init__(*args, **kwargs)
            self.label = label

    tbl = Labelled({"id": [1, 2], "v": [3, 4]}, id_vars=["id"], label=["a"])
    cloned = tbl.clone()
    assert isinstance(cloned, Labelled)
    assert cloned.label == ["a"]
    assert cloned.label is not tbl.label
    assert cloned.df.equals(tbl.df)


# -- drop / rename ----------------------------------------------------------


def test_drop_rename_degrade_to_dataframe_without_id_columns() -> None:
    """By design (class docstring) the result is a plain DataFrame once the ids are gone."""
    tbl = IdTable({"id": [1, 2], "v": [3, 4]}, id_vars=["id"])
    assert isinstance(tbl.drop("id"), pl.DataFrame)
    assert isinstance(tbl.rename({"id": "pid"}), pl.DataFrame)
    assert isinstance(tbl.drop("v"), IdTable)
    assert isinstance(tbl.rename({"v": "w"}), IdTable)


@pytest.mark.parametrize("name", ["drop", "rename"])
def test_drop_rename_annotation_admits_dataframe(name: str) -> None:
    ret = typing.get_type_hints(getattr(IdTable, name))["return"]
    assert set(typing.get_args(ret)) == {IdTable, pl.DataFrame}


def test_rec_concept_loader_passes_through_a_result_without_id_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A callback result that lost its last id column is a plain frame; the loader keeps it.

    ``drop``/``rename`` can return a DataFrame, so the concept callbacks are annotated with
    ``pl.DataFrame`` in their return type. A bare frame has no metadata to re-wrap, so the
    recursive-concept loader returns it as it is.
    """
    from pricu.config.models import ConceptConfig
    from pricu.data import concepts
    from pricu.data.callbacks import concept_callbacks
    from pricu.data.env import SourceEnv

    def drop_ids(
        sub_tables: dict[str, IdTable | TsTable], **kwargs: object
    ) -> IdTable | pl.DataFrame:
        return sub_tables["sub"].drop("id")

    cfg = ConceptConfig(
        name="rec",
        category="test",
        description="test concept",
        sources={},
        concepts=["sub"],
        callback="drop_ids",
    )
    sub = IdTable({"id": [1, 2], "sub": [3, 4]}, id_vars=["id"])
    monkeypatch.setitem(concept_callbacks.CONCEPT_CALLBACKS, "drop_ids", drop_ids)
    monkeypatch.setattr(concepts, "_load_concept", lambda *args, **kwargs: sub)

    result = concepts.load_rec_concept("rec", cfg, MagicMock(spec=SourceEnv))
    assert isinstance(result, pl.DataFrame)
    assert result.columns == ["sub"]


def test_rename_swapping_id_and_value_names_keeps_the_wrapper() -> None:
    """Id columns are matched by name, so swapped names keep the table."""
    tbl = IdTable({"id": [1, 2], "v": [3, 4]}, id_vars=["id"])
    swapped = tbl.rename({"id": "v", "v": "id"})
    assert isinstance(swapped, IdTable)
    assert swapped.df["id"].to_list() == [3, 4]


# -- join -------------------------------------------------------------------


def test_join_explicit_left_on_right_on_overrides_id_vars() -> None:
    """Identical ``id_vars`` must not inject ``on`` next to explicit ``left_on``/``right_on``."""
    left = IdTable({"id": [1, 2], "a": [10, 20]}, id_vars=["id"])
    right = IdTable({"id": [1, 2], "k": [2, 1], "b": [3, 4]}, id_vars=["id"])
    out = left.join(right, left_on="id", right_on="k", suffix="_r")
    # id 1 matches the right row with k == 1 (b == 4); joining on id would give 3.
    assert out.df.sort("id")["b"].to_list() == [4, 3]


def test_join_with_different_key_names() -> None:
    left = IdTable({"id": [1, 2], "a": [1, 2]}, id_vars=["id"])
    right = IdTable({"pid": [2, 1], "b": [3, 4]}, id_vars=["pid"])
    out = left.join(right, left_on="id", right_on="pid")
    assert out.df.sort("id")["b"].to_list() == [4, 3]


def test_join_infers_on_for_equal_id_vars() -> None:
    left = IdTable({"id": [1, 2], "a": [1, 2]}, id_vars=["id"])
    right = IdTable({"id": [2, 1], "b": [3, 4]}, id_vars=["id"])
    out = left.join(right)
    assert out.df.sort("id")["b"].to_list() == [4, 3]


def test_join_explicit_on_is_respected() -> None:
    left = IdTable({"id": [1, 2], "k": [1, 2], "a": [1, 2]}, id_vars=["id"])
    right = IdTable({"id": [1, 2], "k": [2, 1], "b": [3, 4]}, id_vars=["id"])
    out = left.join(right, on="k", suffix="_r")
    assert out.df.sort("k")["b"].to_list() == [4, 3]


# -- units survive time-series operations -----------------------------------


def test_fill_gaps_keeps_units() -> None:
    out = _ts({"hr": "bpm"}).fill_gaps()
    assert out.units == {"hr": "bpm"}


@pytest.mark.parametrize("mode", [None, BinMode.RAW])
def test_change_interval_keeps_units(mode: BinMode | None) -> None:
    out = _ts({"hr": "bpm"}).change_interval(2 * H, mode=mode)
    assert out.units == {"hr": "bpm"}


@SLIDE_PATHS
def test_slide_keeps_units(
    agg: typing.Callable[[pl.Series], typing.Any],
    left_closed: bool,
    full_window: bool,
    rolling_results: int,
    rolling_spy: list[pl.DataFrame],
) -> None:
    out = slide(
        _ts({"hr": "bpm"}), {"hr": agg}, before=H, left_closed=left_closed, full_window=full_window
    )
    assert len(rolling_spy) == rolling_results
    assert out.units == {"hr": "bpm"}


def _assert_units_not_shared(src: IdTable, out: IdTable) -> None:
    """Mutating the result's units must leave the source's units alone."""
    assert out.units is not None
    assert out.units is not src.units
    out.units["hr"] = "changed"
    assert src.units == {"hr": "bpm"}


def test_fill_gaps_does_not_share_units() -> None:
    src = _ts({"hr": "bpm"})
    _assert_units_not_shared(src, src.fill_gaps())


@pytest.mark.parametrize("mode", [None, BinMode.RAW])
def test_change_interval_does_not_share_units(mode: BinMode | None) -> None:
    src = _ts({"hr": "bpm"})
    _assert_units_not_shared(src, src.change_interval(2 * H, mode=mode))


@SLIDE_PATHS
def test_slide_does_not_share_units(
    agg: typing.Callable[[pl.Series], typing.Any],
    left_closed: bool,
    full_window: bool,
    rolling_results: int,
    rolling_spy: list[pl.DataFrame],
) -> None:
    src = _ts({"hr": "bpm"})
    out = slide(src, {"hr": agg}, before=H, left_closed=left_closed, full_window=full_window)
    assert len(rolling_spy) == rolling_results
    _assert_units_not_shared(src, out)


def test_win_expand_does_not_share_units() -> None:
    src = _win()
    out = src.expand()
    assert out.units == {"v": "mg"}
    assert out.units is not src.units
    assert out.units is not None
    out.units["v"] = "changed"
    assert src.units == {"v": "mg"}
