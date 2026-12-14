"""Integration tests for ``stay_windows`` and ``extract_ts`` on imported ICU sources.

Runs on every source found under ``PRICU_TEST_DATA``. The fixtures discover, link
and import sources as in ``test_integration.py``.

Usage:
    PRICU_TEST_DATA=/path/to/pricu_data pytest -m integration tests/
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from pricu.core.tables import BinMode, IdTable, TsTable
from pricu.data.cohort import extract_ts, stay_windows
from pricu.data.env import attach_src
from pricu.data.importer import import_src
from tests.import_support import (
    ImportFailed,
    ImportOutcomes,
    discover_sources,
    has_raw_files,
    link_raw_files,
    resolve_import,
)

_TEST_DATA_DIR = os.environ.get("PRICU_TEST_DATA")


def _discover_available_sources() -> list[str]:
    return discover_sources(_TEST_DATA_DIR)


_AVAILABLE = _discover_available_sources()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(_TEST_DATA_DIR is None, reason="PRICU_TEST_DATA not set"),
    pytest.mark.skipif(len(_AVAILABLE) == 0, reason="No datasets in PRICU_TEST_DATA"),
]

H = timedelta(hours=1)


@pytest.fixture(scope="module")
def imported_sources(tmp_path_factory: pytest.TempPathFactory) -> ImportOutcomes:
    result: ImportOutcomes = {}
    for source_name in _AVAILABLE:
        if not has_raw_files(_TEST_DATA_DIR, source_name):
            continue  # absent dataset: _get_data_dir skips it
        tmp_dir = tmp_path_factory.mktemp(f"cohort_{source_name}")
        link_raw_files(_TEST_DATA_DIR, source_name, tmp_dir)
        try:
            import_src(source_name, data_dir=tmp_dir, verbose=False)
        except Exception as exc:  # noqa: BLE001
            # _get_data_dir reports the failure. Only the exception type is kept.
            result[source_name] = ImportFailed(type(exc).__name__)
            continue
        result[source_name] = tmp_dir
    return result


def _get_data_dir(source_name: str, imported_sources: ImportOutcomes) -> Path:
    """Return the import directory, skip absent sources, and fail on import errors."""
    return resolve_import(imported_sources, source_name)


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_stay_windows_smoke(source_name: str, imported_sources: ImportOutcomes) -> None:
    """stay_windows yields one valid window row per stay."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    win = stay_windows(env, id_type=None, interval=H)

    assert isinstance(win, IdTable)
    id_var = win.id_vars[0]
    assert {id_var, "start", "end"}.issubset(win.df.columns)
    # one row per stay
    assert win.df[id_var].n_unique() == win.df.height
    # Discharge before admission can produce an invalid window. The test allows
    # these within a tolerance to catch systematic inversions. Downstream,
    # expand() clamps negative ends to zero and drops windows with start > end.
    both = win.df.drop_nulls(["start", "end"])
    if both.height:
        degenerate = both.filter(pl.col("start") > pl.col("end")).height
        frac = degenerate / both.height
        assert frac < 0.01, (
            f"{source_name}: {degenerate}/{both.height} windows have start>end "
            f"({frac:.2%}) — expected a negligible fraction of raw-data artifacts"
        )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_smoke(source_name: str, imported_sources: ImportOutcomes) -> None:
    """``extract_ts`` returns a dense dynamic grid and a static table."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    dyn, sta = extract_ts(
        ["hr"], env, id_type=None, interval=H, max_len=timedelta(days=14), clip=True
    )

    assert isinstance(dyn, TsTable)
    assert isinstance(sta, IdTable)
    # dyn and sta agree on the id column
    assert dyn.id_vars == sta.id_vars
    # The grid is a TsTable, not a WinTable, with no leftover duration column.
    assert "__dur__" not in dyn.df.columns
    from pricu.core.tables import WinTable

    assert not isinstance(dyn, WinTable)
    # Check consecutive grid timestamps for gaps within each sampled stay.
    if dyn.df.height:
        idv, ix = dyn.id_vars[0], dyn.index_var
        sample = dyn.df[idv].unique().head(5)
        for sid in sample:
            ts = dyn.df.filter(dyn.df[idv] == sid).sort(ix)[ix]
            diffs = ts.diff().drop_nulls()
            assert all(d == H for d in diffs), f"{source_name}: grid has gaps"


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_static_not_broadcast(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """Static data keeps one row per stay and is not broadcast onto the grid."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    dyn, sta = extract_ts(
        ["hr"], env, id_type=None, interval=H, static=["age"], max_len=timedelta(days=7)
    )

    id_var = sta.id_vars[0]
    # sta has exactly one row per stay
    assert sta.df[id_var].n_unique() == sta.df.height
    # Compare table sizes to catch static rows broadcast across the grid.
    if dyn.df.height:
        assert sta.df.height <= dyn.df.height


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_patient_ids(source_name: str, imported_sources: ImportOutcomes) -> None:
    """A patient_ids cohort restricts both dyn and sta to those stays."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    win = stay_windows(env, id_type=None, interval=H)
    if win.df.height < 3:
        pytest.skip(f"{source_name}: too few stays")
    id_var = win.id_vars[0]
    cohort = win.df[id_var].head(3).to_list()

    dyn, sta = extract_ts(["hr"], env, id_type=None, interval=H, patient_ids=cohort)

    assert set(dyn.df[id_var].unique()) <= set(cohort)
    assert set(sta.df[sta.id_vars[0]].unique()) <= set(cohort)


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_no_static(source_name: str, imported_sources: ImportOutcomes) -> None:
    """With no static concepts, sta is the bare cohort id table."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    _dyn, sta = extract_ts(["hr"], env, id_type=None, interval=H)

    assert isinstance(sta, IdTable)
    # bare cohort table: just the id column
    assert sta.df.columns == sta.id_vars


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_right_bin_mode_smoke(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """``extract_ts(bin_mode=RIGHT)`` joins observations onto a RIGHT-aligned grid."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    dyn, sta = extract_ts(
        ["hr"],
        env,
        id_type=None,
        interval=H,
        max_len=timedelta(days=14),
        clip=True,
        bin_mode=BinMode.RIGHT,
    )

    assert isinstance(dyn, TsTable) and isinstance(sta, IdTable)
    # The grid retains the active bin mode.
    assert dyn.bin_mode == BinMode.RIGHT, (
        f"{source_name}: dyn.bin_mode={dyn.bin_mode}, expected RIGHT"
    )
    # Pure id-only sta carries no bin_mode (no time axis).
    assert sta.bin_mode is None, f"{source_name}: sta.bin_mode={sta.bin_mode}, expected None"

    if dyn.df.height == 0:
        pytest.skip(f"{source_name}: extract_ts(RIGHT) returned an empty grid")

    # Gap-free per stay (regression-equivalent to the LEFT smoke test).
    idv, ix = dyn.id_vars[0], dyn.index_var
    sample = dyn.df[idv].unique().head(5)
    for sid in sample:
        ts = dyn.df.filter(dyn.df[idv] == sid).sort(ix)[ix]
        diffs = ts.diff().drop_nulls()
        assert all(d == H for d in diffs), f"{source_name}: grid has gaps under RIGHT"

    # A misaligned RIGHT grid would leave the heart-rate column entirely null.
    hr_non_null = dyn.df["hr"].drop_nulls().len()
    assert hr_non_null > 0, (
        f"{source_name}: extract_ts(RIGHT) joined ZERO observations onto the "
        f"grid — the join is misaligned"
    )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_multivariate_right_bin_mode_smoke(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """Multivariate ``extract_ts(bin_mode=RIGHT)`` end to end.

    Covers the wide merge, grid alignment, static side table and cohort filter under
    RIGHT. A regression in ``load_concepts`` wide-merge tagging, the ``expand_to_grid``
    mismatch check or ``stay_windows`` window snapping shows up as a mismatch error, an
    all-null dynamic column or a wrong ``bin_mode`` tag.
    """
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    dyn, sta = extract_ts(
        ["hr", "map"],
        env,
        id_type=None,
        interval=H,
        max_len=timedelta(days=7),
        clip=True,
        static=["age"],
        bin_mode=BinMode.RIGHT,
    )

    # Wide grid tagged RIGHT; static side table is pure id-only (no bin_mode).
    assert isinstance(dyn, TsTable) and isinstance(sta, IdTable)
    assert dyn.bin_mode == BinMode.RIGHT
    assert sta.bin_mode is None

    if dyn.df.height == 0:
        pytest.skip(f"{source_name}: empty multivariate grid under RIGHT")

    # The grid retains the concept columns from the RIGHT-mode wide merge.
    assert {"hr", "map"}.issubset(set(dyn.df.columns)), (
        f"{source_name}: dyn columns missing hr/map; got {dyn.df.columns}"
    )

    # An all-null dynamic column can signal a misaligned RIGHT-mode join.
    for col in ("hr", "map"):
        non_null = dyn.df[col].drop_nulls().len()
        assert non_null > 0, (
            f"{source_name}: extract_ts(RIGHT) returned all-null {col!r} — "
            f"the multivariate join is misaligned"
        )

    # The static table keeps one row per stay.
    id_var = sta.id_vars[0]
    assert sta.df[id_var].n_unique() == sta.df.height


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_left_vs_right_comparable_observation_counts(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """Check that LEFT and RIGHT join comparable numbers of observations."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    dyn_l, _ = extract_ts(
        ["hr"],
        env,
        id_type=None,
        interval=H,
        max_len=timedelta(days=7),
        clip=True,
        bin_mode=BinMode.LEFT,
    )
    dyn_r, _ = extract_ts(
        ["hr"],
        env,
        id_type=None,
        interval=H,
        max_len=timedelta(days=7),
        clip=True,
        bin_mode=BinMode.RIGHT,
    )

    n_l = dyn_l.df["hr"].drop_nulls().len()
    n_r = dyn_r.df["hr"].drop_nulls().len()
    if n_l == 0 and n_r == 0:
        pytest.skip(f"{source_name}: no hr observations under either mode")

    # Snapping at window boundaries can change the counts. The ratio bounds
    # help detect substantial losses from a misaligned join.
    larger = max(n_l, n_r)
    smaller = min(n_l, n_r)
    assert smaller * 10 >= larger, (
        f"{source_name}: LEFT joined {n_l} observations, RIGHT joined {n_r} — "
        f"a disparity > 10x signals a grid-alignment bug"
    )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_time_column_name(source_name: str, imported_sources: ImportOutcomes) -> None:
    """``dyn`` uses the public ``time`` index, also with a window concept."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    dyn, sta = extract_ts(["hr", "dex"], env, interval=H, static=["age"])

    assert isinstance(dyn, TsTable)
    assert dyn.index_var == "time"
    assert dyn.df.columns[:2] == [dyn.id_vars[0], "time"]
    assert "duration" not in dyn.df.columns
    assert "time" not in sta.df.columns
