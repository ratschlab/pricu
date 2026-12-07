"""Integration tests for cohort extraction on real ICU datasets.

Exercises ``stay_windows`` and ``extract_ts`` end-to-end across every dataset
available via ``PRICU_TEST_DATA``. Mirrors the discover/symlink/import fixture
pattern of ``test_integration.py``.

Usage:
    PRICU_TEST_DATA=/path/to/pricu_data pytest -m integration tests/
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from pricu.config.loader import list_available_sources
from pricu.core.tables import BinMode, IdTable, TsTable
from pricu.data.cohort import extract_ts, stay_windows
from pricu.data.env import attach_src
from pricu.data.importer import import_src
from tests.import_support import ImportFailed, ImportOutcomes, has_raw_files, resolve_import

_TEST_DATA_DIR = os.environ.get("PRICU_TEST_DATA")


def _discover_available_sources() -> list[str]:
    if not _TEST_DATA_DIR:
        return []
    data_path = Path(_TEST_DATA_DIR)
    if not data_path.exists():
        return []
    return [n for n in list_available_sources() if (data_path / n).is_dir()]


def _setup_source_symlinks(tmp_dir: Path, source_name: str) -> None:
    assert _TEST_DATA_DIR is not None
    real = Path(_TEST_DATA_DIR).resolve() / source_name
    target = tmp_dir / source_name
    target.mkdir(parents=True, exist_ok=True)
    for item in real.iterdir():
        (target / item.name).symlink_to(item)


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
        _setup_source_symlinks(tmp_dir, source_name)
        try:
            import_src(source_name, data_dir=tmp_dir, verbose=False)
        except Exception as exc:  # noqa: BLE001
            # Reported by _get_data_dir; the exception itself is not kept.
            result[source_name] = ImportFailed(type(exc).__name__)
            continue
        result[source_name] = tmp_dir
    return result


def _get_data_dir(source_name: str, imported_sources: ImportOutcomes) -> Path:
    """Data dir of an imported source: skips if absent, fails if its import failed."""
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
    # Windows should be well-formed (start <= end). Raw ICU data can contain
    # degenerate stays (discharge recorded before admission → negative
    # LOS), which the pipeline handles downstream — expand() clamps a negative
    # end to 0 and drops start>end rows. Tolerate a negligible fraction here;
    # a regression that inverts windows would make the vast majority
    # degenerate and still trip this.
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
    """extract_ts returns a dense (dyn, sta) pair on a real source."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    dyn, sta = extract_ts(
        ["hr"], env, id_type=None, interval=H, max_len=timedelta(days=14), clip=True
    )

    assert isinstance(dyn, TsTable)
    assert isinstance(sta, IdTable)
    # dyn and sta agree on the id column
    assert dyn.id_vars == sta.id_vars
    # no leftover duration column on the grid; result is a TsTable, not a WinTable
    assert "__dur__" not in dyn.df.columns
    from pricu.core.tables import WinTable

    assert not isinstance(dyn, WinTable)
    # the grid is gap-free per stay (check a few stays)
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
    """Static data stays one-row-per-stay — it is not broadcast onto the grid."""
    env = attach_src(source_name, data_dir=_get_data_dir(source_name, imported_sources))

    dyn, sta = extract_ts(
        ["hr"], env, id_type=None, interval=H, static=["age"], max_len=timedelta(days=7)
    )

    id_var = sta.id_vars[0]
    # sta has exactly one row per stay
    assert sta.df[id_var].n_unique() == sta.df.height
    # and is far smaller than the expanded dynamic grid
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
    """``extract_ts(bin_mode=RIGHT)`` produces a RIGHT-aligned grid that
    actually contains data — the join must not silently miss everything
    against a LEFT-snapped grid.
    """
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
    # Tag plumbing — the grid carries the active edge convention forward.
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

    # Non-trivial data-overlap gate: at least ONE stay has at least one
    # non-null hr cell. A regression where the RIGHT grid is misaligned with
    # the data would produce an all-null hr column and fail here loudly.
    hr_non_null = dyn.df["hr"].drop_nulls().len()
    assert hr_non_null > 0, (
        f"{source_name}: extract_ts(RIGHT) joined ZERO observations onto the "
        f"grid — the join is misaligned"
    )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_multivariate_right_bin_mode_smoke(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """Multivariate ``extract_ts(bin_mode=RIGHT)`` end-to-end on demo data.

    Confirms the full pipeline — wide merge, grid alignment, static side
    table, cohort filter — composes correctly under RIGHT, not just the
    single-concept smoke path. A regression in any of:

    - ``load_concepts(bin_mode=RIGHT)`` wide-merge tagging,
    - ``expand_to_grid`` mismatch raise vs. windows.bin_mode,
    - ``stay_windows(bin_mode=RIGHT)`` window snapping,

    would surface here as either a mismatch raise, an all-null dyn column,
    or a wrong bin_mode tag on the result.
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

    # Both concept columns made it onto the grid (the wide merge survived
    # RIGHT-mode propagation through load_concepts -> expand_to_grid).
    assert {"hr", "map"}.issubset(set(dyn.df.columns)), (
        f"{source_name}: dyn columns missing hr/map; got {dyn.df.columns}"
    )

    # Each dynamic column actually has observations on the RIGHT grid — i.e.
    # the multivariate join is aligned. A regression where the grid drifts
    # off the data would produce all-null columns here.
    for col in ("hr", "map"):
        non_null = dyn.df[col].drop_nulls().len()
        assert non_null > 0, (
            f"{source_name}: extract_ts(RIGHT) returned all-null {col!r} — "
            f"the multivariate join is misaligned"
        )

    # sta is still one-row-per-stay (static is not broadcast across the grid).
    id_var = sta.id_vars[0]
    assert sta.df[id_var].n_unique() == sta.df.height


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_extract_ts_left_vs_right_comparable_observation_counts(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """Metamorphic check on an imported source: LEFT and RIGHT must join comparable
    numbers of observations. A massive disparity (e.g. 0 under RIGHT but
    many under LEFT) signals a join-misalignment regression.
    """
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

    # The two modes assign every observation to a different bucket, so the
    # totals may differ slightly (boundary-snap behavior), but a healthy
    # implementation lands within an order of magnitude of each other.
    # A 100x disparity would mean one mode is silently dropping observations.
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
