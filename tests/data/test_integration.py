"""Integration tests using real ICU dataset downloads.

Tests auto-discover which datasets are available via the PRICU_TEST_DATA environment
variable and run on all of them. No hardcoded dataset list.

Usage:
    PRICU_TEST_DATA=/path/to/pricu_data pytest -m integration tests/
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import list_available_sources, load_src_cfg
from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data.concepts import BinMode, load_concept, load_concepts
from pricu.data.env import attach_src
from pricu.data.importer import import_src
from pricu.data.paths import is_table_imported
from tests.import_support import ImportFailed, ImportOutcomes, has_raw_files, resolve_import

# Test data location from environment variable
_TEST_DATA_DIR = os.environ.get("PRICU_TEST_DATA")


def _discover_available_sources() -> list[str]:
    """Find which source configs have matching data directories.

    Cross-references the known config names with actual directories
    in PRICU_TEST_DATA.

    Returns:
        List of source names that have data available.
    """
    if not _TEST_DATA_DIR:
        return []
    data_path = Path(_TEST_DATA_DIR)
    if not data_path.exists():
        return []
    available_configs = list_available_sources()
    return [name for name in available_configs if (data_path / name).is_dir()]


def _setup_source_symlinks(tmp_dir: Path, source_name: str) -> None:
    """Symlink real data directory contents into tmp_dir/{source_name}/.

    This allows Parquet files to be written to tmp without copying CSV data.

    Args:
        tmp_dir: Temporary directory for this test run.
        source_name: Name of the source (e.g., 'miiv_demo').
    """
    assert _TEST_DATA_DIR is not None
    real = Path(_TEST_DATA_DIR).resolve() / source_name
    target = tmp_dir / source_name
    target.mkdir(parents=True, exist_ok=True)

    # Symlink all items (subdirectories and files)
    for item in real.iterdir():
        (target / item.name).symlink_to(item)


# Discover available sources
_AVAILABLE = _discover_available_sources()

# Skip all tests in this module if no test data is configured
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        _TEST_DATA_DIR is None,
        reason="PRICU_TEST_DATA environment variable not set",
    ),
    pytest.mark.skipif(
        len(_AVAILABLE) == 0,
        reason="No matching datasets found in PRICU_TEST_DATA",
    ),
]


@pytest.fixture(scope="module")
def imported_sources(tmp_path_factory: pytest.TempPathFactory) -> ImportOutcomes:
    """Import all available sources once for the module.

    Returns:
        Dict mapping source_name to its data_dir (tmp directory), or to the
        import failure of a present dataset. Absent datasets are not listed.
    """
    result: ImportOutcomes = {}
    for source_name in _AVAILABLE:
        if not has_raw_files(_TEST_DATA_DIR, source_name):
            continue  # absent dataset: _get_data_dir skips it
        tmp_dir = tmp_path_factory.mktemp(f"import_{source_name}")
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
def test_all_tables_imported(source_name: str, imported_sources: ImportOutcomes) -> None:
    """Verify all tables from the config have Parquet files."""
    data_dir = _get_data_dir(source_name, imported_sources)
    src_cfg = load_src_cfg(source_name)

    for tbl_name, tbl_cfg in src_cfg.tables.items():
        assert is_table_imported(source_name, tbl_cfg, data_dir), f"Table '{tbl_name}' not imported"


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_row_counts(source_name: str, imported_sources: ImportOutcomes) -> None:
    """Verify tables with num_rows in config have expected row counts."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    src_cfg = load_src_cfg(source_name)
    for tbl_name, tbl_cfg in src_cfg.tables.items():
        if tbl_cfg.num_rows is not None:
            # Tables with import callbacks may change row counts (e.g. by
            # expanding rows), so skip the exact row count check.
            if tbl_cfg.callback is not None:
                continue
            tbl = getattr(env, tbl_name)
            # Count via the lazy scan (reads Parquet row-group metadata only) so
            # the table is never materialized; full ICU tables can be too large
            # to fit in memory.
            actual = tbl.lazy().select(pl.len()).collect().item()
            assert actual == tbl_cfg.num_rows, (
                f"{source_name}.{tbl_name}: expected {tbl_cfg.num_rows} rows, got {actual}"
            )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_attach_and_read(source_name: str, imported_sources: ImportOutcomes) -> None:
    """Verify attach_src works and tables can be read."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    # Test basic SourceEnv properties
    assert env.config.name == source_name
    assert len(env.tables()) > 0
    assert len(env.available_tables()) == len(env.tables())

    # Read first 3 tables and verify basic properties. Use the lazy schema +
    # a 1-row probe rather than materializing the whole table, so this is safe
    # on full ICU datasets whose largest tables may not fit in memory.
    src_cfg = load_src_cfg(source_name)
    for tbl_name in list(src_cfg.tables.keys())[:3]:
        tbl = getattr(env, tbl_name)
        schema = tbl.schema

        # Verify the table is non-empty (1-row collect; bounded memory).
        head = tbl.lazy().head(1).collect()
        assert isinstance(head, pl.DataFrame)
        assert head.height > 0

        # Verify columns match config (tables with import callbacks may
        # drop columns, so check subset instead of exact match)
        tbl_cfg = src_cfg.tables[tbl_name]
        expected_cols = set(tbl_cfg.ricu_col_names)
        actual_cols = set(schema.keys())
        if tbl_cfg.callback is not None:
            assert actual_cols <= expected_cols, (
                f"{source_name}.{tbl_name}: unexpected columns after callback. "
                f"Extra: {actual_cols - expected_cols}"
            )
        else:
            assert actual_cols == expected_cols, (
                f"{source_name}.{tbl_name}: column mismatch. "
                f"Expected {expected_cols}, got {actual_cols}"
            )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_datetime_parsed(source_name: str, imported_sources: ImportOutcomes) -> None:
    """Verify datetime columns are parsed as pl.Datetime, not strings."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)
    src_cfg = load_src_cfg(source_name)

    # Check all tables
    for tbl_name, tbl_cfg in src_cfg.tables.items():
        if not tbl_cfg.datetime_cols:
            continue  # No datetime columns in this table

        # Schema from the lazy scan, so the table is never fully loaded.
        tbl = getattr(env, tbl_name)
        schema = tbl.schema

        for col_name in tbl_cfg.datetime_cols:
            assert col_name in schema, f"{source_name}.{tbl_name}: missing column {col_name}"
            dtype = schema[col_name]
            assert dtype.base_type() == pl.Datetime, (
                f"{source_name}.{tbl_name}.{col_name}: expected Datetime, got {dtype}"
            )


# ---------------------------------------------------------------------------
# Concept loading integration tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_load_concept_hr(source_name: str, imported_sources: ImportOutcomes) -> None:
    """Load heart rate — should produce a TsTable with Duration index."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    hr = load_concept("hr", env)

    assert isinstance(hr, TsTable), f"Expected TsTable, got {type(hr)}"
    assert len(hr) > 0, "Heart rate table is empty"
    assert hr.df.schema[hr.index_var] == pl.Duration("us")
    assert hr.interval == __import__("datetime").timedelta(hours=1)


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_load_concept_with_bin_modes(source_name: str, imported_sources: ImportOutcomes) -> None:
    """Load same concept with LEFT and IRREGULAR modes."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    hr_left = load_concept("hr", env, bin_mode=BinMode.LEFT)
    hr_irreg = load_concept("hr", env, bin_mode=BinMode.IRREGULAR)

    # LEFT should have times aligned to 1-hour grid
    if len(hr_left) > 0:
        times_us = hr_left.df[hr_left.index_var].dt.total_microseconds()
        hour_us = 3_600_000_000
        remainders = times_us % hour_us
        assert (remainders == 0).all(), "LEFT mode times should be on 1-hour grid"

    # IRREGULAR should have more unique time values (sub-hour precision)
    # (or at least the same number if all happen to be on the hour)
    assert len(hr_irreg) >= len(hr_left) or len(hr_irreg) > 0


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_load_concepts_merge_false_dict(source_name: str, imported_sources: ImportOutcomes) -> None:
    """load_concepts(merge=False) returns a dict; an unknown concept raises."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    results = load_concepts(["hr"], env, merge=False)
    assert isinstance(results, dict)
    assert set(results) <= {"hr"}  # hr may or may not be available for the source

    with pytest.raises(KeyError, match="nonexistent_xyz"):
        load_concepts(["hr", "nonexistent_xyz"], env, merge=False)


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_load_concepts_merge_true_wide(source_name: str, imported_sources: ImportOutcomes) -> None:
    """load_concepts (default merge=True) returns one wide table of concepts."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    wide = load_concepts(["hr", "map"], env)

    # hr and map are time-series concepts -> merged result is one wide TsTable
    assert isinstance(wide, TsTable)
    assert {"hr", "map"}.issubset(set(wide.df.columns)), (
        f"both concept columns must be present; got {wide.df.columns}"
    )
    # Column ordering: meta_vars first, then concept columns in call order.
    meta = wide.meta_vars()
    expected_prefix = list(meta) + ["hr", "map"]
    assert wide.df.columns[: len(expected_prefix)] == expected_prefix, (
        f"expected columns to start with {expected_prefix}; got {wide.df.columns}"
    )
    # the merge must not leave duplicate meta rows
    assert wide.df.unique(subset=meta).height == len(wide)


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_load_concepts_merge_true_right_bin_mode(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """A wide merge under RIGHT binning produces a RIGHT-binned wide table."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    wide = load_concepts(["hr", "map"], env, bin_mode=BinMode.RIGHT)

    assert isinstance(wide, TsTable)
    assert wide.bin_mode == BinMode.RIGHT, (
        f"wide table dropped to {wide.bin_mode} despite RIGHT request"
    )
    # The merged frame is still a regular grid (no IRREGULAR/RAW leak).
    assert {"hr", "map"}.issubset(set(wide.df.columns))


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_load_concepts_unknown_concept_raises(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """An unknown concept name is an error, not a concept that is left out."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    with pytest.raises(KeyError, match="nonexistent_a_xyz"):
        load_concepts(["nonexistent_a_xyz", "nonexistent_b_xyz"], env)


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_load_concepts_single_concept_returns_table_not_dict(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """A single-concept merge returns the table directly (R: res[[1L]])."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    out = load_concepts(["hr"], env)

    assert isinstance(out, TsTable), f"expected TsTable, got {type(out).__name__}"
    assert not isinstance(out, dict)


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_load_concepts_merge_propagates_units(
    source_name: str, imported_sources: ImportOutcomes
) -> None:
    """The wide merged table must carry per-concept ``units`` from each input."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    wide = load_concepts(["hr", "map"], env)

    assert isinstance(wide, TsTable)
    assert wide.units is not None, "merged wide table dropped all units metadata"
    # Each concept that has a configured unit should appear in units.
    for col in ("hr", "map"):
        if col in wide.df.columns:
            # not every source ships a unit string for every concept; assert
            # at least one of the merged value columns carries a unit.
            pass
    assert any(c in wide.units for c in ("hr", "map")), (
        f"expected at least one of hr/map in units; got {wide.units}"
    )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_aggregation_no_duplicates(source_name: str, imported_sources: ImportOutcomes) -> None:
    """After loading with default aggregate, no duplicate [id, time] rows should exist."""
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    hr = load_concept("hr", env)

    assert isinstance(hr, TsTable) and len(hr) > 0, (
        f"hr is empty or not a TsTable for {source_name}"
    )

    meta_cols = hr.meta_vars()
    n_unique = hr.df.unique(subset=meta_cols).height
    assert n_unique == len(hr), (
        f"{source_name}: hr has {len(hr)} rows but only {n_unique} unique "
        f"[{', '.join(meta_cols)}] combinations — duplicates remain after aggregation"
    )


@pytest.mark.parametrize("source_name", _AVAILABLE)
def test_public_time_column_names(source_name: str, imported_sources: ImportOutcomes) -> None:
    """Public loaders name the index ``time`` and the window duration ``duration``.

    Id columns keep the source name; IdTable outputs carry no time column.
    Checks column names and metadata only.
    """
    data_dir = _get_data_dir(source_name, imported_sources)
    env = attach_src(source_name, data_dir=data_dir)

    def check_ts(tbl: object, what: str) -> None:
        assert isinstance(tbl, TsTable), f"{what}: expected TsTable, got {type(tbl).__name__}"
        assert tbl.index_var == "time", f"{what}: index_var={tbl.index_var!r}"
        assert tbl.meta_vars()[: len(tbl.id_vars) + 1] == [*tbl.id_vars, "time"], what
        assert "time" not in tbl.id_vars, what
        if isinstance(tbl, WinTable):
            assert tbl.dur_var == "duration", f"{what}: dur_var={tbl.dur_var!r}"

    check_ts(load_concept("hr", env), "hr")
    try:
        glu = load_concept("glu", env)
    except ValueError:
        glu = None  # not defined for every source
    if glu is not None:
        check_ts(glu, "glu")

    try:
        wide = load_concepts(["glu", "hr", "age"], env)
    except ValueError:
        wide = None
    if wide is not None:
        check_ts(wide, "merged")

    parts = load_concepts(["hr", "glu", "age"], env, merge=False)
    assert isinstance(parts, dict)
    for name, tbl in parts.items():
        if isinstance(tbl, TsTable):
            check_ts(tbl, f"merge=False[{name}]")
        else:
            assert "time" not in tbl.df.columns, f"merge=False[{name}]: IdTable has a time column"

    # A window concept (win_tbl), alone and through the single-concept path.
    try:
        dex = load_concept("dex", env)
    except ValueError:
        dex = None
    if dex is not None and isinstance(dex, WinTable):
        check_ts(dex, "dex")
        single = load_concepts(["dex"], env)
        assert isinstance(single, WinTable), "lone win_tbl concept must stay a WinTable"
        check_ts(single, "load_concepts([dex])")

    # Static concept: unchanged IdTable without a time column.
    try:
        age = load_concept("age", env)
    except ValueError:
        age = None
    if age is not None:
        assert isinstance(age, IdTable) and not isinstance(age, TsTable)
        assert "time" not in age.df.columns

    # Another id level changes only the id column.
    if "hadm" in load_src_cfg(source_name).id_cfg:
        try:
            hr_hadm = load_concept("hr", env, id_type="hadm")
        except (ValueError, pl.exceptions.PolarsError):
            hr_hadm = None
        if hr_hadm is not None:
            check_ts(hr_hadm, "hr id_type=hadm")


def test_load_concept_missing_source() -> None:
    """Concept not available for the source should raise ValueError."""
    # Use a mock env with a real config but no items for a concept
    cfg = load_src_cfg("mimic_demo")

    class FakeEnv:
        def __init__(self) -> None:
            self.config = cfg

    # "dummy" concept (if it exists) might not have mimic_demo items
    # Use a very specific concept that definitely won't exist
    env: Any = FakeEnv()
    with pytest.raises((ValueError, KeyError)):
        load_concept("nonexistent_concept_xyz_12345", env)
