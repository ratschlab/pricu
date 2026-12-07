"""Tests for SourceEnv and SourceTable lazy loading."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import polars as pl
import pytest

from pricu.config.models import (
    ColSpec,
    ColumnConfig,
    IdLevelConfig,
    PartitionConfig,
    SourceConfig,
    TableConfig,
)
from pricu.data.env import (
    SourceEnv,
    SourceTable,
    _registry,
    attach_src,
    attached_srcs,
    detach_src,
    get_src,
)


def _make_source_cfg(name: str = "test_src") -> SourceConfig:
    """Create a minimal SourceConfig for testing."""
    return SourceConfig(
        name=name,
        id_cfg={"patient": IdLevelConfig(id="subject_id", position=1)},
        tables={
            "patients": TableConfig(
                table_name="patients",
                files=["patients.csv"],
                cols={
                    "subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER),
                    "gender": ColumnConfig(name="gender", spec=ColSpec.CHARACTER),
                },
            ),
            "vitals": TableConfig(
                table_name="vitals",
                files=["vitals.csv"],
                cols={
                    "subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER),
                    "hr": ColumnConfig(name="hr", spec=ColSpec.DOUBLE),
                },
                partitioning=PartitionConfig(col="subject_id", breaks=[50]),
            ),
        },
    )


def _write_parquet(path: Path, df: pl.DataFrame) -> None:
    """Helper to write a Parquet file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


@pytest.fixture()
def source_with_data(tmp_path: Path) -> tuple[SourceConfig, Path]:
    """Create source config and write sample Parquet files."""
    cfg = _make_source_cfg()

    # Write patients.parquet
    patients_df = pl.DataFrame({"subject_id": [1, 2, 3], "gender": ["M", "F", "M"]})
    _write_parquet(tmp_path / "test_src" / "patients.parquet", patients_df)

    # Write vitals partitions
    vitals_p0 = pl.DataFrame({"subject_id": [10, 20], "hr": [80.0, 85.0]})
    vitals_p1 = pl.DataFrame({"subject_id": [60, 70], "hr": [90.0, 75.0]})
    _write_parquet(tmp_path / "test_src" / "vitals" / "0.parquet", vitals_p0)
    _write_parquet(tmp_path / "test_src" / "vitals" / "1.parquet", vitals_p1)

    return cfg, tmp_path


class TestSourceTable:
    def test_columns_from_config(self, tmp_path: Path) -> None:
        """Columns should come from config without any I/O."""
        cfg = _make_source_cfg()
        tbl = SourceTable(cfg.tables["patients"], "test_src", tmp_path)
        assert tbl.columns == ["subject_id", "gender"]

    def test_df_loads_data(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        tbl = SourceTable(cfg.tables["patients"], "test_src", data_dir)
        df = tbl.df
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 3
        assert set(df.columns) == {"subject_id", "gender"}

    def test_df_is_cached(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        tbl = SourceTable(cfg.tables["patients"], "test_src", data_dir)
        df1 = tbl.df
        df2 = tbl.df
        assert df1 is df2  # Same object (cached)

    def test_lazy_returns_lazyframe(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        tbl = SourceTable(cfg.tables["patients"], "test_src", data_dir)
        lf = tbl.lazy()
        assert isinstance(lf, pl.LazyFrame)

    def test_scan_partitions(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        tbl = SourceTable(cfg.tables["vitals"], "test_src", data_dir)

        # Scan just partition 0
        lf = tbl.scan_partitions([0])
        df = lf.collect()
        assert all(df["subject_id"] <= 50)

    def test_scan_partitions_non_partitioned_raises(
        self, source_with_data: tuple[SourceConfig, Path]
    ) -> None:
        cfg, data_dir = source_with_data
        tbl = SourceTable(cfg.tables["patients"], "test_src", data_dir)
        with pytest.raises(ValueError, match="not partitioned"):
            tbl.scan_partitions([0])

    def test_clear_cache(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        tbl = SourceTable(cfg.tables["patients"], "test_src", data_dir)
        _ = tbl.df  # Load
        tbl.clear_cache()
        assert tbl._cached_df is None

    def test_missing_parquet_raises(self, tmp_path: Path) -> None:
        cfg = _make_source_cfg()
        tbl = SourceTable(cfg.tables["patients"], "test_src", tmp_path)
        with pytest.raises(FileNotFoundError, match="Run import_src"):
            _ = tbl.df

    def test_schema(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        tbl = SourceTable(cfg.tables["patients"], "test_src", data_dir)
        schema = tbl.schema
        assert "subject_id" in schema
        assert "gender" in schema

    def test_repr(self, tmp_path: Path) -> None:
        cfg = _make_source_cfg()
        tbl = SourceTable(cfg.tables["patients"], "test_src", tmp_path)
        r = repr(tbl)
        assert "patients" in r
        assert "not loaded" in r


class TestSourceEnv:
    def test_tables(self) -> None:
        cfg = _make_source_cfg()
        env = SourceEnv(cfg)
        assert set(env.tables()) == {"patients", "vitals"}

    def test_getattr_access(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        env = SourceEnv(cfg, data_dir)
        tbl = env.patients
        assert isinstance(tbl, SourceTable)
        assert tbl.config.table_name == "patients"

    def test_getitem_access(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        env = SourceEnv(cfg, data_dir)
        tbl = env["vitals"]
        assert isinstance(tbl, SourceTable)

    def test_unknown_table_raises(self) -> None:
        cfg = _make_source_cfg()
        env = SourceEnv(cfg)
        with pytest.raises(AttributeError, match="no table 'nonexistent'"):
            _ = env.nonexistent

    def test_available_tables(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        env = SourceEnv(cfg, data_dir)
        available = env.available_tables()
        assert "patients" in available
        assert "vitals" in available

    def test_available_tables_empty(self, tmp_path: Path) -> None:
        cfg = _make_source_cfg()
        env = SourceEnv(cfg, tmp_path)
        assert env.available_tables() == []

    def test_config(self) -> None:
        cfg = _make_source_cfg()
        env = SourceEnv(cfg)
        assert env.config is cfg

    def test_clear_cache(self, source_with_data: tuple[SourceConfig, Path]) -> None:
        cfg, data_dir = source_with_data
        env = SourceEnv(cfg, data_dir)
        _ = env.patients.df  # Load
        env.clear_cache()

    def test_repr(self) -> None:
        cfg = _make_source_cfg()
        env = SourceEnv(cfg)
        r = repr(env)
        assert "test_src" in r


class TestGlobalRegistry:
    @pytest.fixture(autouse=True)
    def _clear_registry(self) -> Generator[None, None, None]:
        """Clear the global registry before and after each test."""
        _registry.clear()
        yield
        _registry.clear()

    def test_attach_and_get(self) -> None:
        cfg = _make_source_cfg()
        env = attach_src(cfg)
        assert isinstance(env, SourceEnv)
        assert get_src("test_src") is env

    def test_attached_srcs(self) -> None:
        cfg1 = _make_source_cfg("src1")
        cfg2 = _make_source_cfg("src2")
        attach_src(cfg1)
        attach_src(cfg2)
        srcs = attached_srcs()
        assert set(srcs.keys()) == {"src1", "src2"}

    def test_detach(self) -> None:
        cfg = _make_source_cfg()
        attach_src(cfg)
        detach_src("test_src")
        assert "test_src" not in attached_srcs()

    def test_detach_nonexistent_raises(self) -> None:
        with pytest.raises(KeyError, match="not attached"):
            detach_src("nonexistent")

    def test_get_nonexistent_raises(self) -> None:
        with pytest.raises(KeyError, match="not attached"):
            get_src("nonexistent")
