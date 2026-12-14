"""Tests for storage path management."""

from __future__ import annotations

from pathlib import Path

import pytest

from pricu.config.models import PartitionConfig, TableConfig
from pricu.data.paths import (
    data_dir,
    imported_partition_path,
    imported_table_path,
    is_table_imported,
    raw_csv_path,
    src_data_dir,
    table_parquet_paths,
)


class TestDataDir:
    def test_default_linux(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("PRICU_DATA_PATH", raising=False)
        monkeypatch.setattr("sys.platform", "linux")
        result = data_dir()
        assert result == Path.home() / ".local" / "share" / "pricu"

    def test_default_macos(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("PRICU_DATA_PATH", raising=False)
        monkeypatch.setattr("sys.platform", "darwin")
        result = data_dir()
        assert result == Path.home() / "Library" / "Application Support" / "pricu"

    def test_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PRICU_DATA_PATH", "/tmp/my_data")
        result = data_dir()
        assert result == Path("/tmp/my_data")

    def test_subdir(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PRICU_DATA_PATH", "/tmp/data")
        result = data_dir(subdir="mimic")
        assert result == Path("/tmp/data/mimic")

    def test_create(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("PRICU_DATA_PATH", str(tmp_path / "new_dir"))
        result = data_dir(create=True)
        assert result.exists()


class TestSrcDataDir:
    def test_basic(self, tmp_path: Path) -> None:
        result = src_data_dir("mimic", data_dir_override=tmp_path)
        assert result == tmp_path / "mimic"

    def test_create(self, tmp_path: Path) -> None:
        result = src_data_dir("mimic", data_dir_override=tmp_path, create=True)
        assert result.exists()


class TestRawCsvPath:
    def test_basic(self, tmp_path: Path) -> None:
        result = raw_csv_path(tmp_path / "mimic", "ADMISSIONS.csv.gz")
        assert result == tmp_path / "mimic" / "ADMISSIONS.csv.gz"


class TestImportedPaths:
    def test_table_path(self, tmp_path: Path) -> None:
        result = imported_table_path(tmp_path / "mimic", "admissions")
        assert result == tmp_path / "mimic" / "admissions.parquet"

    def test_partition_path(self, tmp_path: Path) -> None:
        result = imported_partition_path(tmp_path / "mimic", "chartevents", 3)
        assert result == tmp_path / "mimic" / "chartevents" / "3.parquet"


class TestTableParquetPaths:
    def test_non_partitioned(self, tmp_path: Path) -> None:
        cfg = TableConfig(table_name="admissions", files=["ADMISSIONS.csv"])
        paths = table_parquet_paths(tmp_path / "mimic", cfg)
        assert paths == [tmp_path / "mimic" / "admissions.parquet"]

    def test_partitioned(self, tmp_path: Path) -> None:
        cfg = TableConfig(
            table_name="chartevents",
            files=["CHARTEVENTS.csv"],
            partitioning=PartitionConfig(col="itemid", breaks=[100000]),
        )
        paths = table_parquet_paths(tmp_path / "mimic", cfg)
        assert len(paths) == 2
        assert paths[0] == tmp_path / "mimic" / "chartevents" / "0.parquet"
        assert paths[1] == tmp_path / "mimic" / "chartevents" / "1.parquet"


class TestIsTableImported:
    def test_not_imported(self, tmp_path: Path) -> None:
        cfg = TableConfig(table_name="admissions", files=["ADMISSIONS.csv"])
        assert not is_table_imported(tmp_path / "mimic", cfg)

    def test_imported(self, tmp_path: Path) -> None:
        cfg = TableConfig(table_name="admissions", files=["ADMISSIONS.csv"])
        path = tmp_path / "mimic" / "admissions.parquet"
        path.parent.mkdir(parents=True)
        path.touch()
        assert is_table_imported(tmp_path / "mimic", cfg)

    def test_partial_partition(self, tmp_path: Path) -> None:
        """If only some partitions exist, table is not fully imported."""
        cfg = TableConfig(
            table_name="chartevents",
            files=["CHARTEVENTS.csv"],
            partitioning=PartitionConfig(col="itemid", breaks=[100000]),
        )
        # Simulate an incomplete import.
        p0 = tmp_path / "mimic" / "chartevents" / "0.parquet"
        p0.parent.mkdir(parents=True)
        p0.touch()
        assert not is_table_imported(tmp_path / "mimic", cfg)
