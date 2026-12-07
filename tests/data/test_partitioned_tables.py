"""Partitioned tables: a whole-table scan needs all partitions; empty ones keep the schema."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from pricu.config.models import ColSpec, ColumnConfig, PartitionConfig, TableConfig
from pricu.data import import_callbacks
from pricu.data.env import SourceTable
from pricu.data.importer import import_src, import_table
from pricu.data.paths import imported_partition_path, is_table_imported


def _cfg(files: list[str] | None = None, breaks: list[int] | None = None) -> TableConfig:
    return TableConfig(
        table_name="obs",
        files=files or ["obs.csv"],
        cols={
            "subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER),
            "itemid": ColumnConfig(name="itemid", spec=ColSpec.INTEGER),
            "value": ColumnConfig(name="value", spec=ColSpec.DOUBLE),
        },
        partitioning=PartitionConfig(col="itemid", breaks=breaks or [200, 400]),
    )


def _frame(item: int) -> pl.DataFrame:
    return pl.DataFrame({"subject_id": [1, 2], "itemid": [item, item], "value": [1.0, 2.0]})


def _write_partition(data_dir: Path, i: int, df: pl.DataFrame) -> None:
    path = imported_partition_path("src", "obs", i, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


class TestLazyRequiresAllPartitions:
    """A whole-table scan must not silently use a subset of partitions."""

    def test_partial_table_is_not_reported_as_imported(self, tmp_path: Path) -> None:
        """Guard: ``is_table_imported`` requires every partition."""
        _write_partition(tmp_path, 0, _frame(100))  # interrupted import: 1 of 3
        assert not is_table_imported("src", _cfg(), tmp_path)

    def test_lazy_rejects_incomplete_partitioned_table(self, tmp_path: Path) -> None:
        cfg = _cfg()  # 3 expected partitions
        _write_partition(tmp_path, 0, _frame(100))  # interrupted import: 1 of 3

        tbl = SourceTable(cfg, "src", tmp_path)
        with pytest.raises(FileNotFoundError, match=r"obs.*src.*1\.parquet.*2\.parquet") as excinfo:
            tbl.lazy()
        assert "import_src(..., force=True)" in str(excinfo.value)
        assert "force" in inspect.signature(import_src).parameters

    def test_lazy_without_any_partition_asks_for_import(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="import_src"):
            SourceTable(_cfg(), "src", tmp_path).lazy()

    def test_lazy_accepts_complete_partitioned_table(self, tmp_path: Path) -> None:
        cfg = _cfg()
        for i, item in enumerate([100, 300, 500]):
            _write_partition(tmp_path, i, _frame(item))
        assert SourceTable(cfg, "src", tmp_path).lazy().collect().height == 6

    def test_scan_partitions_subset_still_works(self, tmp_path: Path) -> None:
        cfg = _cfg()
        _write_partition(tmp_path, 0, _frame(100))
        _write_partition(tmp_path, 2, _frame(500))
        tbl = SourceTable(cfg, "src", tmp_path)
        assert tbl.scan_partitions([2]).collect().height == 2
        with pytest.raises(FileNotFoundError):
            tbl.scan_partitions([1])


class TestParquetImportEmptyPartition:
    """Empty partitions from the parquet import path must keep the table schema."""

    @staticmethod
    def _import(tmp_path: Path, items: list[int], breaks: list[int]) -> TableConfig:
        cfg = _cfg(files=["obs/csv/part-0.csv"], breaks=breaks)
        n = len(items)
        src = pl.DataFrame(
            {"subject_id": list(range(n)), "itemid": items, "value": [1.0] * n},
            schema={"subject_id": pl.Int64, "itemid": pl.Int64, "value": pl.Float64},
        )
        pq = tmp_path / "src" / "obs" / "parquet" / "part-0.parquet"
        pq.parent.mkdir(parents=True)
        src.write_parquet(pq)
        import_table("src", cfg, data_dir=tmp_path, verbose=False)
        return cfg

    def test_empty_partition_has_table_columns(self, tmp_path: Path) -> None:
        cfg = self._import(tmp_path, [100, 500], [200, 400])  # partition 1 empty
        empty = pl.read_parquet(imported_partition_path("src", "obs", 1, tmp_path))
        assert empty.height == 0
        assert empty.columns == ["subject_id", "itemid", "value"]
        assert (
            empty.schema
            == pl.read_parquet(imported_partition_path("src", "obs", 0, tmp_path)).schema
        )
        assert cfg.partitioning is not None

    def test_scan_all_partitions_with_empty_first(self, tmp_path: Path) -> None:
        cfg = self._import(tmp_path, [300, 500], [200, 400])  # partition 0 empty
        df = SourceTable(cfg, "src", tmp_path).lazy().collect()
        assert df.height == 2
        assert set(df.columns) == {"subject_id", "itemid", "value"}

    def test_all_partitions_empty_keeps_table_schema(self, tmp_path: Path) -> None:
        cfg = self._import(tmp_path, [], [200, 400])
        df = SourceTable(cfg, "src", tmp_path).lazy().collect()
        assert df.height == 0
        assert df.schema == {"subject_id": pl.Int64, "itemid": pl.Int64, "value": pl.Float64}

    def test_scan_all_partitions_with_empty_middle(self, tmp_path: Path) -> None:
        """Guard: an empty middle partition does not break the scan."""
        cfg = self._import(tmp_path, [100, 500], [200, 400])  # partition 1 empty
        df = SourceTable(cfg, "src", tmp_path).lazy().collect()
        assert df.height == 2
        assert set(df.columns) == {"subject_id", "itemid", "value"}


class TestParquetImportEmptyPartitionWithCallback:
    """Empty partitions stay empty and typed when a table callback is configured."""

    @staticmethod
    def _import(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        callback: Callable[[pl.DataFrame], pl.DataFrame],
        items: list[int],
    ) -> TableConfig:
        monkeypatch.setitem(import_callbacks.TABLE_CALLBACKS, "synthetic", callback)
        # CSV names differ from ricu names: the rename is deferred until after the callback.
        cfg = TableConfig(
            table_name="obs",
            files=["obs/csv/part-0.csv"],
            callback="synthetic",
            cols={
                "subject_id": ColumnConfig(name="pid", spec=ColSpec.INTEGER),
                "itemid": ColumnConfig(name="item", spec=ColSpec.INTEGER),
                "value": ColumnConfig(name="val", spec=ColSpec.DOUBLE),
            },
            partitioning=PartitionConfig(col="itemid", breaks=[200, 400]),
        )
        n = len(items)
        src = pl.DataFrame(
            {"pid": list(range(n)), "item": items, "val": [1.0] * n},
            schema={"pid": pl.Int64, "item": pl.Int64, "val": pl.Float64},
        )
        pq = tmp_path / "src" / "obs" / "parquet" / "part-0.parquet"
        pq.parent.mkdir(parents=True)
        src.write_parquet(pq)
        import_table("src", cfg, data_dir=tmp_path, verbose=False)
        return cfg

    @staticmethod
    def _add_flag(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(pl.col("val").mul(2).alias("val2"))

    @staticmethod
    def _count_rows(df: pl.DataFrame) -> pl.DataFrame:
        # An ungrouped aggregate yields one row even for empty input.
        return pl.DataFrame({"n": [df.height]})

    def test_mixed_empty_partition_has_callback_schema(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = self._import(tmp_path, monkeypatch, self._add_flag, [100, 500])
        parts = [
            pl.read_parquet(imported_partition_path("src", "obs", i, tmp_path)) for i in range(3)
        ]
        assert [p.height for p in parts] == [1, 0, 1]
        assert parts[1].schema == parts[0].schema
        assert parts[0].columns == ["subject_id", "itemid", "value", "val2"]
        assert "__partition__" not in parts[1].columns
        assert SourceTable(cfg, "src", tmp_path).lazy().collect().height == 2

    def test_all_empty_partitions_stay_empty_despite_callback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._import(tmp_path, monkeypatch, self._count_rows, [])
        for i in range(3):
            part = pl.read_parquet(imported_partition_path("src", "obs", i, tmp_path))
            assert part.height == 0
            assert part.columns == ["n"]

    def test_all_empty_partitions_keep_callback_schema(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._import(tmp_path, monkeypatch, self._add_flag, [])
        expected = {
            "subject_id": pl.Int64,
            "itemid": pl.Int64,
            "value": pl.Float64,
            "val2": pl.Float64,
        }
        for i in range(3):
            part = pl.read_parquet(imported_partition_path("src", "obs", i, tmp_path))
            assert part.height == 0
            assert part.schema == expected


def test_no_source_files_is_a_clear_error(tmp_path: Path) -> None:
    cfg = _cfg().model_copy(update={"files": []})
    with pytest.raises(ValueError, match="no source files"):
        import_table("src", cfg, data_dir=tmp_path, verbose=False)
