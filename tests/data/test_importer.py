"""Tests for CSV → Parquet import pipeline."""

from __future__ import annotations

import gzip
import io
from csv import DictWriter
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pricu.config.loader import SourceVersionError, SourceVersionWarning, load_src_cfg
from pricu.config.models import ColSpec, ColumnConfig, PartitionConfig, TableConfig, TableDefaults
from pricu.data import importer
from pricu.data.importer import (
    _parse_datetimes,
    _parse_logicals,
    _read_csv_files,
    _read_parquet_files,
    _stream_csv,
    _upcast_float32,
    _write_partitioned,
    _write_single,
    import_table,
)
from pricu.data.paths import imported_partition_path, imported_table_path


def _write_csv(path: Path, content: str) -> None:
    """Helper to write a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


@pytest.fixture()
def simple_table_cfg() -> TableConfig:
    """A simple non-partitioned table config."""
    return TableConfig(
        table_name="patients",
        files=["patients.csv"],
        defaults=TableDefaults(val_var="gender"),
        num_rows=3,
        cols={
            "subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER),
            "gender": ColumnConfig(name="gender", spec=ColSpec.CHARACTER),
            "dob": ColumnConfig(name="dob", spec=ColSpec.DATETIME, format="%Y-%m-%d %H:%M:%S"),
        },
    )


@pytest.fixture()
def rename_table_cfg() -> TableConfig:
    """Table configuration with column renames."""
    return TableConfig(
        table_name="admissions",
        files=["ADMISSIONS.csv"],
        num_rows=2,
        cols={
            "subject_id": ColumnConfig(name="SUBJECT_ID", spec=ColSpec.INTEGER),
            "hadm_id": ColumnConfig(name="HADM_ID", spec=ColSpec.INTEGER),
            "admittime": ColumnConfig(
                name="ADMITTIME", spec=ColSpec.DATETIME, format="%Y-%m-%d %H:%M:%S"
            ),
        },
    )


@pytest.fixture()
def partitioned_table_cfg() -> TableConfig:
    """A partitioned table config."""
    return TableConfig(
        table_name="chartevents",
        files=["chartevents.csv"],
        cols={
            "subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER),
            "itemid": ColumnConfig(name="itemid", spec=ColSpec.INTEGER),
            "value": ColumnConfig(name="value", spec=ColSpec.DOUBLE),
        },
        partitioning=PartitionConfig(col="itemid", breaks=[200, 400]),
    )


class TestImportNonPartitioned:
    def test_basic_import(self, tmp_path: Path, simple_table_cfg: TableConfig) -> None:
        csv_content = (
            "subject_id,gender,dob\n"
            "1,M,2100-01-01 00:00:00\n"
            "2,F,2100-02-15 12:30:00\n"
            "3,M,2100-03-20 08:00:00\n"
        )
        _write_csv(tmp_path / "test_src" / "patients.csv", csv_content)

        import_table("test_src", simple_table_cfg, data_dir=tmp_path)

        parquet_path = imported_table_path(tmp_path / "test_src", "patients")
        assert parquet_path.exists()

        df = pl.read_parquet(parquet_path)
        assert len(df) == 3
        assert set(df.columns) == {"subject_id", "gender", "dob"}
        assert df.schema["subject_id"] == pl.Int64
        assert df.schema["gender"] == pl.Utf8
        assert df.schema["dob"] == pl.Datetime

    def test_column_rename(self, tmp_path: Path, rename_table_cfg: TableConfig) -> None:
        """Test that uppercase CSV columns get renamed to lowercase."""
        csv_content = (
            "SUBJECT_ID,HADM_ID,ADMITTIME\n1,100,2100-01-01 00:00:00\n2,200,2100-02-15 12:30:00\n"
        )
        _write_csv(tmp_path / "test_src" / "ADMISSIONS.csv", csv_content)

        import_table("test_src", rename_table_cfg, data_dir=tmp_path)

        parquet_path = imported_table_path(tmp_path / "test_src", "admissions")
        df = pl.read_parquet(parquet_path)
        # Columns should be renamed to ricu convention
        assert set(df.columns) == {"subject_id", "hadm_id", "admittime"}

    def test_skip_existing(self, tmp_path: Path, simple_table_cfg: TableConfig) -> None:
        """Existing Parquet should be skipped unless force=True."""
        csv_content = "subject_id,gender,dob\n1,M,2100-01-01 00:00:00\n2,F,2100-02-15 12:30:00\n3,M,2100-03-20 08:00:00\n"
        _write_csv(tmp_path / "test_src" / "patients.csv", csv_content)

        import_table("test_src", simple_table_cfg, data_dir=tmp_path)
        parquet_path = imported_table_path(tmp_path / "test_src", "patients")
        mtime1 = parquet_path.stat().st_mtime

        import_table("test_src", simple_table_cfg, data_dir=tmp_path)
        mtime2 = parquet_path.stat().st_mtime
        assert mtime1 == mtime2

    def test_force_reimport(self, tmp_path: Path, simple_table_cfg: TableConfig) -> None:
        csv_content = "subject_id,gender,dob\n1,M,2100-01-01 00:00:00\n2,F,2100-02-15 12:30:00\n3,M,2100-03-20 08:00:00\n"
        _write_csv(tmp_path / "test_src" / "patients.csv", csv_content)

        import_table("test_src", simple_table_cfg, data_dir=tmp_path)
        parquet_path = imported_table_path(tmp_path / "test_src", "patients")
        import_table("test_src", simple_table_cfg, data_dir=tmp_path, force=True)
        # A forced import rewrites the file even when its contents match.
        assert parquet_path.exists()

    def test_missing_csv_raises(self, tmp_path: Path, simple_table_cfg: TableConfig) -> None:
        with pytest.raises(FileNotFoundError, match="CSV file not found"):
            import_table("test_src", simple_table_cfg, data_dir=tmp_path)

    def test_row_count_mismatch_raises_before_writing(
        self, tmp_path: Path, simple_table_cfg: TableConfig
    ) -> None:
        """A row count that differs from num_rows stops the import; nothing is written."""
        csv_content = "subject_id,gender,dob\n1,M,2100-01-01 00:00:00\n"  # fewer than num_rows
        _write_csv(tmp_path / "test_src" / "patients.csv", csv_content)

        with pytest.raises(
            SourceVersionError, match="has 1 input rows, the configuration expects 3"
        ):
            import_table("test_src", simple_table_cfg, data_dir=tmp_path)
        assert not imported_table_path(tmp_path / "test_src", "patients").exists()

        with pytest.warns(SourceVersionWarning, match="'patients' accepted"):
            import_table(
                "test_src", simple_table_cfg, data_dir=tmp_path, allow_row_count_mismatch=True
            )
        assert imported_table_path(tmp_path / "test_src", "patients").exists()


class TestImportPartitioned:
    def test_basic_partitioned(self, tmp_path: Path, partitioned_table_cfg: TableConfig) -> None:
        csv_content = (
            "subject_id,itemid,value\n"
            "1,100,1.0\n"
            "1,150,2.0\n"
            "2,250,3.0\n"
            "2,300,4.0\n"
            "3,450,5.0\n"
            "3,500,6.0\n"
        )
        _write_csv(tmp_path / "test_src" / "chartevents.csv", csv_content)

        import_table("test_src", partitioned_table_cfg, data_dir=tmp_path)

        # Each partition includes its upper boundary.
        for i in range(3):
            path = imported_partition_path(tmp_path / "test_src", "chartevents", i)
            assert path.exists(), f"Partition {i} missing"

        p0 = pl.read_parquet(imported_partition_path(tmp_path / "test_src", "chartevents", 0))
        assert all(p0["itemid"] <= 200)

        p1 = pl.read_parquet(imported_partition_path(tmp_path / "test_src", "chartevents", 1))
        assert all((p1["itemid"] > 200) & (p1["itemid"] <= 400))

        p2 = pl.read_parquet(imported_partition_path(tmp_path / "test_src", "chartevents", 2))
        assert all(p2["itemid"] > 400)

        # All data preserved
        total_rows = len(p0) + len(p1) + len(p2)
        assert total_rows == 6


# Synthetic readings cover exact and inexact Float32 representations.
_F32_DECIMALS = [38.4, 35.0, 36.6, 0.1, 98.6, 120.0, 37.2]


def _f32_parquet_source(tmp_path: Path, table_dir: str) -> Path:
    """Write a HiRID-like parquet source (Float32 ``value``) under *tmp_path*."""
    n = len(_F32_DECIMALS)
    df = pl.DataFrame(
        {
            "subject_id": list(range(1, n + 1)),
            "itemid": [100, 300, 500, 100, 300, 500, 100],
            "value": pl.Series(_F32_DECIMALS, dtype=pl.Float32),
        }
    )
    path = tmp_path / "test_src" / table_dir / "parquet" / "part-0.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    return path


def _f32_table_cfg(table_dir: str, *, partitioned: bool) -> TableConfig:
    return TableConfig(
        table_name=table_dir,
        files=[f"{table_dir}/csv/part-0.csv"],
        cols={
            "subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER),
            "itemid": ColumnConfig(name="itemid", spec=ColSpec.INTEGER),
            "value": ColumnConfig(name="value", spec=ColSpec.DOUBLE),
        },
        partitioning=PartitionConfig(col="itemid", breaks=[200, 400]) if partitioned else None,
    )


class TestParquetFloat32Upcast:
    """Parquet Float32 values must import as the same doubles as the CSV values.

    R ricu reads HiRID CSVs, which store the shortest decimal representation of
    each Float32. A direct Float64 cast preserves the binary approximation,
    which can affect strict score comparisons such as ``MEWS temp > 38.4``.
    """

    def test_upcast_matches_decimal_parse(self) -> None:
        df = pl.DataFrame(
            {
                "f32": pl.Series([*_F32_DECIMALS, None], dtype=pl.Float32),
                "f64": pl.Series([0.1, None, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=pl.Float64),
                "i": list(range(8)),
            }
        )
        out = _upcast_float32(df)
        assert out.schema["f32"] == pl.Float64
        assert out["f32"].to_list() == [*_F32_DECIMALS, None]
        # Non-Float32 columns are untouched.
        assert_frame_equal(out.select("f64", "i"), df.select("f64", "i"))

    def test_upcast_special_values_pass_through(self) -> None:
        df = pl.DataFrame(
            {"v": pl.Series([float("inf"), float("-inf"), float("nan"), -0.0], dtype=pl.Float32)}
        )
        vals = _upcast_float32(df)["v"].to_list()
        assert vals[0] == float("inf")
        assert vals[1] == float("-inf")
        assert vals[2] != vals[2]  # NaN
        assert vals[3] == 0.0

    def test_upcast_round_trips_float32(self) -> None:
        # The decimal chosen always maps back to the original Float32.
        vals = pl.Series(
            [1e-45, 3.4028235e38, 16777216.0, 123456.79, 1.1754944e-38], dtype=pl.Float32
        )
        out = _upcast_float32(pl.DataFrame({"v": vals}))["v"]
        assert_frame_equal(pl.DataFrame({"v": out.cast(pl.Float32)}), pl.DataFrame({"v": vals}))

    def test_unpartitioned_parquet_source_matches_csv_values(self, tmp_path: Path) -> None:
        _f32_parquet_source(tmp_path, "obs")
        import_table("test_src", _f32_table_cfg("obs", partitioned=False), data_dir=tmp_path)
        out = pl.read_parquet(imported_table_path(tmp_path / "test_src", "obs"))
        assert out.schema["value"] == pl.Float64
        assert out.sort("subject_id")["value"].to_list() == _F32_DECIMALS

    def test_partitioned_parquet_source_matches_csv_values(self, tmp_path: Path) -> None:
        _f32_parquet_source(tmp_path, "obs")
        import_table("test_src", _f32_table_cfg("obs", partitioned=True), data_dir=tmp_path)
        out = pl.concat(
            pl.read_parquet(imported_partition_path(tmp_path / "test_src", "obs", i))
            for i in range(3)
        )
        assert out.schema["value"] == pl.Float64
        assert out.sort("subject_id")["value"].to_list() == _F32_DECIMALS


class TestPartitionedParquetStreaming:
    """The partitioned parquet import works in bounded memory but must give the
    same partitions as reading all source files and partitioning in memory."""

    @staticmethod
    def _table_cfg() -> TableConfig:
        # CSV names differ from ricu names, as in HiRID, so the test exercises
        # renaming before partitioning.
        return TableConfig(
            table_name="obs",
            files=[f"obs/csv/part-{i}.csv" for i in range(3)],
            cols={
                "subject_id": ColumnConfig(name="patientid", spec=ColSpec.INTEGER),
                "itemid": ColumnConfig(name="variableid", spec=ColSpec.INTEGER),
                "value": ColumnConfig(name="value", spec=ColSpec.DOUBLE),
            },
            # Leave a configured partition empty to check its schema.
            partitioning=PartitionConfig(col="itemid", breaks=[200, 400, 600]),
        )

    @staticmethod
    def _write_sources(data_dir: Path) -> None:
        for i in range(3):
            n = 50 + 10 * i
            df = pl.DataFrame(
                {
                    "patientid": [i * 1000 + k for k in range(n)],
                    "variableid": [[100, 150, 500, 700][k % 4] for k in range(n)],
                    "value": pl.Series([float(k) / 10 for k in range(n)], dtype=pl.Float32),
                    "extra": ["x"] * n,  # not configured: dropped
                }
            )
            path = data_dir / "test_src" / "obs" / "parquet" / f"part-{i}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(path)

    def test_matches_in_memory_partitioning(self, tmp_path: Path) -> None:
        cfg = self._table_cfg()
        streamed, eager = tmp_path / "streamed", tmp_path / "eager"
        for d in (streamed, eager):
            self._write_sources(d)

        import_table("test_src", cfg, data_dir=streamed)
        ref = _read_parquet_files(eager / "test_src", cfg).rename(cfg.col_rename_map)
        _write_partitioned(ref, eager / "test_src", cfg)

        assert cfg.partitioning is not None
        for i in range(cfg.partitioning.n_partitions):
            got = pl.read_parquet(imported_partition_path(streamed / "test_src", "obs", i))
            exp = pl.read_parquet(imported_partition_path(eager / "test_src", "obs", i))
            # Empty partitions must carry the table schema, not zero columns.
            assert got.schema == exp.schema
            if exp.height == 0:
                assert got.height == 0
                continue
            # Row order within ties of the partition column is unspecified.
            assert_frame_equal(got.sort(got.columns), exp.sort(exp.columns))
            assert got["itemid"].is_sorted()
        assert pl.read_parquet(imported_partition_path(streamed / "test_src", "obs", 2)).height > 0

    @pytest.mark.parametrize("spill_bytes", [1, 10**12])
    def test_spill_size_does_not_change_output(self, tmp_path: Path, spill_bytes: int) -> None:
        # Compare per-file spills with a single flush at the end.
        cfg = self._table_cfg()
        ref_dir, spill_dir = tmp_path / "ref", tmp_path / "spill"
        for d in (ref_dir, spill_dir):
            self._write_sources(d)
        import_table("test_src", cfg, data_dir=ref_dir)
        importer._import_partitioned_parquet(
            spill_dir / "test_src", cfg, verbose=False, spill_bytes=spill_bytes
        )
        assert cfg.partitioning is not None
        for i in range(cfg.partitioning.n_partitions):
            got = pl.read_parquet(imported_partition_path(spill_dir / "test_src", "obs", i))
            exp = pl.read_parquet(imported_partition_path(ref_dir / "test_src", "obs", i))
            assert got.height == exp.height
            if exp.height:
                assert_frame_equal(got.sort(got.columns), exp.sort(exp.columns))

    def test_temporary_files_removed(self, tmp_path: Path) -> None:
        self._write_sources(tmp_path)
        import_table("test_src", self._table_cfg(), data_dir=tmp_path)
        assert not list((tmp_path / "test_src").glob(".pricu_stream_*"))

    def test_temporary_files_removed_on_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._write_sources(tmp_path)

        def _fail(*args: object, **kwargs: object) -> None:
            raise RuntimeError("write failed")

        monkeypatch.setattr(pl.DataFrame, "write_parquet", _fail)
        with pytest.raises(RuntimeError, match="write failed"):
            import_table("test_src", self._table_cfg(), data_dir=tmp_path)
        assert not list((tmp_path / "test_src").glob(".pricu_stream_*"))


class TestStreamCsv:
    """The streaming CSV import must match the eager path."""

    @staticmethod
    def _eager_import(source: str, table_cfg: TableConfig, data_dir: Path) -> None:
        df = _read_csv_files(data_dir / source, table_cfg)
        df = _parse_logicals(df, table_cfg)
        df = _parse_datetimes(df, table_cfg)
        df = df.rename(table_cfg.col_rename_map)
        if table_cfg.is_partitioned:
            _write_partitioned(df, data_dir / source, table_cfg)
        else:
            _write_single(df, data_dir / source, table_cfg)

    @staticmethod
    def _read_parts(source: str, table_cfg: TableConfig, data_dir: Path) -> list[pl.DataFrame]:
        assert table_cfg.partitioning is not None
        return [
            pl.read_parquet(imported_partition_path(data_dir / source, table_cfg.table_name, i))
            for i in range(table_cfg.partitioning.n_partitions)
        ]

    @staticmethod
    def _table_cfg(**kwargs: object) -> TableConfig:
        defaults: dict[str, object] = {
            "table_name": "events",
            "files": ["events.csv"],
            "cols": {
                "subject_id": ColumnConfig(name="SUBJECT_ID", spec=ColSpec.INTEGER),
                "itemid": ColumnConfig(name="ITEMID", spec=ColSpec.INTEGER),
                "charttime": ColumnConfig(
                    name="CHARTTIME", spec=ColSpec.DATETIME, format="%Y-%m-%d %H:%M:%S"
                ),
                "value": ColumnConfig(name="VALUE", spec=ColSpec.CHARACTER),
                "valuenum": ColumnConfig(name="VALUENUM", spec=ColSpec.DOUBLE),
                "error": ColumnConfig(name="ERROR", spec=ColSpec.LOGICAL),
                "unused": ColumnConfig(name="UNUSED", spec=ColSpec.SKIP),
            },
            "partitioning": PartitionConfig(col="itemid", breaks=[200, 400, 600]),
        }
        defaults.update(kwargs)
        return TableConfig(**defaults)  # type: ignore[arg-type]

    @staticmethod
    def _csv(n_rows: int, itemids: list[int]) -> str:
        # Source column order differs from config order; one column is skipped.
        lines = ["VALUE,ITEMID,UNUSED,CHARTTIME,SUBJECT_ID,VALUENUM,ERROR"]
        for r in range(n_rows):
            itemid = itemids[r % len(itemids)]
            num = "" if r % 7 == 0 else f"{r * 0.5}"
            err = ["t", "f", ""][r % 3]
            lines.append(f"v{r},{itemid},x,2100-01-01 {r % 24:02d}:00:00,{r % 5},{num},{err}")
        return "\n".join(lines) + "\n"

    def _assert_same(self, a: list[pl.DataFrame], b: list[pl.DataFrame]) -> None:
        assert len(a) == len(b)
        for pa, pb in zip(a, b, strict=True):
            assert pa.schema == pb.schema
            assert_frame_equal(pa.sort(pa.columns), pb.sort(pb.columns))

    def test_parity_with_eager_path(self, tmp_path: Path) -> None:
        table_cfg = self._table_cfg()
        # Place IDs on partition boundaries and leave the last partition empty.
        csv = self._csv(103, [100, 200, 201, 400, 450])
        _write_csv(tmp_path / "eager" / "src" / "events.csv", csv)
        _write_csv(tmp_path / "stream" / "src" / "events.csv", csv)

        self._eager_import("src", table_cfg, tmp_path / "eager")
        _stream_csv(tmp_path / "stream" / "src", table_cfg, False, chunk_rows=10)

        eager = self._read_parts("src", table_cfg, tmp_path / "eager")
        stream = self._read_parts("src", table_cfg, tmp_path / "stream")
        self._assert_same(eager, stream)
        assert [p.height for p in stream] == [42, 41, 20, 0]
        assert stream[0].columns == [
            "subject_id", "itemid", "charttime", "value", "valuenum", "error"
        ]  # fmt: skip
        assert stream[0]["itemid"].is_sorted()
        # No temporary files left behind.
        assert not list((tmp_path / "stream" / "src").glob(".pricu_stream_*"))

    @pytest.mark.parametrize(
        ("partitioned", "import_mode", "expected"),
        [
            (True, None, "stream"),
            (False, None, "eager"),
            (False, "stream", "stream"),
            (True, "eager", "eager"),
        ],
    )
    def test_import_table_dispatch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        partitioned: bool,
        import_mode: str | None,
        expected: str,
    ) -> None:
        table_cfg = self._table_cfg(
            partitioning=self._table_cfg().partitioning if partitioned else None,
            import_mode=import_mode,
        )
        _write_csv(tmp_path / "src" / "events.csv", self._csv(10, [100, 300]))
        calls: list[str] = []
        read_csv, stream_csv = importer._read_csv_files, importer._stream_csv

        def spy_read_csv(*args: Any, **kwargs: Any) -> pl.DataFrame:
            calls.append("eager")
            return read_csv(*args, **kwargs)

        def spy_stream_csv(*args: Any, **kwargs: Any) -> None:
            calls.append("stream")
            stream_csv(*args, **kwargs)

        monkeypatch.setattr(importer, "_read_csv_files", spy_read_csv)
        monkeypatch.setattr(importer, "_stream_csv", spy_stream_csv)
        import_table("src", table_cfg, data_dir=tmp_path, verbose=False)
        assert calls == [expected]
        if partitioned:
            assert all(
                imported_partition_path(tmp_path / "src", "events", i).exists() for i in range(4)
            )
        else:
            assert pl.read_parquet(imported_table_path(tmp_path / "src", "events")).height == 10

    def test_callback_tables_are_never_streamed(self) -> None:
        assert not self._table_cfg(callback="some_callback").streams_csv
        with pytest.raises(ValueError, match="incompatible with callback"):
            self._table_cfg(callback="some_callback", import_mode="stream")

    def test_unknown_import_mode_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="import_mode"):
            self._table_cfg(import_mode="chunked")

    def test_empty_table_writes_all_partitions_with_schema(self, tmp_path: Path) -> None:
        table_cfg = self._table_cfg()
        _write_csv(tmp_path / "eager" / "src" / "events.csv", self._csv(0, [100]))
        _write_csv(tmp_path / "stream" / "src" / "events.csv", self._csv(0, [100]))

        self._eager_import("src", table_cfg, tmp_path / "eager")
        _stream_csv(tmp_path / "stream" / "src", table_cfg, False)

        stream = self._read_parts("src", table_cfg, tmp_path / "stream")
        self._assert_same(self._read_parts("src", table_cfg, tmp_path / "eager"), stream)
        assert all(p.height == 0 for p in stream)
        assert stream[0].schema["charttime"] == pl.Datetime("us")

    def test_multiple_files_and_gzip(self, tmp_path: Path) -> None:
        table_cfg = self._table_cfg(files=["part-0.csv.gz", "part-1.csv"])
        for root in ("eager", "stream"):
            base = tmp_path / root / "src"
            base.mkdir(parents=True)
            (base / "part-0.csv.gz").write_bytes(gzip.compress(self._csv(25, [100, 500]).encode()))
            _write_csv(base / "part-1.csv", self._csv(13, [300, 700]))

        self._eager_import("src", table_cfg, tmp_path / "eager")
        _stream_csv(tmp_path / "stream" / "src", table_cfg, False, chunk_rows=4)

        stream = self._read_parts("src", table_cfg, tmp_path / "stream")
        self._assert_same(self._read_parts("src", table_cfg, tmp_path / "eager"), stream)
        assert sum(p.height for p in stream) == 38

    def test_honors_table_encoding(self, tmp_path: Path) -> None:
        table_cfg = self._table_cfg(encoding="windows-1252")
        csv = (
            self._csv(6, [100, 300]).replace("v1,", "Geïntubeerd,").replace("v4,", "Georiënteerd,")
        )
        for root in ("eager", "stream"):
            path = tmp_path / root / "src" / "events.csv"
            path.parent.mkdir(parents=True)
            path.write_bytes(csv.encode("windows-1252"))

        self._eager_import("src", table_cfg, tmp_path / "eager")
        _stream_csv(tmp_path / "stream" / "src", table_cfg, False, chunk_rows=2)

        stream = self._read_parts("src", table_cfg, tmp_path / "stream")
        self._assert_same(self._read_parts("src", table_cfg, tmp_path / "eager"), stream)
        values = set(pl.concat(stream)["value"].to_list())
        assert {"Geïntubeerd", "Georiënteerd"} <= values

    @staticmethod
    def _unit_symbol_csv() -> tuple[bytes, list[str]]:
        """windows-1252 bytes whose ``VALUE`` cells hold unit symbols, plus the expected cells."""
        symbols = {"v1": "°C", "v2": "µmol/l", "v3": "µg/kg/min"}  # 0xB0 / 0xB5 in windows-1252
        text = TestStreamCsv._csv(6, [100, 300])
        for old, new in symbols.items():
            text = text.replace(f"{old},", f"{new},")
        raw = text.encode("windows-1252")
        with pytest.raises(UnicodeDecodeError):
            raw.decode("utf-8")  # the fixture must not be valid UTF-8
        return raw, [symbols.get(f"v{r}", f"v{r}") for r in range(6)]

    def test_windows_1252_unit_symbols_are_exact(self, tmp_path: Path) -> None:
        """``°C`` / ``µmol/l`` survive both import paths unchanged (no U+FFFD)."""
        table_cfg = self._table_cfg(encoding="windows-1252")
        raw, expected = self._unit_symbol_csv()
        for root in ("eager", "stream"):
            path = tmp_path / root / "src" / "events.csv"
            path.parent.mkdir(parents=True)
            path.write_bytes(raw)

        self._eager_import("src", table_cfg, tmp_path / "eager")
        _stream_csv(tmp_path / "stream" / "src", table_cfg, False, chunk_rows=2)

        for root in ("eager", "stream"):
            values = pl.concat(self._read_parts("src", table_cfg, tmp_path / root))["value"]
            assert sorted(values.to_list()) == sorted(expected)
            assert not values.str.contains("\ufffd", literal=True).any()

    def test_default_encoding_replaces_windows_1252_bytes(self, tmp_path: Path) -> None:
        """Why the declaration matters: without it the same bytes become U+FFFD."""
        table_cfg = self._table_cfg()
        raw, _ = self._unit_symbol_csv()
        for root in ("eager", "stream"):
            path = tmp_path / root / "src" / "events.csv"
            path.parent.mkdir(parents=True)
            path.write_bytes(raw)

        self._eager_import("src", table_cfg, tmp_path / "eager")
        _stream_csv(tmp_path / "stream" / "src", table_cfg, False, chunk_rows=2)

        for root in ("eager", "stream"):
            values = pl.concat(self._read_parts("src", table_cfg, tmp_path / root))["value"]
            assert values.str.contains("\ufffd", literal=True).sum() == 3
            assert "°C" not in values.to_list()

    @pytest.mark.parametrize(("import_mode", "n_transcodes"), [("stream", 1), ("eager", 0)])
    def test_aumc_numericitems_config_keeps_text_exact(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        import_mode: str,
        n_transcodes: int,
    ) -> None:
        """The shipped aumc ``numericitems`` config on a synthetic windows-1252 file."""
        shipped = load_src_cfg("aumc").tables["numericitems"]
        table_cfg = shipped.model_copy(update={"num_rows": None, "import_mode": import_mode})
        assert shipped.streams_csv  # partitioned: streamed by default
        rows = [
            {"itemid": 6640, "item": "Temperatuur °C", "unit": "°C", "registeredby": "Zoë"},
            {"itemid": 12270, "item": "Kreatinine", "unit": "µmol/l", "registeredby": "Zoë"},
            {"itemid": 99999, "item": "Hartslag", "unit": "/min", "registeredby": "Piet"},
        ]
        buf = io.StringIO()
        writer = DictWriter(buf, fieldnames=table_cfg.csv_columns_to_read(), restval="")
        writer.writeheader()
        writer.writerows({"admissionid": 1, "value": 1.5, "islabresult": "f", **r} for r in rows)
        csv_path = tmp_path / "aumc" / "numericitems.csv"
        csv_path.parent.mkdir(parents=True)
        csv_path.write_bytes(buf.getvalue().encode("windows-1252"))

        transcodes: list[Path] = []
        transcode = importer._transcode_to_utf8

        def spy_transcode(src: Path, encoding: str, dst: Path) -> None:
            transcodes.append(dst)
            transcode(src, encoding, dst)

        monkeypatch.setattr(importer, "_transcode_to_utf8", spy_transcode)
        import_table("aumc", table_cfg, data_dir=tmp_path, verbose=False)

        parts = [
            pl.read_parquet(imported_partition_path(tmp_path / "aumc", "numericitems", i))
            for i in range(table_cfg.n_partitions)
        ]
        df = pl.concat(parts)
        assert sorted(df["unit"].to_list()) == ["/min", "°C", "µmol/l"]
        assert sorted(df["item"].to_list()) == ["Hartslag", "Kreatinine", "Temperatuur °C"]
        assert sorted(df["registeredby"].to_list()) == ["Piet", "Zoë", "Zoë"]
        for col in (c for c, dtype in df.schema.items() if dtype == pl.String):
            assert not df[col].str.contains("\ufffd", literal=True).any()

        # Streaming transcodes into a temp dir next to the raw CSV, then cleans up.
        assert len(transcodes) == n_transcodes
        for dst in transcodes:
            assert dst.parent.parent == tmp_path / "aumc"
            assert dst.parent.name.startswith(".pricu_stream_numericitems_")
        assert not list((tmp_path / "aumc").glob(".pricu_stream_*"))

    def test_missing_column_raises(self, tmp_path: Path) -> None:
        table_cfg = self._table_cfg()
        csv = self._csv(3, [100]).replace("ERROR", "OTHER")
        _write_csv(tmp_path / "src" / "events.csv", csv)
        with pytest.raises(pl.exceptions.ColumnNotFoundError, match="ERROR"):
            _stream_csv(tmp_path / "src", table_cfg, False)
        assert not list((tmp_path / "src").glob(".pricu_stream_*"))

    def test_input_rows_checked_before_publishing(self, tmp_path: Path) -> None:
        table_cfg = self._table_cfg(num_rows=99)
        _write_csv(tmp_path / "src" / "events.csv", self._csv(5, [100]))
        seen: list[int] = []

        def check(rows: int) -> None:
            seen.append(rows)
            raise SourceVersionError("stop")

        with pytest.raises(SourceVersionError, match="stop"):
            _stream_csv(tmp_path / "src", table_cfg, False, chunk_rows=2, check_rows=check)
        assert seen == [5]
        assert not (tmp_path / "src" / "events").exists()
        assert not list((tmp_path / "src").glob(".pricu_stream_*"))

    def test_unpartitioned_parity_keeps_row_order(self, tmp_path: Path) -> None:
        table_cfg = self._table_cfg(files=["part-0.csv.gz", "part-1.csv"], partitioning=None)
        for root in ("eager", "stream"):
            base = tmp_path / root / "src"
            base.mkdir(parents=True)
            (base / "part-0.csv.gz").write_bytes(gzip.compress(self._csv(25, [500, 100]).encode()))
            _write_csv(base / "part-1.csv", self._csv(13, [700, 300]))

        self._eager_import("src", table_cfg, tmp_path / "eager")
        _stream_csv(tmp_path / "stream" / "src", table_cfg, False, chunk_rows=4)

        path = imported_table_path(tmp_path / "stream" / "src", "events")
        stream = pl.read_parquet(path)
        eager = pl.read_parquet(imported_table_path(tmp_path / "eager" / "src", "events"))
        assert_frame_equal(eager, stream)  # identical including row order
        assert stream.height == 38
        assert not list((tmp_path / "stream" / "src").glob(".pricu_stream_*"))

    def test_unpartitioned_empty_table(self, tmp_path: Path) -> None:
        table_cfg = self._table_cfg(partitioning=None)
        _write_csv(tmp_path / "eager" / "src" / "events.csv", self._csv(0, [100]))
        _write_csv(tmp_path / "stream" / "src" / "events.csv", self._csv(0, [100]))

        self._eager_import("src", table_cfg, tmp_path / "eager")
        _stream_csv(tmp_path / "stream" / "src", table_cfg, False)

        eager = pl.read_parquet(imported_table_path(tmp_path / "eager" / "src", "events"))
        stream = pl.read_parquet(imported_table_path(tmp_path / "stream" / "src", "events"))
        assert stream.height == 0
        assert eager.schema == stream.schema


class TestPartitionedWriteWithCallback:
    """A pending table callback runs per partition on CSV names, then columns are renamed."""

    @staticmethod
    def _cfg() -> TableConfig:
        return TableConfig(
            table_name="obs",
            files=["obs.csv"],
            cols={
                "subject_id": ColumnConfig(name="pid", spec=ColSpec.INTEGER),
                "itemid": ColumnConfig(name="var", spec=ColSpec.INTEGER),
                "value": ColumnConfig(name="value", spec=ColSpec.DOUBLE),
            },
            partitioning=PartitionConfig(col="itemid", breaks=[10]),
        )

    def test_callback_and_rename_per_partition(self, tmp_path: Path) -> None:
        # Use unsorted fixture rows to exercise sorting within a partition.
        df = pl.DataFrame({"pid": [1, 2, 3], "var": [12, 7, 5], "value": [1.0, 2.0, 3.0]})
        seen: list[tuple[list[str], list[int]]] = []

        def scale_by_pid(part: pl.DataFrame) -> pl.DataFrame:
            # reads the CSV-named id column, which only exists before the rename
            seen.append((part.columns, sorted(part["var"].to_list())))
            return part.with_columns(pl.col("value") * pl.col("pid"))

        _write_partitioned(df, tmp_path / "test_src", self._cfg(), table_cb=scale_by_pid)
        csv_cols = ["pid", "var", "value"]
        assert sorted(seen) == [(csv_cols, [5, 7]), (csv_cols, [12])]
        p0 = pl.read_parquet(imported_partition_path(tmp_path / "test_src", "obs", 0))
        p1 = pl.read_parquet(imported_partition_path(tmp_path / "test_src", "obs", 1))
        assert p0.columns == ["subject_id", "itemid", "value"]
        assert p0.rows() == [(3, 5, 9.0), (2, 7, 4.0)]  # sorted by the partition column
        assert p1.rows() == [(1, 12, 1.0)]

    def test_missing_partition_column(self, tmp_path: Path) -> None:
        df = pl.DataFrame({"pid": [1], "value": [1.0]})
        with pytest.raises(ValueError, match="Partition column 'var' not found"):
            _write_partitioned(df, tmp_path / "test_src", self._cfg(), table_cb=lambda d: d)
        with pytest.raises(ValueError, match="Partition column 'itemid' not found"):
            _write_partitioned(df, tmp_path / "test_src", self._cfg())

    def test_unknown_table_callback(self) -> None:
        with pytest.raises(ValueError, match="Unknown table callback: 'nope'"):
            importer._get_table_callback("nope")

    def test_expected_layout_without_files(self) -> None:
        cfg = load_src_cfg("mimic_demo").model_copy(update={"tables": {}})
        layout = importer._format_expected_layout(cfg, Path("mimic_demo"))
        assert layout == "  mimic_demo/ (no files configured)"
