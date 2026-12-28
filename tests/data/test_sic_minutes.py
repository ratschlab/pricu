"""Test ``sic_unpack_minutes`` for ``data_float_m`` on synthetic rows.

``_provider_unpack`` follows the provider's unpack script at
github.com/nrodemund/sicdb, ``Scripts/Unpack raw data/unpack.py``.
"""

from __future__ import annotations

import gzip
import random
import re
import struct
from pathlib import Path
from typing import IO, Any, cast

import polars as pl
import pytest

from pricu import attach_src, import_src
from pricu.config.loader import SourceVersionError, SourceVersionWarning, load_src_cfg
from pricu.data import importer
from pricu.data.import_callbacks import ROW_LOCAL_CALLBACKS, sic_unpack_minutes
from pricu.data.marker import new_marker, write_marker
from pricu.data.paths import imported_partition_path, is_table_imported, src_cfg_dir

SCHEMA = {
    "CaseID": pl.Int32,
    "DataID": pl.Int32,
    "Offset": pl.Int32,
    "Val": pl.Float64,
    "cnt": pl.Int32,
    "rawdata": pl.String,
}


def _hex(values: list[float]) -> str:
    return "0x" + struct.pack(f"<{len(values)}f", *values).hex()


def _provider_unpack(rows: list[dict]) -> list[tuple[int, int, int, float]]:
    """The provider's unpack loop: (CaseID, DataID, Offset, Val) per minute value."""
    out = []
    for row in rows:
        if row["rawdata"] is None:
            continue
        data = bytes.fromhex(row["rawdata"][2:])
        for i in range(len(data) // 4):
            if data[i * 4 : i * 4 + 4] == b"\x00\x00\x00\x00":
                continue
            val = struct.unpack("<f", data[i * 4 : i * 4 + 4])[0]
            out.append((row["CaseID"], row["DataID"], row["Offset"] + i * 60, val))
    return out


def _rows(n: int, seed: int = 0) -> list[dict]:
    """Random hourly rows: full hours, gaps, an empty hour, rows without rawdata."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        kind = rng.random()
        if kind < 0.15:
            raw = None
        elif kind < 0.2:
            raw = _hex([0.0] * 60)
        else:
            vals = [
                0.0 if rng.random() < 0.3 else round(rng.uniform(-50, 200), 3) for _ in range(60)
            ]
            raw = _hex(vals)
        rows.append(
            {
                "CaseID": rng.randint(1, 40),
                "DataID": rng.choice([701, 703, 708, 2018, 2275, 3035]),
                "Offset": rng.randint(0, 2_000_000) // 60 * 60,
                "Val": round(rng.uniform(0, 100), 2),
                "cnt": rng.randint(0, 60),
                "rawdata": raw,
            }
        )
    return rows


def _as_tuples(df: pl.DataFrame) -> list[tuple[int, int, int, float]]:
    return sorted(df.select("CaseID", "DataID", "Offset", "Val").iter_rows())


class TestUnpack:
    def test_matches_provider_script(self) -> None:
        rows = _rows(300)
        got = sic_unpack_minutes(pl.DataFrame(rows, schema=SCHEMA))
        assert _as_tuples(got) == sorted(_provider_unpack(rows))

    def test_output_columns_and_types(self) -> None:
        got = sic_unpack_minutes(pl.DataFrame(_rows(20), schema=SCHEMA))
        assert got.schema == pl.Schema(
            {"CaseID": pl.Int32, "DataID": pl.Int32, "Offset": pl.Int32, "Val": pl.Float64}
        )

    def test_minute_offsets_and_zero_minutes(self) -> None:
        row: dict[str, Any] = {"CaseID": 1, "DataID": 708, "Offset": 3600, "Val": 9.0, "cnt": 2}
        row["rawdata"] = _hex([0.0, 61.5, 0.0, -0.0, 62.25])
        got = sic_unpack_minutes(pl.DataFrame([row], schema=SCHEMA))
        # 0.0 (all bytes zero) is no value; -0.0 has its sign bit set and is kept.
        assert got.get_column("Offset").to_list() == [3660, 3780, 3840]
        vals = got.get_column("Val").to_list()
        assert vals[0] == 61.5 and vals[2] == 62.25
        assert vals[1] == 0.0 and str(vals[1]) == "-0.0"

    def test_rows_without_minutes_give_no_rows(self) -> None:
        rows = [
            {"CaseID": 1, "DataID": 708, "Offset": 0, "Val": 80.0, "cnt": 1, "rawdata": None},
            {"CaseID": 1, "DataID": 708, "Offset": 60, "Val": 0.0, "cnt": 0, "rawdata": "0x"},
            {
                "CaseID": 1,
                "DataID": 708,
                "Offset": 120,
                "Val": 0.0,
                "cnt": 0,
                "rawdata": _hex([0.0] * 60),
            },
        ]
        got = sic_unpack_minutes(pl.DataFrame(rows, schema=SCHEMA))
        assert got.height == 0
        assert got.columns == ["CaseID", "DataID", "Offset", "Val"]

    def test_mixed_widths(self) -> None:
        rows = _rows(10)
        rows[3]["rawdata"] = _hex([1.0, 2.0])
        rows[7]["rawdata"] = _hex([3.0] * 7)
        got = sic_unpack_minutes(pl.DataFrame(rows, schema=SCHEMA))
        assert _as_tuples(got) == sorted(_provider_unpack(rows))

    def test_empty_input(self) -> None:
        got = sic_unpack_minutes(pl.DataFrame(schema=SCHEMA))
        assert got.height == 0
        assert got.columns == ["CaseID", "DataID", "Offset", "Val"]

    @pytest.mark.parametrize(
        ("raw", "match"),
        [("00000000", "start with '0x'"), ("0x0000c03f00", "whole number of float32")],
    )
    def test_malformed_rawdata_raises(self, raw: str, match: str) -> None:
        row = {"CaseID": 1, "DataID": 708, "Offset": 0, "Val": 1.0, "cnt": 1, "rawdata": raw}
        with pytest.raises(ValueError, match=match):
            sic_unpack_minutes(pl.DataFrame([row], schema=SCHEMA))


def _write_float_h(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows, schema=SCHEMA).with_row_index("id", offset=1)
    with gzip.open(path, "wb") as fh:
        df.write_csv(cast(IO[bytes], fh))


class TestImport:
    @pytest.fixture(params=["sic@1.0.6", "sic@1.0.8"])
    def key(self, request: pytest.FixtureRequest) -> str:
        return str(request.param)

    @pytest.fixture()
    def folder(self, key: str, tmp_path: Path) -> Path:
        """Provide a synthetic ``data_float_h`` in SICdb's raw download format."""
        folder = src_cfg_dir(load_src_cfg(key), tmp_path)
        _write_float_h(folder / "data_float_h.csv.gz", _rows(500, seed=1))
        write_marker(folder, new_marker(load_src_cfg(key), "raw"))
        return folder

    def test_config(self, key: str) -> None:
        cfg = load_src_cfg(key).tables["data_float_m"]
        assert cfg.import_on_request
        assert cfg.streams_csv
        assert cfg.callback in ROW_LOCAL_CALLBACKS
        assert cfg.files == ["data_float_h.csv.gz"]

    def test_imported_only_on_request(self, key: str, folder: Path, tmp_path: Path) -> None:
        full = load_src_cfg(key)
        with pytest.raises(SourceVersionError, match="lacks the raw files"):
            import_src("sic", data_dir=tmp_path, verbose=False)
        # Restrict the config to the two tables in the folder. A version is complete
        # once every table that is not imported on request is imported.
        names = ("data_float_h", "data_float_m")
        cfg = full.model_copy(update={"tables": {n: full.tables[n] for n in names}})
        with pytest.warns(SourceVersionWarning, match="data_float_h"):  # a sample, not the table
            import_src(
                cfg,
                data_dir=tmp_path,
                tables=["data_float_h"],
                verbose=False,
                allow_row_count_mismatch=True,
            )
        assert is_table_imported(folder, cfg.tables["data_float_h"])
        assert not is_table_imported(folder, cfg.tables["data_float_m"])

        env = attach_src(cfg, data_dir=tmp_path)
        with pytest.raises(
            FileNotFoundError,
            match=re.escape(f"import_src('{key}', tables=['data_float_m'])"),
        ):
            env["data_float_m"].lazy()

        with pytest.warns(SourceVersionWarning, match="data_float_m"):
            import_src(
                cfg,
                data_dir=tmp_path,
                tables=["data_float_m"],
                verbose=False,
                allow_row_count_mismatch=True,
            )
        assert is_table_imported(folder, cfg.tables["data_float_m"])

    def test_streamed_in_chunks_matches_provider(
        self, key: str, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Use small chunks to exercise multiple chunk writes.
        monkeypatch.setitem(ROW_LOCAL_CALLBACKS, "sic_unpack_minutes", 64)
        calls: list[int] = []
        stream_csv = importer._stream_csv

        def spy(*args: object, **kwargs: object) -> int:
            calls.append(1)
            return stream_csv(*args, **kwargs)  # type: ignore[arg-type, unused-ignore]

        monkeypatch.setattr(importer, "_stream_csv", spy)
        with pytest.warns(SourceVersionWarning, match="data_float_m"):
            import_src(
                "sic",
                data_dir=tmp_path,
                tables=["data_float_m"],
                verbose=False,
                allow_row_count_mismatch=True,
            )
        assert calls == [1]

        cfg = load_src_cfg(key).tables["data_float_m"]
        parts = [
            pl.read_parquet(imported_partition_path(folder, "data_float_m", i))
            for i in range(cfg.n_partitions)
        ]
        got = pl.concat(parts)
        assert got.columns == ["caseid", "dataid", "offset", "val"]
        want = _provider_unpack(_rows(500, seed=1))
        assert sorted(got.iter_rows()) == sorted(want)
        # Each partition holds the DataIDs of its range only: (breaks[i-1], breaks[i]].
        assert cfg.partitioning is not None
        breaks = cfg.partitioning.breaks
        for i, part in enumerate(parts):
            ids = part.get_column("dataid")
            if part.height:
                lowest = cast(int, ids.min())
                highest = cast(int, ids.max())
                assert (i == 0 or lowest > breaks[i - 1]) and (
                    i == len(breaks) or highest <= breaks[i]
                )
