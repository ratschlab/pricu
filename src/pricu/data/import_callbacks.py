"""Import-time table callbacks for data transformation during CSV → Parquet import.

Table callbacks transform DataFrames after CSV reading but before Parquet writing.
They are declared in source JSON configs via the ``callback`` field on table configs.

Currently supports:
- ``sic_unpack_minutes``: Builds SICdb's per-minute table ``data_float_m`` from the
  values packed in ``data_float_h.rawdata``, as the data provider's unpack script does.

Callbacks in ``ROW_LOCAL_CALLBACKS`` turn each input row into rows of its own and
need no other row, so a table may stream its CSV and apply them chunk by chunk.
"""

from __future__ import annotations

from collections.abc import Callable

import polars as pl

# ---------------------------------------------------------------------------
# SICdb per-minute table (data_float_m)
# ---------------------------------------------------------------------------

# The data provider's unpack script (github.com/nrodemund/sicdb, "Scripts/Unpack
# raw data/unpack.py") defines the format: ``rawdata`` is "0x" followed by the hex
# bytes of little-endian float32 values, one per minute from the row's Offset on.
# A value whose four bytes are all zero is no measurement and is skipped, so a
# measured 0.0 cannot be told apart and is skipped as well. -0.0 has a set sign
# bit and is kept. The script writes CaseID, DataID, Offset and Val per minute.
_SIC_MINUTE_BYTES = 4
_SIC_MINUTE_SECONDS = 60


def sic_unpack_minutes(df: pl.DataFrame) -> pl.DataFrame:
    """One row per minute value packed in SICdb's ``data_float_h.rawdata``.

    Takes rows of ``data_float_h`` (CSV column names) and returns ``CaseID``,
    ``DataID``, ``Offset`` and ``Val`` for every minute with a value: ``Offset`` is
    the hour's ``Offset`` plus 60 s per minute, ``Val`` the minute's value. Rows
    without ``rawdata`` carry no minute values and give no rows. Other columns,
    e.g. the hourly ``Val`` and ``cnt``, are dropped.

    Raises:
        ValueError: If a ``rawdata`` value is not "0x" followed by whole float32 values.
    """
    keys = ["CaseID", "DataID", "Offset"]
    offset_dtype = df.schema["Offset"]
    out_schema: dict[str, pl.DataType] = {k: df.schema[k] for k in keys}
    out_schema["Val"] = pl.Float64()
    raw = df.filter(pl.col("rawdata").is_not_null())
    bad_prefix = raw.filter(~pl.col("rawdata").str.starts_with("0x")).height
    if bad_prefix:
        raise ValueError(f"data_float_h.rawdata: {bad_prefix} value(s) do not start with '0x'")
    raw = raw.select(*keys, pl.col("rawdata").str.slice(2).str.decode("hex").alias("bytes"))
    raw = raw.with_columns(pl.col("bytes").bin.size().alias("n_bytes"))
    uneven = raw.filter(pl.col("n_bytes") % _SIC_MINUTE_BYTES != 0).height
    if uneven:
        raise ValueError(
            f"data_float_h.rawdata: {uneven} value(s) are not a whole number of float32 values"
        )

    parts = [pl.DataFrame(schema=out_schema)]
    # bin.reinterpret needs a fixed width; the rows of one width are decoded together.
    for n_bytes in raw.get_column("n_bytes").unique().sort().to_list():
        n = n_bytes // _SIC_MINUTE_BYTES
        if n == 0:
            continue
        part = raw.filter(pl.col("n_bytes") == n_bytes).select(
            *keys,
            pl.col("bytes")
            .bin.reinterpret(dtype=pl.Array(pl.Float32, n), endianness="little")
            .arr.to_list()
            .alias("Val"),
            pl.col("bytes")
            .bin.reinterpret(dtype=pl.Array(pl.UInt32, n), endianness="little")
            .arr.to_list()
            .alias("bits"),
            pl.int_ranges(0, n, dtype=pl.Int64).alias("minute"),
        )
        part = (
            part.explode("Val", "bits", "minute")
            .filter(pl.col("bits") != 0)
            .select(
                "CaseID",
                "DataID",
                (pl.col("Offset").cast(pl.Int64) + _SIC_MINUTE_SECONDS * pl.col("minute"))
                .cast(offset_dtype)
                .alias("Offset"),
                pl.col("Val").cast(pl.Float64),
            )
        )
        parts.append(part)
    return pl.concat(parts, how="vertical")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


TABLE_CALLBACKS: dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {
    "sic_unpack_minutes": sic_unpack_minutes,
}

# Callbacks a streamed CSV import may apply chunk by chunk (see the module docstring),
# with the input rows per chunk. sic_unpack_minutes makes up to 60 rows of each row.
ROW_LOCAL_CALLBACKS: dict[str, int] = {
    "sic_unpack_minutes": 200_000,
}
