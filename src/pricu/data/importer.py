"""Import raw source files to Parquet.

Reads the raw CSV (or Parquet) files, applies the configured schema (types,
datetime formats, column names) and writes LZ4-compressed Parquet files.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from pricu._log import _output
from pricu.config.loader import load_src_cfg
from pricu.config.models import ColSpec, SourceConfig, TableConfig
from pricu.data.env import invalidate_src
from pricu.data.paths import (
    as_path,
    imported_partition_path,
    imported_table_path,
    is_table_imported,
    raw_csv_path,
    src_data_dir,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _get_table_callback(callback_name: str) -> Callable[[pl.DataFrame], pl.DataFrame]:
    """Look up a table-level import callback by name."""
    from pricu.data.import_callbacks import TABLE_CALLBACKS

    cb = TABLE_CALLBACKS.get(callback_name)
    if cb is None:
        raise ValueError(
            f"Unknown table callback: '{callback_name}'. Available: {list(TABLE_CALLBACKS.keys())}"
        )
    return cb


def _format_expected_layout(src_cfg: SourceConfig) -> str:
    """Build a directory tree string showing expected CSV file locations."""
    files: list[str] = []
    for tbl_cfg in src_cfg.tables.values():
        for f in tbl_cfg.files:
            files.append(f)
    files = sorted(set(files))

    if not files:
        return f"  {src_cfg.name}/ (no files configured)"

    lines = [f"  {src_cfg.name}/"]
    for i, f in enumerate(files):
        connector = "└── " if i == len(files) - 1 else "├── "
        lines.append(f"  {connector}{f}")
    return "\n".join(lines)


def _check_csv_availability(
    source_name: str,
    src_cfg: SourceConfig,
    table_names: list[str],
    data_dir: Path | None,
    verbose: bool,
) -> tuple[list[str], list[str]]:
    """Check CSV file availability and report diagnostics.

    Scans all expected CSV paths for the requested tables and produces
    a diagnostic message if any files are missing.

    Args:
        source_name: Name of the data source.
        src_cfg: Source configuration.
        table_names: List of table names to check.
        data_dir: Override data directory.
        verbose: If True, output diagnostic messages.

    Returns:
        Tuple of (available_tables, missing_tables) where available_tables
        have all their CSV files present.
    """
    available = []
    missing = []
    missing_files: list[str] = []

    for tbl_name in table_names:
        tbl_cfg = src_cfg.tables[tbl_name]
        # Check CSV first, then fall back to parquet sources
        all_csv = all(raw_csv_path(source_name, f, data_dir).exists() for f in tbl_cfg.files)
        if all_csv:
            available.append(tbl_name)
        elif _has_parquet_sources(source_name, tbl_cfg, data_dir):
            available.append(tbl_name)
        else:
            missing.append(tbl_name)
            for filename in tbl_cfg.files:
                if not raw_csv_path(source_name, filename, data_dir).exists():
                    missing_files.append(filename)

    # Report diagnostic if any files are missing
    if missing_files:
        base = src_data_dir(source_name, data_dir)
        lines = [
            f"CSV file check for '{source_name}' in {base}:",
            f"  Found {len(available)}/{len(table_names)} tables with all CSV files present.",
        ]
        if missing_files:
            lines.append("  Missing files:")
            for filename in sorted(set(missing_files)):
                lines.append(f"    - {filename}")
            lines.append(f"\nExpected layout:\n{_format_expected_layout(src_cfg)}")
        _output("\n".join(lines), verbose=verbose)

    return available, missing


def _csv_to_parquet_path(csv_path: str) -> str:
    """Derive a parquet source path from a CSV config path.

    Maps patterns like ``observation_tables/csv/part-0.csv``
    to ``observation_tables/parquet/part-0.parquet``.
    """
    return csv_path.replace("/csv/", "/parquet/").replace(".csv", ".parquet")


def _upcast_float32(df: pl.DataFrame) -> pl.DataFrame:
    """Upcast Float32 columns to the Float64 values the CSV sources hold.

    Parquet sources (e.g. HiRID ``observation_tables/parquet``) store values
    as Float32, while the CSVs that R ricu imports hold the shortest decimal
    that round-trips each Float32 (e.g. ``38.4``). A plain Float32 → Float64
    cast keeps the binary Float32 value (``38.400001525878906``), which is off
    by up to half a Float32 ulp and lands on the wrong side of exact score
    thresholds (MEWS temperature > 38.4, ...). Going through the shortest
    round-trip string reproduces the CSV-parsed double exactly; NaN, ±inf and
    nulls pass through unchanged.
    """
    f32_cols = [c for c in df.columns if df.schema[c] == pl.Float32]
    if not f32_cols:
        return df
    return df.with_columns(pl.col(c).cast(pl.String).cast(pl.Float64) for c in f32_cols)


def _has_parquet_sources(
    source_name: str,
    table_cfg: TableConfig,
    data_dir: Path | None,
) -> bool:
    """Check if parquet source files exist for all configured CSV paths."""
    base = src_data_dir(source_name, data_dir)
    for filename in table_cfg.files:
        pq_path = base / _csv_to_parquet_path(filename)
        if not pq_path.exists():
            return False
    return True


def _read_parquet_files(
    source_name: str,
    table_cfg: TableConfig,
    data_dir_override: Path | None,
) -> pl.DataFrame:
    """Read and concatenate source parquet files for a table.

    Unlike CSV reading, parquet files already have correct types, so no
    schema overrides or datetime parsing is needed.  Column selection and
    renaming (CSV name → ricu name) are applied here.
    """
    base = src_data_dir(source_name, data_dir_override)
    columns_to_read = table_cfg.csv_columns_to_read()
    frames = []

    for filename in table_cfg.files:
        pq_filename = _csv_to_parquet_path(filename)
        path = base / pq_filename

        if not path.exists():
            raise FileNotFoundError(f"Parquet source file not found: {path}. Expected at {base}")

        df = pl.read_parquet(path)

        # Select only configured columns (parquet may have extra columns).
        # Match by CSV name (which may differ from ricu name).
        available = set(df.columns)
        cols_to_select = [c for c in columns_to_read if c in available]
        if cols_to_select:
            df = df.select(cols_to_select)

        df = _upcast_float32(df)

        frames.append(df)

    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames)


def import_src(
    source: str | SourceConfig,
    data_dir: str | os.PathLike[str] | None = None,
    tables: list[str] | None = None,
    force: bool = False,
    verbose: bool = True,
) -> None:
    """Import the raw files of a source in ``<data_dir>/<source>/`` to Parquet.

    The Parquet files are written next to the raw files. Already imported
    tables are skipped. Tables are read as UTF-8 (invalid bytes become
    U+FFFD) unless the source config sets a table's ``encoding``
    (AmsterdamUMCdb: ``windows-1252``). Large tables are imported in chunks;
    the temporary files in ``<data_dir>/<source>/.pricu_stream_<table>_*/``
    take up to the size of the Parquet output, plus a UTF-8 copy of the CSV
    for a table in another encoding.

    Args:
        source: Source name or configuration.
        data_dir: Base data directory (see :func:`~pricu.attach_src`).
        tables: Tables to import. ``None``: all tables whose raw files exist,
            except those imported only on request (SICdb's per-minute
            ``data_float_m``), which must be named here.
        force: Re-import tables that are already imported.
        verbose: Report progress.

    Raises:
        ValueError: If a table is not part of the source.
        FileNotFoundError: If no raw files are found, or some of *tables* are
            missing.
    """
    data_dir = as_path(data_dir)
    if isinstance(source, str):
        src_cfg = load_src_cfg(source)
    else:
        src_cfg = source

    _output(f"Importing source '{src_cfg.name}'", verbose=verbose)

    # Tables imported only on request (``import_on_request``) are left out unless named.
    table_names = tables or [
        name for name, cfg in src_cfg.tables.items() if not cfg.import_on_request
    ]

    # Validate requested table names
    for tbl_name in table_names:
        if tbl_name not in src_cfg.tables:
            raise ValueError(
                f"Table '{tbl_name}' not in source '{src_cfg.name}'. "
                f"Available: {list(src_cfg.tables.keys())}"
            )

    # Tables that are already imported need no raw files (they may have been
    # removed since); check only the others.
    done = (
        []
        if force
        else [
            t for t in table_names if is_table_imported(src_cfg.name, src_cfg.tables[t], data_dir)
        ]
    )
    pending = [t for t in table_names if t not in done]

    # Pre-check CSV availability
    available, missing = _check_csv_availability(src_cfg.name, src_cfg, pending, data_dir, verbose)

    if not available and not done:
        base = src_data_dir(src_cfg.name, data_dir)
        layout = _format_expected_layout(src_cfg)
        raise FileNotFoundError(
            f"No CSV files found for source '{src_cfg.name}' in {base}.\n"
            f"Download the data first (pricu.download_src({src_cfg.name!r})) or check the "
            f"data_dir parameter.\n\n"
            f"Expected layout:\n{layout}"
        )

    if tables is not None and missing:
        # User explicitly requested specific tables that are missing
        layout = _format_expected_layout(src_cfg)
        raise FileNotFoundError(
            f"Missing CSV files for requested tables: {missing}.\n"
            f"Check the data_dir parameter.\n\n"
            f"Expected layout:\n{layout}"
        )

    # If tables=None, import only available tables (skip missing ones like R does)
    import_tables = [t for t in table_names if t in done or t in available]

    for tbl_name in import_tables:
        tbl_cfg = src_cfg.tables[tbl_name]
        import_table(src_cfg.name, tbl_cfg, data_dir=data_dir, force=force, verbose=verbose)

    _output(f"Import complete for source '{src_cfg.name}'", verbose=verbose)


def import_table(
    source_name: str,
    table_cfg: TableConfig,
    data_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
    verbose: bool = True,
) -> None:
    """Import one table of a source to Parquet (see :func:`import_src`).

    Args:
        source_name: Source name.
        table_cfg: The table's configuration.
        data_dir: Base data directory (see :func:`~pricu.attach_src`).
        force: Re-import if already imported.
        verbose: Report progress.
    """
    data_dir = as_path(data_dir)
    if not force and is_table_imported(source_name, table_cfg, data_dir):
        _output(f"  Skipping '{table_cfg.table_name}' (already imported)", verbose=verbose)
        return

    # Tables an attached source has loaded, and results derived from them, are
    # stale, also after a write that stopped half way.
    invalidate_src(source_name, data_dir)
    try:
        _write_imported_table(source_name, table_cfg, data_dir, verbose)
    finally:
        invalidate_src(source_name, data_dir)


def _write_imported_table(
    source_name: str,
    table_cfg: TableConfig,
    data_dir: Path | None,
    verbose: bool,
) -> None:
    """Write one table's Parquet file(s) from its raw files (see :func:`import_table`)."""
    _output(f"  Importing '{table_cfg.table_name}'...", verbose=verbose)

    # Prefer parquet source files when available (faster than CSV).
    # Fall back to CSV when parquet sources don't exist.
    use_parquet = _has_parquet_sources(source_name, table_cfg, data_dir)

    # For large partitioned tables with parquet sources, use streaming
    # import to avoid loading all source files into memory at once.
    if use_parquet and table_cfg.is_partitioned:
        _import_partitioned_parquet(source_name, table_cfg, data_dir, verbose)
        _output(f"  Done '{table_cfg.table_name}'", verbose=verbose)
        return

    # Large CSV tables (partitioned, or opted in via ``import_mode``) are
    # streamed chunk by chunk, so peak memory is bounded by one chunk or one
    # partition instead of the whole table. Smaller tables keep the faster
    # eager path.
    if not use_parquet and table_cfg.streams_csv:
        _stream_csv(source_name, table_cfg, data_dir, verbose)
        _output(f"  Done '{table_cfg.table_name}'", verbose=verbose)
        return

    if use_parquet:
        _output("    Reading from parquet sources", verbose=verbose)
        df = _read_parquet_files(source_name, table_cfg, data_dir)
    else:
        # Read CSV files
        df = _read_csv_files(source_name, table_cfg, data_dir)

        # Parse logical columns (convert "t"/"f" to boolean)
        df = _parse_logicals(df, table_cfg)

        # Parse datetime columns
        df = _parse_datetimes(df, table_cfg)

    # Validate row count (before callback, which may change row count)
    if (
        table_cfg.num_rows is not None
        and table_cfg.callback is None
        and len(df) != table_cfg.num_rows
    ):
        warnings.warn(
            f"Table '{table_cfg.table_name}': expected {table_cfg.num_rows} rows, got {len(df)}",
            UserWarning,
            stacklevel=3,
        )

    # Resolve table callback (if any)
    table_cb = _get_table_callback(table_cfg.callback) if table_cfg.callback else None

    # Apply table-level callback for non-partitioned tables.
    # For partitioned tables, the callback is applied per-partition in
    # _write_partitioned to limit peak memory usage.
    if table_cb is not None and not table_cfg.is_partitioned:
        df = table_cb(df)

    # Rename columns (for partitioned tables with callbacks, rename
    # happens per-partition inside _write_partitioned)
    rename_map = table_cfg.col_rename_map
    if rename_map and not (table_cfg.is_partitioned and table_cb is not None):
        df = df.rename(rename_map)

    # Write Parquet
    if table_cfg.is_partitioned:
        _write_partitioned(df, source_name, table_cfg, data_dir, table_cb=table_cb)
    else:
        _write_single(df, source_name, table_cfg, data_dir)

    _output(f"  Done '{table_cfg.table_name}'", verbose=verbose)


# Pieces buffered in memory before a partitioned parquet import writes them out.
_PARQUET_SPILL_BYTES = 2 * 1024**3


def _import_partitioned_parquet(
    source_name: str,
    table_cfg: TableConfig,
    data_dir_override: Path | None,
    verbose: bool,
    spill_bytes: int = _PARQUET_SPILL_BYTES,
) -> None:
    """Import a partitioned table from parquet sources in bounded memory.

    Like :func:`_stream_csv`: the source files are read one at a time and each
    is split by partition. The pieces are buffered until they reach about
    ``spill_bytes`` and then written as one temporary Parquet file per
    partition; each partition is then read, sorted and written to its final
    location one at a time. Peak memory is about ``spill_bytes`` plus one source
    file (read phase) or one partition (merge phase), not the whole table. This
    matters for tables spread over many large source files (e.g. HiRID
    observations). Buffering keeps the temporary writes few and large, so they
    cost little time.

    When the table has an import callback configured, it is applied
    per-partition (mirroring :func:`_write_partitioned` on the CSV path):
    column renaming is deferred until after the callback runs, so the
    callback sees the original (CSV-name) columns.

    The temporary files go to ``<data_dir>/<source>/.pricu_stream_<table>_*/``
    (same disk as the output, up to the size of the imported table) and are
    removed on exit, as in :func:`_stream_csv`.
    """
    import shutil
    import tempfile

    assert table_cfg.partitioning is not None
    if not table_cfg.files:
        raise ValueError(f"Table '{table_cfg.table_name}' has no source files configured.")
    part_cfg = table_cfg.partitioning
    part_col = part_cfg.col
    rename_map = table_cfg.col_rename_map
    columns_to_read = table_cfg.csv_columns_to_read()

    # Resolve table callback (if any).  When a callback is pending, column
    # renaming is deferred until after the callback (per-partition), so the
    # callback operates on the original CSV column names — exactly as the
    # CSV import path does in _write_partitioned.
    table_cb = _get_table_callback(table_cfg.callback) if table_cfg.callback else None

    # Partition column: while a callback is pending, columns still have CSV
    # names, so partition on the CSV name of the partition column.
    csv_part_col = part_col
    if table_cb is not None:
        col_cfg = table_cfg.cols.get(part_col)
        if col_cfg is not None and col_cfg.name != part_col:
            csv_part_col = col_cfg.name
    active_part_col = csv_part_col if table_cb is not None else part_col

    base = src_data_dir(source_name, data_dir_override)
    partition_dir = base / table_cfg.table_name
    partition_dir.mkdir(parents=True, exist_ok=True)

    # Per-partition chunk files, next to the output (same disk), as in _stream_csv:
    # ``part_<i>/<n>.parquet``, one per flush, numbered in source file order.
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".pricu_stream_{table_cfg.table_name}_", dir=base))
    buffers: dict[int, list[pl.DataFrame]] = {}
    buffered_bytes = 0
    n_flushes = 0
    # Zero-row frame with the columns and dtypes of the first source file after
    # selection and upcasting, i.e. before any callback or deferred rename.
    source_template: pl.DataFrame | None = None

    def _finish_partition(df: pl.DataFrame) -> pl.DataFrame:
        """Apply the table callback and the deferred rename to one partition."""
        if table_cb is not None:
            df = table_cb(df)
            if rename_map:
                # Only rename columns that still exist after the callback
                active_renames = {k: v for k, v in rename_map.items() if k in df.columns}
                if active_renames:
                    df = df.rename(active_renames)
        return df

    def _flush() -> None:
        nonlocal buffered_bytes, n_flushes
        for idx, frames in buffers.items():
            part_tmp = tmp_dir / f"part_{idx}"
            part_tmp.mkdir(exist_ok=True)
            pl.concat(frames, rechunk=False).write_parquet(
                part_tmp / f"{n_flushes:05d}.parquet", compression="lz4"
            )
        buffers.clear()
        buffered_bytes = 0
        n_flushes += 1

    try:
        for file_idx, filename in enumerate(table_cfg.files):
            pq_filename = _csv_to_parquet_path(filename)
            path = base / pq_filename

            df = pl.read_parquet(path)

            # Select configured columns
            available = set(df.columns)
            cols_to_select = [c for c in columns_to_read if c in available]
            if cols_to_select:
                df = df.select(cols_to_select)

            df = _upcast_float32(df)

            # Rename columns.  Deferred to per-partition (after the callback)
            # when a table callback is pending.
            if rename_map and table_cb is None:
                active_renames = {k: v for k, v in rename_map.items() if k in df.columns}
                if active_renames:
                    df = df.rename(active_renames)

            if source_template is None:
                source_template = df.clear()

            # Assign partitions (ricu name normally, CSV name when callback pending)
            if active_part_col not in df.columns:
                raise ValueError(
                    f"Partition column '{active_part_col}' not found in source file "
                    f"'{pq_filename}'. Available: {df.columns}"
                )

            partition_idx = _assign_partition(df[active_part_col], part_cfg.breaks)
            df = df.with_columns(partition_idx.alias("__partition__"))

            # Buffer each non-empty piece for its partition, in source file order.
            for (idx,), part_df in df.partition_by(
                "__partition__", as_dict=True, maintain_order=True
            ).items():
                buffers.setdefault(idx, []).append(part_df.drop("__partition__"))
            buffered_bytes += int(df.estimated_size())
            del df
            if buffered_bytes >= spill_bytes:
                _flush()

            if (file_idx + 1) % 50 == 0:
                _output(
                    f"    Processed {file_idx + 1}/{len(table_cfg.files)} source files",
                    verbose=verbose,
                )

        if buffers:
            _flush()

        # Write each partition (all n_partitions files, including empty ones).
        # Empty partitions are written last, with the schema of the final
        # partitions, so that scanning all partitions together sees one schema.
        final_schema: pl.Schema | None = None
        empty_partitions: list[int] = []
        for i in range(part_cfg.n_partitions):
            chunks = sorted((tmp_dir / f"part_{i}").glob("*.parquet"))
            if not chunks:
                empty_partitions.append(i)
                continue

            # Apply table callback per-partition to limit memory, then rename
            # (mirrors _write_partitioned on the CSV path).
            combined = _finish_partition(pl.read_parquet(chunks))
            final_schema = combined.schema

            # Sort by partition column (ricu name; present after any rename)
            if combined.height > 0:
                combined = combined.sort(part_col)

            path = imported_partition_path(source_name, table_cfg.table_name, i, data_dir_override)
            combined.write_parquet(path, compression="lz4")
            del combined
            # Free the disk as the merge proceeds.
            shutil.rmtree(tmp_dir / f"part_{i}", ignore_errors=True)

        if empty_partitions:
            if final_schema is not None:
                empty = pl.DataFrame(schema=final_schema)
            else:
                # Every partition is empty: derive the schema from the first source
                # file. A callback may produce rows even from empty input, so keep
                # only its schema.
                assert source_template is not None  # set by the first source file
                empty = _finish_partition(source_template).clear()
            for i in empty_partitions:
                path = imported_partition_path(
                    source_name, table_cfg.table_name, i, data_dir_override
                )
                empty.write_parquet(path, compression="lz4")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    _output(
        f"    Wrote {part_cfg.n_partitions} partitions",
        verbose=verbose,
    )


def _read_csv_files(
    source_name: str,
    table_cfg: TableConfig,
    data_dir_override: Path | None,
) -> pl.DataFrame:
    """Read and concatenate CSV files for a table."""
    schema_overrides = table_cfg.polars_schema_overrides()
    columns_to_read = table_cfg.csv_columns_to_read()
    frames = []

    for filename in table_cfg.files:
        path = raw_csv_path(source_name, filename, data_dir_override)

        if not path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {path}. "
                f"Place raw CSV files in {src_data_dir(source_name, data_dir_override)}"
            )

        # Default to ``utf8-lossy`` so reading continues even when invalid
        # UTF-8 bytes appear.  That replaces every such byte with U+FFFD, so
        # tables whose files are not UTF-8 (e.g. AUMC's windows-1252 text and
        # unit symbols such as ``°C``) must declare ``TableConfig.encoding``.
        # Polars then decodes the whole file in memory; large tables are
        # streamed instead (``_stream_csv`` transcodes them in bounded blocks).
        encoding = table_cfg.encoding or "utf8-lossy"
        df = pl.read_csv(
            path,
            schema_overrides=schema_overrides,
            columns=columns_to_read,
            null_values=["", "NA", "NULL"],
            infer_schema_length=0,  # Use our schema, don't infer
            try_parse_dates=False,
            encoding=encoding,
        )
        # Column order of ``columns=`` differs between polars versions (file
        # order in 1.x, list order in 2.x); pin it to config order.
        frames.append(df.select(columns_to_read))

    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames)


def _parse_logicals(df: pl.DataFrame, table_cfg: TableConfig) -> pl.DataFrame:
    """Parse logical columns from various string encodings to boolean.

    Supports common boolean encodings: t/f, true/false, TRUE/FALSE, 1/0, yes/no.
    Warns if unknown encoding formats are encountered.
    Uses CSV column names (pre-rename).
    """
    # Known boolean encodings (lowercase)
    true_values = {"t", "true", "1", "yes"}
    false_values = {"f", "false", "0", "no"}
    known_values = true_values | false_values

    for col_name in table_cfg.logical_cols:
        if col_name not in df.columns:
            continue

        # Check for unknown encoding formats
        unique_vals = (
            df.select(pl.col(col_name))
            .unique()
            .drop_nulls()
            .to_series()
            .str.to_lowercase()
            .to_list()
        )
        unknown = set(unique_vals) - known_values
        if unknown:
            warnings.warn(
                f"Unknown boolean encoding in column '{col_name}': {sorted(unknown)}. "
                f"Expected one of: {sorted(known_values)}. "
                f"Unknown values will be converted to null.",
                UserWarning,
                stacklevel=3,
            )

        # Convert to boolean (case-insensitive)
        df = df.with_columns(
            pl.when(pl.col(col_name).str.to_lowercase().is_in(true_values))
            .then(True)
            .when(pl.col(col_name).str.to_lowercase().is_in(false_values))
            .then(False)
            .otherwise(None)
            .alias(col_name)
        )

    return df


def _parse_datetimes(df: pl.DataFrame, table_cfg: TableConfig) -> pl.DataFrame:
    """Parse datetime columns from Utf8 strings using configured formats.

    Datetime columns are read as Utf8 for robustness, then parsed here.
    Uses CSV column names (pre-rename).
    """
    for _ricu_name, col_cfg in table_cfg.cols.items():
        if col_cfg.spec != ColSpec.DATETIME:
            continue

        # Column might still have its CSV name at this point
        col_name = col_cfg.name
        if col_name not in df.columns:
            continue

        fmt = col_cfg.format or "%Y-%m-%d %H:%M:%S"
        parsed = pl.col(col_name).str.strptime(pl.Datetime, fmt, strict=False)
        # Some sources (e.g. HiRID) have trailing fractional seconds
        # ("2100-01-01 12:00:00.000"). A plain "%H:%M:%S" format rejects these,
        # and strict=False turns them into silent nulls, while R's readr
        # accepts them. Retry such rows with chrono's optional fractional-second
        # token; values that already parsed are left alone.
        parsed_frac = pl.col(col_name).str.strptime(pl.Datetime, fmt + "%.f", strict=False)
        df = df.with_columns(
            pl.when(parsed.is_null() & pl.col(col_name).is_not_null())
            .then(parsed_frac)
            .otherwise(parsed)
            .alias(col_name)
        )

    return df


def _write_single(
    df: pl.DataFrame,
    source_name: str,
    table_cfg: TableConfig,
    data_dir_override: Path | None,
) -> None:
    """Write a non-partitioned table as a single Parquet file."""
    path = imported_table_path(source_name, table_cfg.table_name, data_dir_override)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="lz4")


def _assign_partition(
    values: pl.Series,
    breaks: list[int],
) -> pl.Series:
    """Assign partition indices based on breaks (equivalent to R's findInterval).

    Values <= breaks[0] go to partition 0, values <= breaks[1] go to partition 1, etc.
    Values > breaks[-1] go to partition len(breaks).
    """
    # Build partition assignments: count how many breaks each value exceeds
    partition = pl.Series("__partition__", [0] * len(values), dtype=pl.UInt32)
    for brk in breaks:
        partition = partition + (values > brk).cast(pl.UInt32)
    return partition


def _write_partitioned(
    df: pl.DataFrame,
    source_name: str,
    table_cfg: TableConfig,
    data_dir_override: Path | None,
    table_cb: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> None:
    """Write a partitioned table as multiple Parquet files.

    When ``table_cb`` is provided, the callback is applied per-partition
    to limit peak memory (e.g. callbacks that expand rows).  Column
    renaming is also deferred to per-partition in that case.
    """
    assert table_cfg.partitioning is not None
    part_cfg = table_cfg.partitioning

    # When a table callback is pending, columns still have CSV names.
    # Look up the CSV name for the partition column.
    part_col = part_cfg.col
    csv_part_col = part_col
    if table_cb is not None:
        # part_col is the ricu name; find the CSV name
        col_cfg = table_cfg.cols.get(part_col)
        if col_cfg is not None and col_cfg.name != part_col:
            csv_part_col = col_cfg.name

    active_part_col = csv_part_col if table_cb is not None else part_col
    if active_part_col not in df.columns:
        raise ValueError(
            f"Partition column '{active_part_col}' not found in table '{table_cfg.table_name}'. "
            f"Available columns: {df.columns}"
        )

    # Assign partitions
    partition_idx = _assign_partition(df[active_part_col], part_cfg.breaks)
    df = df.with_columns(partition_idx.alias("__partition__"))

    rename_map = table_cfg.col_rename_map if table_cb is not None else {}

    # Write each partition
    partition_dir = src_data_dir(source_name, data_dir_override) / table_cfg.table_name
    partition_dir.mkdir(parents=True, exist_ok=True)

    for i in range(part_cfg.n_partitions):
        part_df = df.filter(pl.col("__partition__") == i).drop("__partition__")

        # Apply table callback per-partition to limit memory
        if table_cb is not None:
            part_df = table_cb(part_df)
            if rename_map:
                # Only rename columns that still exist after callback
                active_renames = {k: v for k, v in rename_map.items() if k in part_df.columns}
                if active_renames:
                    part_df = part_df.rename(active_renames)

        # Sort by partition column within partition
        part_df = part_df.sort(part_col)

        path = imported_partition_path(source_name, table_cfg.table_name, i, data_dir_override)
        part_df.write_parquet(path, compression="lz4")


_STREAM_CHUNK_ROWS = 5_000_000
_NATIVE_CSV_ENCODINGS = ("utf8", "utf8-lossy")
_TRANSCODE_BLOCK_CHARS = 16 * 1024 * 1024


def _transcode_to_utf8(src: Path, encoding: str, dst: Path) -> None:
    """Re-encode a (possibly gzipped) CSV file to UTF-8 in bounded memory.

    Polars' lazy CSV reader only understands UTF-8, so tables with a per-table
    ``encoding`` override (e.g. AUMC's ``windows-1252``) are transcoded to a
    temporary UTF-8 file before streaming.  The copy is about as large as the
    source CSV (its decompressed size for ``.gz``); decoding is strict, so bytes
    that are invalid in ``encoding`` raise instead of becoming U+FFFD.
    """
    import gzip

    opener = gzip.open if src.suffix == ".gz" else open
    with (
        opener(src, "rt", encoding=encoding, newline="") as fin,
        open(dst, "w", encoding="utf-8", newline="") as fout,
    ):
        while block := fin.read(_TRANSCODE_BLOCK_CHARS):
            fout.write(block)


def _stream_csv(
    source_name: str,
    table_cfg: TableConfig,
    data_dir_override: Path | None,
    verbose: bool,
    chunk_rows: int = _STREAM_CHUNK_ROWS,
) -> None:
    """Import a CSV table in bounded memory.

    The CSV is read in chunks of ``chunk_rows`` rows.  Unpartitioned tables are
    appended chunk by chunk to a single Parquet file, keeping source row order.
    Partitioned tables mirror R ricu's ``partition_table`` / ``merge_fst_chunks``
    scheme: each chunk is split by partition and appended to a temporary
    per-partition Parquet file, and each partition is then sorted and written to
    its final location one at a time, by a streaming sort.  Peak memory is about
    one chunk (read phase) or a part of one partition (merge phase).

    The output matches the eager ``_read_csv_files`` + ``_write_single`` /
    ``_write_partitioned`` path: same columns, column order, dtypes and rows
    (row order within ties of the partition column: source order here,
    unspecified in the eager path), and
    for partitioned tables all ``n_partitions`` files are written, including
    empty ones.

    Temporary files go to ``<data_dir>/<source>/.pricu_stream_<table>_*/`` (next
    to the raw CSVs and the output, not the system temp dir) and are removed on
    exit.  They hold the per-partition chunk files (up to the size of the
    imported table) and, for a table with a non-UTF-8 ``encoding``, a transcoded
    UTF-8 copy of the source file (about the size of the CSV, deleted as soon
    as that file has been scanned).  Exceptions, including ``KeyboardInterrupt``,
    still clean up; a process killed outright (e.g. ``SIGKILL``) leaves the
    directory behind, to be deleted by hand.
    """
    import shutil
    import tempfile

    import pyarrow.parquet as pq

    part_cfg = table_cfg.partitioning
    rename_map = table_cfg.col_rename_map
    schema_overrides = table_cfg.polars_schema_overrides()
    columns_to_read = table_cfg.csv_columns_to_read()
    encoding = table_cfg.encoding or "utf8-lossy"

    # A row-local table callback (``ROW_LOCAL_CALLBACKS``) is applied to each chunk,
    # with the chunk size it declares, before the columns get their ricu names.
    table_cb = _get_table_callback(table_cfg.callback) if table_cfg.callback else None
    if table_cb is not None:
        from pricu.data.import_callbacks import ROW_LOCAL_CALLBACKS

        chunk_rows = min(chunk_rows, ROW_LOCAL_CALLBACKS[table_cfg.callback])  # type: ignore[index]

    def _prepare_chunk(df: pl.DataFrame) -> pl.DataFrame:
        df = _parse_logicals(df, table_cfg)
        df = _parse_datetimes(df, table_cfg)
        if table_cb is not None:
            df = table_cb(df)
            renames = {k: v for k, v in rename_map.items() if k in df.columns}
            return df.rename(renames) if renames else df
        return df.rename(rename_map) if rename_map else df

    # Temporary chunk files can reach the size of the imported table, so keep
    # them next to the output (same disk) rather than in the system temp dir.
    out_base = src_data_dir(source_name, data_dir_override)
    out_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".pricu_stream_{table_cfg.table_name}_", dir=out_base))
    writers: dict[int, pq.ParquetWriter] = {}
    empty_template: pl.DataFrame | None = None
    total_rows = 0

    try:
        for file_idx, filename in enumerate(table_cfg.files):
            path = raw_csv_path(source_name, filename, data_dir_override)
            if not path.exists():
                raise FileNotFoundError(
                    f"CSV file not found: {path}. "
                    f"Place raw CSV files in {src_data_dir(source_name, data_dir_override)}"
                )

            transcoded = encoding not in _NATIVE_CSV_ENCODINGS
            if transcoded:
                utf8_path = tmp_dir / f"src_{file_idx}.csv"
                _transcode_to_utf8(path, encoding, utf8_path)
                path = utf8_path

            lf = pl.scan_csv(
                path,
                schema_overrides=schema_overrides,
                null_values=["", "NA", "NULL"],
                infer_schema_length=0,  # Use our schema, don't infer
                try_parse_dates=False,
                encoding="utf8-lossy" if encoding == "utf8-lossy" else "utf8",
            )
            missing = set(columns_to_read) - set(lf.collect_schema().names())
            if missing:
                raise pl.exceptions.ColumnNotFoundError(
                    f"Columns {sorted(missing)} not found in {path}"
                )
            # Config column order, as in ``_read_csv_files``.
            lf = lf.select(columns_to_read)

            if empty_template is None:
                # Schema for empty partitions, also correct for a 0-row table.
                empty_template = _prepare_chunk(lf.clear().collect())

            for df in lf.collect_batches(chunk_size=chunk_rows):
                df = _prepare_chunk(df)
                total_rows += df.height

                if part_cfg is None:
                    parts = {0: df}
                else:
                    partition_idx = _assign_partition(df[part_cfg.col], part_cfg.breaks)
                    df = df.with_columns(partition_idx.alias("__partition__"))
                    parts = {
                        idx: part_df.drop("__partition__")
                        for (idx,), part_df in df.partition_by(
                            "__partition__", as_dict=True
                        ).items()
                    }
                for idx, part_df in parts.items():
                    tbl = part_df.to_arrow()
                    writer = writers.get(idx)
                    if writer is None:
                        writer = pq.ParquetWriter(
                            tmp_dir / f"part_{idx}.parquet", tbl.schema, compression="lz4"
                        )
                        writers[idx] = writer
                    writer.write_table(tbl)

            if transcoded:
                path.unlink()  # transcoded copy no longer needed

            _output(
                f"    Streamed {filename} ({total_rows:,} rows so far)",
                verbose=verbose,
            )

        for writer in writers.values():
            writer.close()

        if table_cfg.num_rows is not None and total_rows != table_cfg.num_rows:
            warnings.warn(
                f"Table '{table_cfg.table_name}': expected {table_cfg.num_rows} rows, "
                f"got {total_rows}",
                UserWarning,
                stacklevel=3,
            )

        assert empty_template is not None
        if part_cfg is None:
            dst = imported_table_path(source_name, table_cfg.table_name, data_dir_override)
            dst.parent.mkdir(parents=True, exist_ok=True)
            chunk_file = tmp_dir / "part_0.parquet"
            if chunk_file.exists():
                chunk_file.replace(dst)  # same filesystem: tmp_dir is under the output dir
            else:
                empty_template.write_parquet(dst, compression="lz4")
            return

        # Write all n_partitions files, including empty ones, so that
        # is_table_imported() sees the complete set.
        for i in range(part_cfg.n_partitions):
            dst = imported_partition_path(source_name, table_cfg.table_name, i, data_dir_override)
            dst.parent.mkdir(parents=True, exist_ok=True)
            chunk_file = tmp_dir / f"part_{i}.parquet"
            if chunk_file.exists():
                # Streaming sort: memory well below the partition's in-memory size.
                # Stable, so rows with the same key keep their order in the source.
                pl.scan_parquet(chunk_file).sort(part_cfg.col, maintain_order=True).sink_parquet(
                    dst, compression="lz4"
                )
            else:
                empty_template.write_parquet(dst, compression="lz4")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
