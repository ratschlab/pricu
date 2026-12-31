"""Import raw source files to Parquet.

Reads raw CSV or Parquet files, applies the configured types, datetime formats
and column names, and writes LZ4-compressed Parquet files.

:func:`import_src` imports the smallest configured table first. It checks each
table's raw headers and input row count before writing its Parquet files, and
records the import in the folder's marker (see :mod:`pricu.data.marker`).
"""

from __future__ import annotations

import copy
import csv
import gzip
import os
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow.parquet as pq

from pricu._log import _output
from pricu.config.loader import SourceVersionError, SourceVersionWarning
from pricu.config.models import ColSpec, SourceConfig, TableConfig
from pricu.data.env import invalidate_src
from pricu.data.fingerprint import (
    acceptance_holds,
    imported_files,
    imported_structure_errors,
    parquet_rows,
)
from pricu.data.marker import (
    ABSENT,
    config_digest,
    file_inputs,
    import_lock,
    new_marker,
    read_marker,
    table_digest,
    write_marker,
)
from pricu.data.paths import (
    as_path,
    imported_partition_path,
    imported_table_path,
    is_table_imported,
    next_step,
    raw_csv_path,
    resolve_src_dir,
    src_data_dir,
    table_parquet_paths,
)


def _get_table_callback(callback_name: str) -> Callable[[pl.DataFrame], pl.DataFrame]:
    """Look up a table-level import callback by name."""
    from pricu.data.import_callbacks import TABLE_CALLBACKS

    cb = TABLE_CALLBACKS.get(callback_name)
    if cb is None:
        raise ValueError(
            f"Unknown table callback: '{callback_name}'. Available: {list(TABLE_CALLBACKS.keys())}"
        )
    return cb


def _format_expected_layout(src_cfg: SourceConfig, src_dir: Path) -> str:
    """Build a directory tree string showing expected CSV file locations."""
    files: list[str] = []
    for tbl_cfg in src_cfg.tables.values():
        for f in tbl_cfg.files:
            files.append(f)
    files = sorted(set(files))

    if not files:
        return f"  {src_dir}/ (no files configured)"

    lines = [f"  {src_dir}/"]
    for i, f in enumerate(files):
        connector = "└── " if i == len(files) - 1 else "├── "
        lines.append(f"  {connector}{f}")
    return "\n".join(lines)


def _check_csv_availability(
    src_dir: Path,
    src_cfg: SourceConfig,
    table_names: list[str],
    verbose: bool,
) -> tuple[list[str], list[str]]:
    """Check raw file availability and report diagnostics.

    Args:
        src_dir: The source folder.
        src_cfg: Source configuration.
        table_names: List of table names to check.
        verbose: If True, output diagnostic messages.

    Returns:
        Tuple of (available_tables, missing_tables) where available_tables
        have all their raw files present (see :func:`raw_inputs`).
    """
    available = []
    missing = []
    missing_files: list[str] = []

    for tbl_name in table_names:
        tbl_cfg = src_cfg.tables[tbl_name]
        if raw_inputs(src_dir, tbl_cfg, src_cfg) is not None:
            available.append(tbl_name)
        else:
            missing.append(tbl_name)
            for filename in tbl_cfg.files:
                if not raw_csv_path(src_dir, filename).exists():
                    missing_files.append(filename)

    if missing_files:
        lines = [
            f"CSV file check for '{src_cfg.key}' in {src_dir}:",
            f"  Found {len(available)}/{len(table_names)} tables with all CSV files present.",
            "  Missing files:",
        ]
        for filename in sorted(set(missing_files)):
            lines.append(f"    - {filename}")
        lines.append(f"\nExpected layout:\n{_format_expected_layout(src_cfg, src_dir)}")
        _output("\n".join(lines), verbose=verbose)

    return available, missing


def _csv_to_parquet_path(csv_path: str) -> str:
    """Derive a parquet source path from a CSV config path.

    Maps patterns like ``observation_tables/csv/part-0.csv``
    to ``observation_tables/parquet/part-0.parquet``.
    """
    return csv_path.replace("/csv/", "/parquet/").replace(".csv", ".parquet")


def _upcast_float32(df: pl.DataFrame) -> pl.DataFrame:
    """Convert Float32 columns to Float64 as R ricu reads them from CSV.

    Some Parquet sources store Float32 values whose CSV equivalents use the
    shortest round-trip decimal. Direct widening preserves the binary Float32
    approximation, which can shift comparisons at exact score thresholds.
    Parsing the round-trip decimal reproduces the CSV value. NaN, ±inf and
    nulls pass through unchanged.
    """
    f32_cols = [c for c in df.columns if df.schema[c] == pl.Float32]
    if not f32_cols:
        return df
    return df.with_columns(pl.col(c).cast(pl.String).cast(pl.Float64) for c in f32_cols)


def _file_id(path: Path) -> tuple[int, int] | None:
    """Return the file's device and inode, or ``None`` if it is missing.

    Matching identities identify the same file through links and on either
    case-sensitive or case-insensitive file systems.
    """
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_dev, st.st_ino


def _output_paths(
    src_dir: Path, table_cfg: TableConfig, src_cfg: SourceConfig | None
) -> list[Path]:
    """The Parquet files the import writes: those of *table_cfg* and of every table of *src_cfg*."""
    tables = [table_cfg] if src_cfg is None else [table_cfg, *src_cfg.tables.values()]
    return [p for tbl in tables for p in table_parquet_paths(src_dir, tbl)]


def _has_parquet_sources(
    src_dir: Path, table_cfg: TableConfig, src_cfg: SourceConfig | None
) -> bool:
    """Check for a raw Parquet counterpart to every configured CSV path.

    Compare file identities to exclude outputs of this table and other tables
    in *src_cfg*, including names that resolve to the same file on a
    case-insensitive file system. Distinct files whose names differ only in
    case can qualify as raw inputs on a case-sensitive file system.
    """
    outputs = {i for i in map(_file_id, _output_paths(src_dir, table_cfg, src_cfg)) if i}
    for filename in table_cfg.files:
        identity = _file_id(src_dir / _csv_to_parquet_path(filename))
        if identity is None or identity in outputs:
            return False
    return True


# ---------------------------------------------------------------------------
# Raw inputs: which files a table reads, their headers and row counts
# ---------------------------------------------------------------------------


def raw_inputs(
    src_dir: Path, table_cfg: TableConfig, src_cfg: SourceConfig | None = None
) -> tuple[str, list[str]] | None:
    """The raw files the importer reads for a table: ``("parquet" | "csv", relative paths)``.

    Parquet counterparts of the configured CSV files are preferred, as in the
    import itself, unless they are an import output (of the table or, with
    *src_cfg*, of any table of the source). ``None`` if neither set is complete.
    """
    if table_cfg.files and _has_parquet_sources(src_dir, table_cfg, src_cfg):
        return "parquet", [_csv_to_parquet_path(f) for f in table_cfg.files]
    if all(raw_csv_path(src_dir, f).exists() for f in table_cfg.files):
        return "csv", list(table_cfg.files)
    return None


def _csv_header(path: Path, encoding: str | None) -> list[str]:
    """Return the column names of a CSV file's header, read as the importer reads it.

    Use the importer's compression, encoding (default ``utf8-lossy``) and CSV
    dialect (comma separator and double quotes). The header is the first CSV
    record, which can span lines when a name is quoted. Nothing past it is read.
    """
    codec = (encoding or "utf8-lossy").lower()
    errors = "replace" if codec == "utf8-lossy" else "strict"
    codec = "utf-8-sig" if codec in ("utf8", "utf8-lossy") else codec
    opener: Any = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding=codec, errors=errors, newline="") as fh:
        return next(csv.reader(fh), [])


def raw_structure_errors(
    src_dir: Path, table_cfg: TableConfig, src_cfg: SourceConfig | None = None
) -> list[str]:
    """Report configured columns (physical names) missing from a table's raw files.

    Read only each file's header or Parquet schema, never its data. See
    :func:`raw_inputs` for *src_cfg*.
    """
    selected = raw_inputs(src_dir, table_cfg, src_cfg)
    if selected is None:
        return [f"{table_cfg.table_name}: raw files missing"]
    kind, rel_paths = selected
    wanted = table_cfg.csv_columns_to_read()
    if not wanted:
        return []  # No columns are required.
    errors = []
    for rel in rel_paths:
        path = src_dir / rel
        try:
            if kind == "parquet":
                found = set(pq.read_schema(path).names)
            else:
                found = set(_csv_header(path, table_cfg.encoding))
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            errors.append(f"{table_cfg.table_name}: cannot read the header of {rel} ({exc})")
            continue
        lacking = [c for c in wanted if c not in found]
        if lacking:
            errors.append(f"{table_cfg.table_name}: column(s) {lacking} missing from {rel}")
    return errors


def raw_input_rows(
    src_dir: Path, table_cfg: TableConfig, src_cfg: SourceConfig | None = None
) -> int | None:
    """Input rows of a table read from raw Parquet files (footers only); ``None`` for CSV."""
    selected = raw_inputs(src_dir, table_cfg, src_cfg)
    if selected is None or selected[0] != "parquet":
        return None
    return parquet_rows([src_dir / rel for rel in selected[1]])


def _read_parquet_files(src_dir: Path, table_cfg: TableConfig) -> pl.DataFrame:
    """Read and concatenate a table's Parquet inputs using their stored types.

    Select the configured columns by CSV name and upcast Float32 columns.
    """
    columns_to_read = table_cfg.csv_columns_to_read()
    frames = []

    for filename in table_cfg.files:
        pq_filename = _csv_to_parquet_path(filename)
        path = src_dir / pq_filename

        if not path.exists():
            raise FileNotFoundError(f"Parquet source file not found: {path}. Expected at {src_dir}")

        df = pl.read_parquet(path)

        # Select by CSV name to exclude extra columns before renaming.
        available = set(df.columns)
        cols_to_select = [c for c in columns_to_read if c in available]
        if cols_to_select:
            df = df.select(cols_to_select)

        df = _upcast_float32(df)

        frames.append(df)

    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames)


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


def _count_check(
    key: str, table_cfg: TableConfig, allow: bool, accepted: list[str]
) -> Callable[[int], None]:
    """Return a check of a table's input rows against its configured count.

    The check raises on a mismatch unless *allow*. An accepted table is added
    to *accepted*.
    """

    def check(observed: int) -> None:
        expected = table_cfg.num_rows
        if expected is None or observed == expected:
            return
        if not allow:
            raise SourceVersionError(
                f"Table '{table_cfg.table_name}' of {key} has {observed} input rows, the "
                f"configuration expects {expected}; nothing of it was written. The folder "
                "may hold another version of the dataset. If you know the data is right, "
                "accept the count with allow_row_count_mismatch=True "
                "(CLI: --allow-row-count-mismatch)."
            )
        accepted.append(table_cfg.table_name)

    return check


def _current_inputs(
    src_dir: Path, table_cfg: TableConfig, src_cfg: SourceConfig | None
) -> list[dict[str, Any]] | None:
    selected = raw_inputs(src_dir, table_cfg, src_cfg)
    return None if selected is None else file_inputs(src_dir, selected[1])


def _unchanged(
    src_dir: Path,
    table_cfg: TableConfig,
    record: dict[str, Any] | None,
    src_cfg: SourceConfig | None,
) -> bool:
    """Check whether the configuration, raw files and output match the record.

    If the entire raw set is gone, check the configuration and Parquet files
    alone. Partial removal invalidates the record.
    """
    if not record or record.get("written") is None:
        return False
    if record.get("config_digest") != table_digest(table_cfg):
        return False
    recorded = record.get("inputs") or []
    current = _current_inputs(src_dir, table_cfg, src_cfg)
    if current is not None:
        if current != recorded:
            return False
    elif any((src_dir / r["path"]).exists() for r in recorded):
        return False  # part of the recorded set is gone
    return _output_matches(src_dir, table_cfg, record)


def _output_matches(src_dir: Path, table_cfg: TableConfig, record: dict[str, Any]) -> bool:
    """Whether a table's Parquet files are there, with the columns and rows its record names."""
    if record.get("written") is None or imported_files(src_dir, table_cfg) is None:
        return False
    if imported_structure_errors(src_dir, table_cfg):
        return False
    try:
        return bool(parquet_rows(table_parquet_paths(src_dir, table_cfg)) == record["written"])
    except (OSError, ValueError):
        return False


def import_src(
    source: str | SourceConfig,
    data_dir: str | os.PathLike[str] | None = None,
    tables: list[str] | None = None,
    force: bool = False,
    verbose: bool = True,
    *,
    allow_row_count_mismatch: bool = False,
) -> None:
    """Import the raw files of a source version to Parquet.

    The folder is ``<data_dir>/<name>/v<token>/`` (see *Versions* in the data
    guide). A key such as ``"miiv@3.1"`` selects a version, while ``"miiv"``
    selects the latest downloaded version. Parquet files are written next to
    the raw files, with the smallest configured tables first.

    Before writing each table, check its raw headers for configured columns
    and compare its input row count before callbacks with the configured
    count. A mismatch can indicate another version and stops the import
    unless allowed. Skip tables whose raw files, configuration and Parquet
    files match their records. The marker records each imported table and
    stays ``importing`` until every table imported by default has a record,
    then becomes ``complete``.

    Read tables as UTF-8 with U+FFFD for invalid bytes unless the configuration
    specifies an ``encoding``, such as ``windows-1252`` for AmsterdamUMCdb.
    Large tables are imported in chunks. Temporary files in
    ``<folder>/.pricu_stream_<table>_*/`` can take up to the size of the
    Parquet output plus a transcoded UTF-8 copy of a non-UTF-8 CSV.

    Args:
        source: Source key or configuration.
        data_dir: Base data directory (see :func:`~pricu.attach_src`).
        tables: Tables to import. With ``None``, import all default tables.
            Name tables imported only on request explicitly, such as SICdb's
            per-minute ``data_float_m``.
        force: Re-import tables that are already imported.
        verbose: Report progress.
        allow_row_count_mismatch: Import tables whose input row counts differ
            from the configuration. A :class:`~pricu.SourceVersionWarning`
            lists them, and the marker records accepted counts for these raw
            files and this configuration. Tables and columns remain required.

    Raises:
        ValueError: If a table is not part of the source.
        FileNotFoundError: If no raw files are found, or some of *tables* are
            missing.
        SourceVersionError: If the folder is not downloaded or not marked, a
            configured table or column is missing, or a row count differs.
    """
    data_dir = as_path(data_dir)
    resolved = resolve_src_dir(source, data_dir, "import")
    src_cfg, src_dir = resolved.cfg, resolved.src_dir
    versioned = src_cfg.version is not None
    if versioned and resolved.state in (ABSENT, "downloading"):
        raise SourceVersionError(
            f"{src_cfg.key} is not downloaded in {src_dir}: "
            f"{next_step(src_cfg.key, resolved.state, data_dir)}"
        )

    _output(f"Importing source '{src_cfg.key}'", verbose=verbose)

    # Include ``import_on_request`` tables only when named.
    table_names = tables or [
        name for name, cfg in src_cfg.tables.items() if not cfg.import_on_request
    ]
    for tbl_name in table_names:
        if tbl_name not in src_cfg.tables:
            raise ValueError(
                f"Table '{tbl_name}' not in source '{src_cfg.name}'. "
                f"Available: {list(src_cfg.tables.keys())}"
            )

    if not src_dir.is_dir():
        raise FileNotFoundError(
            f"No CSV files found for source '{src_cfg.name}' in {src_dir}.\n"
            f"Download the data first (pricu.download_src({src_cfg.key!r})) or check the "
            f"data_dir parameter.\n\n"
            f"Expected layout:\n{_format_expected_layout(src_cfg, src_dir)}"
        )

    accepted: list[str] = []
    with import_lock(src_dir):
        marker = read_marker(src_dir, src_cfg)
        # Treat tables already imported in an unmarked versionless folder as done.
        legacy = marker is None and not versioned
        if marker is None:
            marker = new_marker(src_cfg, "raw")
        before = copy.deepcopy(marker)
        # Drop stored records for tables absent from the configuration.
        marker["tables"] = records = {
            t: r for t, r in marker["tables"].items() if t in src_cfg.tables
        }

        def is_done(name: str) -> bool:
            tbl = src_cfg.tables[name]
            if legacy:
                return is_table_imported(src_dir, tbl)
            return _unchanged(src_dir, tbl, records.get(name), src_cfg)

        done = [] if force else [t for t in table_names if is_done(t)]
        pending = [t for t in table_names if t not in done]
        available, missing = _check_csv_availability(src_dir, src_cfg, pending, verbose)

        if not available and not done:
            raise FileNotFoundError(
                f"No CSV files found for source '{src_cfg.name}' in {src_dir}.\n"
                f"Download the data first (pricu.download_src({src_cfg.key!r})) or check the "
                f"data_dir parameter.\n\n"
                f"Expected layout:\n{_format_expected_layout(src_cfg, src_dir)}"
            )
        if tables is not None and missing:
            raise FileNotFoundError(
                f"Missing CSV files for requested tables: {missing}.\n"
                f"Check the data_dir parameter.\n\n"
                f"Expected layout:\n{_format_expected_layout(src_cfg, src_dir)}"
            )
        if versioned and missing:
            raise SourceVersionError(
                f"{src_dir} lacks the raw files of table(s) {missing} of {src_cfg.key}. "
                f"Download them with `pricu download {src_cfg.key} --tables ...`, or "
                "import the other tables by naming them: import_src(..., tables=[...])."
            )
        structure = [
            e for t in available for e in raw_structure_errors(src_dir, src_cfg.tables[t], src_cfg)
        ]
        if structure:
            raise SourceVersionError(
                f"{src_dir} does not match the configuration of {src_cfg.key}:\n  "
                + "\n  ".join(structure)
            )

        for name in done:
            if legacy:
                tbl = src_cfg.tables[name]
                records[name] = _record(
                    src_dir, tbl, None, False, _current_inputs(src_dir, tbl, src_cfg)
                )
            _output(f"  Skipping '{name}' (already imported)", verbose=verbose)

        # Start with the smallest configured table to detect version mismatches early.
        order = sorted(
            available,
            key=lambda t: (src_cfg.tables[t].num_rows is None, src_cfg.tables[t].num_rows or 0),
        )
        if order:
            marker["state"] = "importing"
            marker["config_digest"] = config_digest(src_cfg)
            write_marker(src_dir, marker)
        for name in order:
            tbl = src_cfg.tables[name]
            earlier = records.pop(name, None) or {}
            # Clear the output record during the rewrite and preserve any
            # accepted count until the import succeeds.
            if earlier.get("accepted"):
                records[name] = {**earlier, "written": None}
            write_marker(src_dir, marker)
            # Reuse a count accepted by `pricu mark` only for matching
            # configuration and inputs. Check the same input snapshot after import.
            read_inputs = _current_inputs(src_dir, tbl, src_cfg)
            kept = acceptance_holds(src_dir, tbl, earlier, read_inputs)
            check = _count_check(src_cfg.key, tbl, allow_row_count_mismatch or kept, accepted)
            observed = _import_table_into(src_dir, src_cfg.name, tbl, verbose, check, src_cfg)
            if _current_inputs(src_dir, tbl, src_cfg) != read_inputs:
                raise SourceVersionError(
                    f"The raw files of table '{name}' changed while it was imported, so its "
                    "Parquet files may not match them; the table is not recorded. Import it "
                    "again once the raw files are stable."
                )
            records[name] = _record(src_dir, tbl, observed, name in accepted, read_inputs)
            write_marker(src_dir, marker)

        # Completion requires matching output records for all default tables,
        # including those outside this request.
        every = [t for t, c in src_cfg.tables.items() if not c.import_on_request]
        marker["state"] = (
            "complete"
            if all(_output_matches(src_dir, src_cfg.tables[t], records.get(t) or {}) for t in every)
            else "importing"
        )
        marker["config_digest"] = config_digest(src_cfg)
        marker["checks"] = {
            "structure": "pass",
            "counts": "accepted" if any(r.get("accepted") for r in records.values()) else "pass",
            "accepted": sorted(t for t, r in records.items() if r.get("accepted")),
            # A table imported before it had an expected count is judged by its record.
            "uncounted": sorted(
                t
                for t, r in records.items()
                if src_cfg.tables[t].num_rows is None
                or (r.get("expected") is None and r.get("observed") != src_cfg.tables[t].num_rows)
            ),
        }
        if order or marker != before:  # Write only after an import or a marker change.
            write_marker(src_dir, marker)

    if accepted:
        warnings.warn(
            f"Row counts of {src_cfg.key} accepted although they differ from the "
            f"configuration: {', '.join(accepted)}",
            SourceVersionWarning,
            stacklevel=2,
        )
    _output(f"Import complete for source '{src_cfg.key}'", verbose=verbose)


def _record(
    src_dir: Path,
    table_cfg: TableConfig,
    observed: int | None,
    accepted: bool,
    inputs: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Build the marker entry for an imported table.

    *inputs* contains the raw file fingerprints captured before reading.
    """
    return {
        "expected": table_cfg.num_rows,
        "observed": observed,
        "written": parquet_rows(table_parquet_paths(src_dir, table_cfg)),
        "accepted": accepted,
        "inputs": inputs or [],
        "config_digest": table_digest(table_cfg),
    }


def import_table(
    source_name: str,
    table_cfg: TableConfig,
    data_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
    verbose: bool = True,
    *,
    allow_row_count_mismatch: bool = False,
) -> None:
    """Import one table into a user-managed ``<data_dir>/<source_name>/`` folder.

    Check the configured input row count and hold the folder lock to
    serialize imports. Use :func:`import_src` for version resolution and
    marker writes.

    Args:
        source_name: Source name.
        table_cfg: The table's configuration.
        data_dir: Base data directory (see :func:`~pricu.attach_src`).
        force: Re-import if already imported.
        verbose: Report progress.
        allow_row_count_mismatch: Write the table even if its input rows
            differ from the configured count (with a warning).

    Raises:
        SourceVersionError: If the input rows differ from the configured count,
            or another process holds the folder's import lock.
    """
    src_dir = src_data_dir(source_name, as_path(data_dir))
    accepted: list[str] = []
    # The folder lock keeps this apart from import_src and other imports of the
    # folder. import_src never calls import_table, so one process never takes
    # the lock twice.
    with import_lock(src_dir):
        if not force and is_table_imported(src_dir, table_cfg):
            _output(f"  Skipping '{table_cfg.table_name}' (already imported)", verbose=verbose)
            return
        check = _count_check(source_name, table_cfg, allow_row_count_mismatch, accepted)
        _import_table_into(src_dir, source_name, table_cfg, verbose, check)
    if accepted:
        warnings.warn(
            f"Row count of table '{table_cfg.table_name}' accepted although it differs "
            "from the configuration",
            SourceVersionWarning,
            stacklevel=2,
        )


def _import_table_into(
    src_dir: Path,
    source_name: str,
    table_cfg: TableConfig,
    verbose: bool,
    check_rows: Callable[[int], None],
    src_cfg: SourceConfig | None = None,
) -> int:
    """Write one table's Parquet file(s) into *src_dir*; return its input rows.

    *src_cfg*: the source of the table, whose other outputs are never read as
    its raw files (see :func:`raw_inputs`).
    """
    # Invalidate cached tables and derived results even if the write fails.
    invalidate_src(source_name, src_dir)
    try:
        return _write_imported_table(src_dir, table_cfg, verbose, check_rows, src_cfg)
    finally:
        invalidate_src(source_name, src_dir)


def _write_imported_table(
    src_dir: Path,
    table_cfg: TableConfig,
    verbose: bool,
    check_rows: Callable[[int], None] | None = None,
    src_cfg: SourceConfig | None = None,
) -> int:
    """Write one table's Parquet file(s) from its raw files; return its input rows.

    ``check_rows`` gets the input rows, counted before any import callback,
    before anything is written; it raises to stop the import.
    """
    _output(f"  Importing '{table_cfg.table_name}'...", verbose=verbose)

    # Prefer Parquet to avoid parsing CSV.
    use_parquet = _has_parquet_sources(src_dir, table_cfg, src_cfg)

    # Stream partitioned Parquet to bound memory use.
    if use_parquet and table_cfg.is_partitioned:
        rows = _import_partitioned_parquet(src_dir, table_cfg, verbose, check_rows=check_rows)
        _output(f"  Done '{table_cfg.table_name}'", verbose=verbose)
        return rows

    # Stream partitioned CSV tables and those opted in via ``import_mode`` to
    # bound memory by a chunk or partition. Use the eager path for smaller tables.
    if not use_parquet and table_cfg.streams_csv:
        rows = _stream_csv(src_dir, table_cfg, verbose, check_rows=check_rows)
        _output(f"  Done '{table_cfg.table_name}'", verbose=verbose)
        return rows

    if use_parquet:
        _output("    Reading from parquet sources", verbose=verbose)
        df = _read_parquet_files(src_dir, table_cfg)
    else:
        df = _read_csv_files(src_dir, table_cfg)

        df = _parse_logicals(df, table_cfg)

        df = _parse_datetimes(df, table_cfg)

    # Count rows before callbacks can change the input size.
    rows = len(df)
    if check_rows is not None:
        check_rows(rows)

    table_cb = _get_table_callback(table_cfg.callback) if table_cfg.callback else None

    # Delegate partitioned callbacks to _write_partitioned to limit memory use.
    if table_cb is not None and not table_cfg.is_partitioned:
        df = table_cb(df)

    # Partitioned tables with a callback rename in _write_partitioned, after the callback.
    rename_map = table_cfg.col_rename_map
    if rename_map and not (table_cfg.is_partitioned and table_cb is not None):
        df = df.rename(rename_map)

    if table_cfg.is_partitioned:
        _write_partitioned(df, src_dir, table_cfg, table_cb=table_cb)
    else:
        _write_single(df, src_dir, table_cfg)

    _output(f"  Done '{table_cfg.table_name}'", verbose=verbose)
    return rows


# Pieces buffered in memory before a partitioned parquet import writes them out.
_PARQUET_SPILL_BYTES = 2 * 1024**3


def _import_partitioned_parquet(
    src_dir: Path,
    table_cfg: TableConfig,
    verbose: bool,
    spill_bytes: int = _PARQUET_SPILL_BYTES,
    check_rows: Callable[[int], None] | None = None,
) -> int:
    """Import a partitioned table from Parquet sources in bounded memory.

    As in :func:`_stream_csv`, split one source file at a time by partition.
    At about ``spill_bytes``, flush the buffer to one temporary Parquet file
    per buffered partition to reduce writes. Merge, sort and write one
    partition at a time. Peak memory is roughly the buffer plus one source
    file during reads or one partition during merging.

    Apply any table callback per partition before renaming, as in
    :func:`_write_partitioned`, so it receives the original CSV column names.

    Temporary files in ``<src_dir>/.pricu_stream_<table>_*/`` are on the output
    disk, can take up to the size of the imported table, and are removed on
    exit. ``check_rows`` receives the input row count before any partition is
    written and can raise to stop the import.

    Returns:
        The number of input rows.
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

    # Keep CSV column names until the callback runs, as in _write_partitioned.
    table_cb = _get_table_callback(table_cfg.callback) if table_cfg.callback else None

    # Use the partition column's CSV name while a callback is pending.
    csv_part_col = part_col
    if table_cb is not None:
        col_cfg = table_cfg.cols.get(part_col)
        if col_cfg is not None and col_cfg.name != part_col:
            csv_part_col = col_cfg.name
    active_part_col = csv_part_col if table_cb is not None else part_col

    base = src_dir

    # Stage ``part_<i>/<n>.parquet`` beside the output, as in _stream_csv,
    # with one file per partition per flush, numbered in source file order.
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".pricu_stream_{table_cfg.table_name}_", dir=base))
    buffers: dict[int, list[pl.DataFrame]] = {}
    buffered_bytes = 0
    n_flushes = 0
    input_rows = 0
    # Zero-row template of the first source file after selection and upcasting,
    # before any callback or deferred rename.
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
            input_rows += df.height

            available = set(df.columns)
            cols_to_select = [c for c in columns_to_read if c in available]
            if cols_to_select:
                df = df.select(cols_to_select)

            df = _upcast_float32(df)

            if rename_map and table_cb is None:
                active_renames = {k: v for k, v in rename_map.items() if k in df.columns}
                if active_renames:
                    df = df.rename(active_renames)

            if source_template is None:
                source_template = df.clear()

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
        if check_rows is not None:
            check_rows(input_rows)
        _own_output_dir(base / table_cfg.table_name)

        # Write empty partitions last so every file shares the final schema.
        final_schema: pl.Schema | None = None
        empty_partitions: list[int] = []
        for i in range(part_cfg.n_partitions):
            chunks = sorted((tmp_dir / f"part_{i}").glob("*.parquet"))
            if not chunks:
                empty_partitions.append(i)
                continue

            combined = _finish_partition(pl.read_parquet(chunks))
            final_schema = combined.schema

            # Sort by the partition column's ricu name. Ties keep the source order.
            if combined.height > 0:
                combined = combined.sort(part_col, maintain_order=True)

            path = _own_output(imported_partition_path(src_dir, table_cfg.table_name, i))
            combined.write_parquet(path, compression="lz4")
            del combined
            # Reclaim temporary disk space after each partition.
            shutil.rmtree(tmp_dir / f"part_{i}", ignore_errors=True)

        if empty_partitions:
            if final_schema is not None:
                empty = pl.DataFrame(schema=final_schema)
            else:
                # Use the first source file's template when all partitions are
                # empty. Keep only the output schema in case the callback emits rows.
                assert source_template is not None
                empty = _finish_partition(source_template).clear()
            for i in empty_partitions:
                path = _own_output(imported_partition_path(src_dir, table_cfg.table_name, i))
                empty.write_parquet(path, compression="lz4")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    _output(
        f"    Wrote {part_cfg.n_partitions} partitions",
        verbose=verbose,
    )
    return input_rows


def _read_csv_files(
    src_dir: Path,
    table_cfg: TableConfig,
) -> pl.DataFrame:
    """Read and concatenate CSV files for a table."""
    schema_overrides = table_cfg.polars_schema_overrides()
    columns_to_read = table_cfg.csv_columns_to_read()
    frames = []

    for filename in table_cfg.files:
        path = raw_csv_path(src_dir, filename)

        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}. Place raw CSV files in {src_dir}")

        # Default to ``utf8-lossy`` to replace invalid UTF-8 bytes with U+FFFD.
        # Set ``TableConfig.encoding`` for other encodings such as AUMC's
        # ``windows-1252``. This reader decodes the whole file in memory, so
        # large tables use ``_stream_csv`` for bounded transcoding.
        encoding = table_cfg.encoding or "utf8-lossy"
        df = pl.read_csv(
            path,
            schema_overrides=schema_overrides,
            columns=columns_to_read,
            null_values=["", "NA", "NULL"],
            infer_schema_length=0,  # Use the configured schema.
            try_parse_dates=False,
            encoding=encoding,
        )
        # Use configuration order because Polars selection order varies by version.
        frames.append(df.select(columns_to_read))

    if len(frames) == 1:
        return frames[0]
    return pl.concat(frames)


def _parse_logicals(df: pl.DataFrame, table_cfg: TableConfig) -> pl.DataFrame:
    """Parse logical columns to boolean, by CSV name before renaming.

    Accepts t/f, true/false, 1/0 and yes/no case-insensitively. Warns on
    unknown encodings, which become null.
    """
    true_values = {"t", "true", "1", "yes"}
    false_values = {"f", "false", "0", "no"}
    known_values = true_values | false_values

    for col_name in table_cfg.logical_cols:
        if col_name not in df.columns:
            continue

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
    """Parse Utf8 datetime columns by CSV name before renaming.

    Reading them as strings lets the configured formats control parsing.
    """
    for _ricu_name, col_cfg in table_cfg.cols.items():
        if col_cfg.spec != ColSpec.DATETIME:
            continue

        col_name = col_cfg.name
        if col_name not in df.columns:
            continue

        fmt = col_cfg.format or "%Y-%m-%d %H:%M:%S"
        parsed = pl.col(col_name).str.strptime(pl.Datetime, fmt, strict=False)
        # Some sources store trailing fractional seconds, which ``%H:%M:%S`` rejects
        # and strict=False would turn into silent nulls. R's readr accepts them, so
        # retry failed parses with chrono's optional fractional-second token.
        parsed_frac = pl.col(col_name).str.strptime(pl.Datetime, fmt + "%.f", strict=False)
        df = df.with_columns(
            pl.when(parsed.is_null() & pl.col(col_name).is_not_null())
            .then(parsed_frac)
            .otherwise(parsed)
            .alias(col_name)
        )

    return df


def _own_output(path: Path) -> Path:
    """Prepare *path* for writing inside the source folder.

    Remove a link at the output path to protect its target.
    """
    if path.is_symlink():
        path.unlink()
    return path


def _own_output_dir(path: Path) -> Path:
    """Like :func:`_own_output`, then create the folder."""
    _own_output(path).mkdir(parents=True, exist_ok=True)
    return path


def _write_single(
    df: pl.DataFrame,
    src_dir: Path,
    table_cfg: TableConfig,
) -> None:
    """Write a non-partitioned table as a single Parquet file."""
    path = _own_output(imported_table_path(src_dir, table_cfg.table_name))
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
    src_dir: Path,
    table_cfg: TableConfig,
    table_cb: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> None:
    """Write a partitioned table as multiple Parquet files.

    When ``table_cb`` is provided, the callback is applied per-partition
    to limit peak memory (e.g. callbacks that expand rows).  Column
    renaming is also deferred to per-partition in that case.
    """
    assert table_cfg.partitioning is not None
    part_cfg = table_cfg.partitioning

    # Use the partition column's CSV name while a callback is pending.
    part_col = part_cfg.col
    csv_part_col = part_col
    if table_cb is not None:
        col_cfg = table_cfg.cols.get(part_col)
        if col_cfg is not None and col_cfg.name != part_col:
            csv_part_col = col_cfg.name

    active_part_col = csv_part_col if table_cb is not None else part_col
    if active_part_col not in df.columns:
        raise ValueError(
            f"Partition column '{active_part_col}' not found in table '{table_cfg.table_name}'. "
            f"Available columns: {df.columns}"
        )

    partition_idx = _assign_partition(df[active_part_col], part_cfg.breaks)
    df = df.with_columns(partition_idx.alias("__partition__"))

    rename_map = table_cfg.col_rename_map if table_cb is not None else {}

    _own_output_dir(src_dir / table_cfg.table_name)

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

        part_df = part_df.sort(part_col, maintain_order=True)

        path = _own_output(imported_partition_path(src_dir, table_cfg.table_name, i))
        part_df.write_parquet(path, compression="lz4")


_STREAM_CHUNK_ROWS = 5_000_000
_NATIVE_CSV_ENCODINGS = ("utf8", "utf8-lossy")
_TRANSCODE_BLOCK_CHARS = 16 * 1024 * 1024


def _transcode_to_utf8(src: Path, encoding: str, dst: Path) -> None:
    """Transcode a possibly gzipped CSV to UTF-8 in bounded memory.

    Polars' lazy CSV reader requires UTF-8, so a table with an ``encoding``
    override such as AUMC's ``windows-1252`` is transcoded to a temporary copy
    before streaming. The copy is roughly the size of the decompressed CSV.
    Decoding is strict, so bytes invalid in ``encoding`` raise instead of
    becoming U+FFFD.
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
    src_dir: Path,
    table_cfg: TableConfig,
    verbose: bool,
    chunk_rows: int = _STREAM_CHUNK_ROWS,
    check_rows: Callable[[int], None] | None = None,
) -> int:
    """Import a CSV table in bounded memory.

    Read ``chunk_rows`` rows at a time. Append unpartitioned chunks to one
    Parquet file in source order. For partitioned tables, stage each chunk by
    partition, then stream the sort and write one partition at a time,
    following R ricu's ``partition_table`` / ``merge_fst_chunks``. Peak memory
    is roughly one chunk during reads or part of one partition during merging.

    Match the eager ``_read_csv_files`` + ``_write_single`` /
    ``_write_partitioned`` path's columns, column order, dtypes and rows.
    Ties on the partition column keep the source order. Write all
    ``n_partitions`` files, including empty ones.

    Count input rows before callbacks. Pass the count to ``check_rows``
    before publishing the output so it can raise to stop import. Return the
    input row count.

    Stage files beside the inputs and outputs in
    ``<src_dir>/.pricu_stream_<table>_*/``. Partition chunks can reach the size
    of the imported table. A non-UTF-8 ``encoding`` also requires a temporary
    UTF-8 copy about the size of the CSV, removed after scanning. Exit and
    exceptions, including ``KeyboardInterrupt``, clean up the directory.
    An abrupt kill such as ``SIGKILL`` leaves it for manual removal.
    """
    import shutil
    import tempfile

    import pyarrow.parquet as pq

    part_cfg = table_cfg.partitioning
    rename_map = table_cfg.col_rename_map
    schema_overrides = table_cfg.polars_schema_overrides()
    columns_to_read = table_cfg.csv_columns_to_read()
    encoding = table_cfg.encoding or "utf8-lossy"

    # Apply a callback in ``ROW_LOCAL_CALLBACKS`` at its declared chunk size
    # before renaming columns.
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

    # Keep temporary chunks on the output disk because they can reach the
    # size of the imported table.
    out_base = src_dir
    out_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".pricu_stream_{table_cfg.table_name}_", dir=out_base))
    writers: dict[int, pq.ParquetWriter] = {}
    empty_template: pl.DataFrame | None = None
    input_rows = 0

    try:
        for file_idx, filename in enumerate(table_cfg.files):
            path = raw_csv_path(src_dir, filename)
            if not path.exists():
                raise FileNotFoundError(
                    f"CSV file not found: {path}. Place raw CSV files in {src_dir}"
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
                infer_schema_length=0,  # Use the configured schema.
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
                # Preserve the schema for empty partitions and tables.
                empty_template = _prepare_chunk(lf.clear().collect())

            for df in lf.collect_batches(chunk_size=chunk_rows):
                input_rows += df.height
                df = _prepare_chunk(df)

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
                f"    Streamed {filename} ({input_rows:,} rows so far)",
                verbose=verbose,
            )

        for writer in writers.values():
            writer.close()

        if check_rows is not None:
            check_rows(input_rows)

        assert empty_template is not None
        if part_cfg is None:
            dst = _own_output(imported_table_path(src_dir, table_cfg.table_name))
            dst.parent.mkdir(parents=True, exist_ok=True)
            chunk_file = tmp_dir / "part_0.parquet"
            if chunk_file.exists():
                chunk_file.replace(dst)  # same filesystem: tmp_dir is under the output dir
            else:
                empty_template.write_parquet(dst, compression="lz4")
            return input_rows

        # Write empty partitions too so is_table_imported() finds the complete set.
        _own_output_dir(src_dir / table_cfg.table_name)
        for i in range(part_cfg.n_partitions):
            dst = _own_output(imported_partition_path(src_dir, table_cfg.table_name, i))
            chunk_file = tmp_dir / f"part_{i}.parquet"
            if chunk_file.exists():
                # Use a stable streaming sort to limit memory and preserve source order for ties.
                pl.scan_parquet(chunk_file).sort(part_cfg.col, maintain_order=True).sink_parquet(
                    dst, compression="lz4"
                )
            else:
                empty_template.write_parquet(dst, compression="lz4")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return input_rows
