"""Check a source folder against the configured dataset version.

Every configured table and column must be present, and every table with a
configured row count must have that count. The checks read file headers,
Parquet schemas and Parquet footers only, never data rows. Two versions that
agree in every header and every counted table cannot be told apart. The
report lists the tables without a count, so missing evidence stays visible.
"""

from __future__ import annotations

import os
import shlex
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pricu.config.loader import SourceVersionError, SourceVersionWarning, parse_src_key
from pricu.config.models import SourceConfig, TableConfig
from pricu.data.marker import (
    ABSENT,
    Marker,
    file_inputs,
    import_lock,
    new_marker,
    read_marker,
    table_digest,
    write_marker,
)
from pricu.data.paths import as_path, src_data_dir, table_parquet_paths, version_data_dir

__all__ = ["SourceCheck", "check_src_fingerprint", "mark_src_dir"]


def parquet_rows(paths: list[Path]) -> int:
    """Rows of Parquet files, from their footers."""
    return sum(pq.read_metadata(p).num_rows for p in paths)


def acceptance_holds(
    src_dir: Path,
    table_cfg: TableConfig,
    record: dict[str, Any],
    current: list[dict[str, Any]] | None,
) -> bool:
    """Whether a recorded acceptance of a count mismatch still applies.

    An acceptance is bound to the table's configuration and to the raw files it
    was made for. Another configuration or changed raw files need a new one.
    *current* are the fingerprints of the raw files as taken by the caller, who
    compares the same snapshot later; ``None`` if the raw set is gone.
    """
    if not record.get("accepted") or record.get("config_digest") != table_digest(table_cfg):
        return False
    recorded = record.get("inputs") or []
    if current is None:  # the raw set was removed after the record was made
        return not any((src_dir / r["path"]).exists() for r in recorded)
    return current == recorded


def imported_files(src_dir: Path, table_cfg: TableConfig) -> list[Path] | None:
    """The Parquet files of an imported table; ``None`` if none of them exists."""
    paths = table_parquet_paths(src_dir, table_cfg)
    return paths if any(p.exists() for p in paths) else None


def stray_files(src_dir: Path, table_cfg: TableConfig) -> list[str]:
    """Files in a partitioned table's folder that the importer does not write."""
    if not table_cfg.is_partitioned:
        return []
    folder = src_dir / table_cfg.table_name
    if not folder.is_dir():
        return []
    expected = {p.name for p in table_parquet_paths(src_dir, table_cfg)}
    return sorted(
        f"{table_cfg.table_name}/{p.name}" for p in folder.iterdir() if p.name not in expected
    )


def imported_structure_errors(src_dir: Path, table_cfg: TableConfig) -> list[str]:
    """Report missing partition files or logical columns.

    Import callbacks can reshape tables, so check file presence for their
    output and rely on the raw input's column checks.
    """
    paths = table_parquet_paths(src_dir, table_cfg)
    name = table_cfg.table_name
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        return [f"{name}: Parquet file(s) missing: {', '.join(missing)}"]
    if table_cfg.callback is not None:
        return []
    errors = []
    for path in paths:
        try:
            cols = set(pq.read_schema(path).names)
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: cannot read the schema of {path.relative_to(src_dir)} ({exc})")
            continue
        lacking = [c for c in table_cfg.ricu_col_names if c not in cols]
        if lacking:
            errors.append(f"{name}: column(s) {lacking} missing from {path.relative_to(src_dir)}")
    return errors


@dataclass
class SourceCheck:
    """What :func:`check_src_fingerprint` found in a source folder.

    Attributes:
        key: The source key checked.
        src_dir: The folder.
        state: The folder's marker state, ``unmarked`` or ``absent``.
        missing_tables: Configured tables with neither raw nor imported files.
        structure_errors: Missing files and columns, one message each.
        count_mismatches: Table to (expected, found) rows. Found is the
            number of input rows, or of written rows where the marker
            records them.
        uncounted: Tables whose row count is not checked (no configured
            count, or input rows only known after an import).
        stray_files: Files in a partitioned table's folder that the importer
            does not write; they are ignored.
    """

    key: str
    src_dir: Path
    state: str
    missing_tables: list[str] = field(default_factory=list)
    structure_errors: list[str] = field(default_factory=list)
    count_mismatches: dict[str, tuple[int | None, int]] = field(default_factory=dict)
    uncounted: list[str] = field(default_factory=list)
    stray_files: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """No missing table, file or column and no differing row count."""
        return not (self.missing_tables or self.structure_errors or self.count_mismatches)

    def as_dict(self) -> dict[str, Any]:
        """The result as recorded in the marker's ``checks``."""
        return {
            "structure": "fail" if self.missing_tables or self.structure_errors else "pass",
            "counts": "fail" if self.count_mismatches else "pass",
            "missing_tables": self.missing_tables,
            "structure_errors": self.structure_errors,
            "count_mismatches": {t: list(v) for t, v in self.count_mismatches.items()},
            "uncounted": self.uncounted,
            "stray_files": self.stray_files,
        }


def _check(cfg: SourceConfig, src_dir: Path, marker: Marker | None) -> SourceCheck:
    from pricu.data.importer import raw_input_rows, raw_inputs, raw_structure_errors

    state = (
        str(marker["state"]) if marker is not None else ("unmarked" if src_dir.is_dir() else ABSENT)
    )
    report = SourceCheck(cfg.key, src_dir, state)
    records = marker["tables"] if marker is not None else {}
    for name, tbl in cfg.tables.items():
        imported = imported_files(src_dir, tbl)
        raw = raw_inputs(src_dir, tbl, cfg)
        if imported is None and raw is None:
            if not tbl.import_on_request:
                report.missing_tables.append(name)
            continue
        report.stray_files += stray_files(src_dir, tbl)
        raw_errors = raw_structure_errors(src_dir, tbl, cfg) if raw is not None else []
        report.structure_errors += raw_errors
        imported_errors = imported_structure_errors(src_dir, tbl) if imported is not None else []
        report.structure_errors += imported_errors
        # Compare the configured count with the raw Parquet footer counts, also
        # when an output exists. Otherwise use the recorded input rows, then the
        # written rows of a table imported without a callback. CSV input is
        # counted on import.
        record = records.get(name) or {}
        found: int | None = None
        if raw is not None and raw[0] == "parquet":
            try:
                found = raw_input_rows(src_dir, tbl, cfg)
            except (OSError, ValueError) as exc:
                if not any(e.startswith(f"{tbl.table_name}: ") for e in raw_errors):
                    report.structure_errors.append(
                        f"{name}: cannot read the Parquet footers of the raw files ({exc})"
                    )
        written_rows: int | None = None
        if imported is not None and not imported_errors and tbl.callback is None:
            try:
                written_rows = parquet_rows(imported)
            except (OSError, ValueError):
                written_rows = None
        if found is None:
            found = record.get("observed")
        elif record.get("written") is None and written_rows is not None and written_rows != found:
            # Without an import record, only the raw input can be compared with
            # the output. Fewer rows may mean a truncated write.
            report.structure_errors.append(
                f"{name}: the Parquet files hold {written_rows} rows, the raw input {found}"
            )
        if found is None:
            found = written_rows
        if tbl.num_rows is None or found is None:
            report.uncounted.append(name)
        elif found != tbl.num_rows and not acceptance_holds(
            src_dir, tbl, record, None if raw is None else file_inputs(src_dir, raw[1])
        ):
            report.count_mismatches[name] = (tbl.num_rows, found)
        if imported is not None and not imported_errors and record.get("written") is not None:
            try:
                written = parquet_rows(imported)
            except (OSError, ValueError):
                written = -1
            if written != record["written"]:
                report.structure_errors.append(
                    f"{name}: the Parquet files hold {written} rows, the import wrote "
                    f"{record['written']}; they changed since the import"
                )
    return report


def _key_cfg(key: str | SourceConfig) -> SourceConfig:
    from pricu.config.loader import load_src_cfg

    if isinstance(key, SourceConfig):
        cfg = key
    else:
        if parse_src_key(key)[1] is None and load_src_cfg(key).version is not None:
            raise SourceVersionError(
                f"Name the version: e.g. '{load_src_cfg(key).key}', not '{key}'"
            )
        cfg = load_src_cfg(key)
    return cfg


def _folder(cfg: SourceConfig, data_dir: str | os.PathLike[str] | None) -> Path:
    if cfg.version is None:
        return src_data_dir(cfg.name, data_dir)
    return version_data_dir(cfg.name, cfg.version, data_dir)


def check_src_fingerprint(
    key: str | SourceConfig, data_dir: str | os.PathLike[str] | None = None
) -> SourceCheck:
    """Check a source folder against the configuration of a version; write nothing.

    Raw files are checked against the physical column names (the importer's
    own file choice and reader settings, the header only), imported Parquet
    files against the column names pricu uses and their row counts against
    the marker. No data rows are read.

    Args:
        key: Source key with a version, e.g. ``"miiv@3.1"``, or a configuration.
        data_dir: Base data directory (see :func:`~pricu.attach_src`).

    Returns:
        The findings; :attr:`SourceCheck.ok` tells whether all checks passed.

    Raises:
        SourceVersionError: If the key names no version or the marker cannot
            be read.
    """
    cfg = _key_cfg(key)
    src_dir = _folder(cfg, as_path(data_dir))
    return _check(cfg, src_dir, read_marker(src_dir, cfg))


def _state_after_mark(cfg: SourceConfig, src_dir: Path) -> str:
    """``complete`` if every present table is imported, ``raw`` if none is, else ``importing``."""
    from pricu.data.importer import raw_inputs

    present = [
        t
        for t, tbl in cfg.tables.items()
        if not tbl.import_on_request
        and (raw_inputs(src_dir, tbl, cfg) is not None or imported_files(src_dir, tbl) is not None)
    ]
    done = [t for t in present if imported_files(src_dir, cfg.tables[t]) is not None]
    if not done:
        return "raw"
    return "complete" if len(done) == len(present) else "importing"


def mark_src_dir(
    key: str | SourceConfig,
    data_dir: str | os.PathLike[str] | None = None,
    *,
    allow_row_count_mismatch: bool = False,
) -> Path:
    """Check a version folder and write its marker (``pricu mark KEY``).

    For a folder filled by hand, e.g. after moving existing files into
    ``<data_dir>/<name>/v<token>/``. Runs the structure check and, for
    imported tables and raw Parquet input, the row counts, then writes the
    marker with state ``raw``, ``importing`` or ``complete``.

    Args:
        key: Source key with a version, e.g. ``"miiv@3.1"``, or a configuration.
        data_dir: Base data directory (see :func:`~pricu.attach_src`).
        allow_row_count_mismatch: Accept row counts that differ from the
            configuration (with a warning listing the tables). Missing tables
            and columns are never accepted.

    Returns:
        The version folder.

    Raises:
        SourceVersionError: If the key names no version, the folder is empty,
            a table or column is missing, or a row count differs (unless
            accepted).
    """
    from pricu.data.importer import raw_inputs

    cfg = _key_cfg(key)
    src_dir = _folder(cfg, as_path(data_dir))
    if not src_dir.is_dir() or not any(src_dir.iterdir()):
        raise SourceVersionError(f"{src_dir} is empty or does not exist")
    with import_lock(src_dir):
        report = _check(cfg, src_dir, None)
        if report.missing_tables or report.structure_errors:
            raise SourceVersionError(_structure_message(cfg, src_dir, report))
        if report.count_mismatches and not allow_row_count_mismatch:
            raise SourceVersionError(_count_message(cfg, src_dir, report.count_mismatches))
        marker = new_marker(cfg, _state_after_mark(cfg, src_dir))
        for name, tbl in cfg.tables.items():
            imported = imported_files(src_dir, tbl)
            raw = raw_inputs(src_dir, tbl, cfg)
            mismatch = report.count_mismatches.get(name)
            if imported is None:
                # A raw-only table has no record, unless a count was accepted: the
                # acceptance is bound to the table's configuration and raw files.
                if mismatch is not None and raw is not None:
                    marker["tables"][name] = {
                        "expected": tbl.num_rows,
                        "observed": mismatch[1],
                        "written": None,
                        "accepted": True,
                        "inputs": file_inputs(src_dir, raw[1]),
                        "config_digest": table_digest(tbl),
                    }
                continue
            written = parquet_rows(imported)
            observed = written if tbl.callback is None else None
            if mismatch is not None:
                observed = mismatch[1]
            marker["tables"][name] = {
                "expected": tbl.num_rows,
                "observed": observed,
                "written": written,
                "accepted": mismatch is not None,
                "inputs": file_inputs(src_dir, raw[1]) if raw is not None else [],
                "config_digest": table_digest(tbl),
            }
        marker["checks"] = report.as_dict()
        write_marker(src_dir, marker)
    if report.count_mismatches:
        warnings.warn(
            f"Row counts of {cfg.key} accepted although they differ from the configuration: "
            + ", ".join(
                f"{t} ({e} expected, {f} found)" for t, (e, f) in report.count_mismatches.items()
            ),
            SourceVersionWarning,
            stacklevel=2,
        )
    return src_dir


def _structure_message(cfg: SourceConfig, src_dir: Path, report: SourceCheck) -> str:
    lines = [f"{src_dir} does not match the configuration of {cfg.key}:"]
    if report.missing_tables:
        lines.append(f"  tables without files: {', '.join(report.missing_tables)}")
    lines += [f"  {e}" for e in report.structure_errors]
    return "\n".join(lines)


def _count_message(
    cfg: SourceConfig, src_dir: Path, mismatches: dict[str, tuple[int | None, int]]
) -> str:
    listed = "; ".join(f"{t}: {f} rows, {e} expected" for t, (e, f) in mismatches.items())
    return (
        f"{src_dir}: row counts differ from the configuration of {cfg.key} ({listed}). "
        "The folder may hold another version. If you know the data is right, accept "
        "the counts with allow_row_count_mismatch=True (CLI: --allow-row-count-mismatch)."
    )


def attach_check(cfg: SourceConfig, src_dir: Path, marker: Marker) -> None:
    """Check a folder before attaching it: imported files as the marker records them.

    Raises:
        SourceVersionError: If a recorded table's files, columns or row
            counts changed since the import, or a table was imported without
            being recorded.
    """
    errors = []
    records = marker["tables"]
    for name, tbl in cfg.tables.items():
        imported = imported_files(src_dir, tbl)
        record = records.get(name) or {}
        if record.get("written") is None:
            if imported is not None:
                errors.append(f"{name}: imported, but not recorded in the marker")
            elif cfg.version is not None and not tbl.import_on_request:
                errors.append(f"{name}: neither recorded in the marker nor imported")
            continue
        if imported is None:
            errors.append(f"{name}: the imported files are gone")
            continue
        found = imported_structure_errors(src_dir, tbl)
        errors += found
        if not found:
            try:
                written = parquet_rows(imported)
            except (OSError, ValueError) as exc:
                errors.append(f"{name}: cannot read the Parquet footers ({exc})")
                continue
            if written != record["written"]:
                errors.append(
                    f"{name}: the Parquet files hold {written} rows, the import wrote "
                    f"{record['written']}"
                )
    if errors:
        # A version folder sits two levels below the data directory, a
        # versionless one directly below it.
        dd = src_dir.parent.parent if cfg.version is not None else src_dir.parent
        hint = f"Import the tables again with pricu.import_src({cfg.key!r}, data_dir={str(dd)!r}, force=True)"
        if cfg.version is not None:
            hint += (
                f", or check the folder and rebuild its marker with "
                f"`pricu mark {cfg.key} --data-dir {shlex.quote(str(dd))}`"
            )
        raise SourceVersionError(
            f"{src_dir} changed since it was imported:\n  " + "\n  ".join(errors) + f"\n{hint}."
        )
