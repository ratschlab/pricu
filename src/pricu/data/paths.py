"""Storage path management for ICU data.

Handles platform-specific data directories and the on-disk layout
for raw CSV files and imported Parquet files.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from pricu.config.models import TableConfig

_ENV_VAR = "PRICU_DATA_PATH"


def data_dir(subdir: str | None = None, create: bool = False) -> Path:
    """Get the base data directory, optionally with a subdirectory.

    Priority:
        1. PRICU_DATA_PATH environment variable
        2. Platform default (~/.local/share/pricu on Linux,
           ~/Library/Application Support/pricu on macOS)

    Args:
        subdir: Optional subdirectory to append.
        create: If True, create the directory if it doesn't exist.

    Returns:
        Path to the data directory.
    """
    env_path = os.environ.get(_ENV_VAR)

    if env_path:
        base = Path(env_path)
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "pricu"
    else:
        base = Path.home() / ".local" / "share" / "pricu"

    if subdir:
        base = base / subdir

    if create:
        base.mkdir(parents=True, exist_ok=True)

    return base


def as_path(path: str | os.PathLike[str] | None) -> Path | None:
    """*path* as a :class:`~pathlib.Path`; ``None`` stays ``None``."""
    return None if path is None else Path(path)


def src_data_dir(
    source_name: str,
    data_dir_override: str | os.PathLike[str] | None = None,
    create: bool = False,
) -> Path:
    """Get the data directory for a specific source.

    Args:
        source_name: Name of the data source (e.g., 'mimic_demo').
        data_dir_override: Override the base data directory (str or path).
        create: If True, create the directory if it doesn't exist.

    Returns:
        Path like {data_dir}/{source_name}/
    """
    base = data_dir() if data_dir_override is None else Path(data_dir_override)
    path = base / source_name

    if create:
        path.mkdir(parents=True, exist_ok=True)

    return path


def raw_csv_path(
    source_name: str,
    filename: str,
    data_dir_override: Path | None = None,
) -> Path:
    """Get the path to a raw CSV file.

    Args:
        source_name: Name of the data source.
        filename: CSV filename (e.g., 'ADMISSIONS.csv.gz').
        data_dir_override: Override the base data directory.

    Returns:
        Path like {data_dir}/{source_name}/{filename}
    """
    return src_data_dir(source_name, data_dir_override) / filename


def imported_table_path(
    source_name: str,
    table_name: str,
    data_dir_override: Path | None = None,
) -> Path:
    """Get the path for a non-partitioned imported Parquet file.

    Args:
        source_name: Name of the data source.
        table_name: Table name (e.g., 'admissions').
        data_dir_override: Override the base data directory.

    Returns:
        Path like {data_dir}/{source_name}/{table_name}.parquet
    """
    return src_data_dir(source_name, data_dir_override) / f"{table_name}.parquet"


def imported_partition_path(
    source_name: str,
    table_name: str,
    partition_index: int,
    data_dir_override: Path | None = None,
) -> Path:
    """Get the path for a single partition Parquet file.

    Args:
        source_name: Name of the data source.
        table_name: Table name (e.g., 'chartevents').
        partition_index: Zero-based partition index.
        data_dir_override: Override the base data directory.

    Returns:
        Path like {data_dir}/{source_name}/{table_name}/{partition_index}.parquet
    """
    return src_data_dir(source_name, data_dir_override) / table_name / f"{partition_index}.parquet"


def table_parquet_paths(
    source_name: str,
    table_cfg: TableConfig,
    data_dir_override: Path | None = None,
) -> list[Path]:
    """Get all expected Parquet file paths for a table.

    Args:
        source_name: Name of the data source.
        table_cfg: Table configuration.
        data_dir_override: Override the base data directory.

    Returns:
        List of expected Parquet file paths.
    """
    if table_cfg.is_partitioned:
        return [
            imported_partition_path(source_name, table_cfg.table_name, i, data_dir_override)
            for i in range(table_cfg.n_partitions)
        ]
    return [imported_table_path(source_name, table_cfg.table_name, data_dir_override)]


def is_table_imported(
    source_name: str,
    table_cfg: TableConfig,
    data_dir_override: Path | None = None,
) -> bool:
    """Check if a table has been imported (all expected Parquet files exist).

    Args:
        source_name: Name of the data source.
        table_cfg: Table configuration.
        data_dir_override: Override the base data directory.

    Returns:
        True if all expected Parquet files exist.
    """
    paths = table_parquet_paths(source_name, table_cfg, data_dir_override)
    return all(p.exists() for p in paths)
