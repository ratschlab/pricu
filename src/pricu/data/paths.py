"""Storage path management for ICU data.

Handles platform-specific data directories, the on-disk layout for raw
files and imported Parquet files, and which version folder an entry point
uses.
"""

from __future__ import annotations

import logging
import os
import shlex
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pricu.config.loader import (
    SourceVersionError,
    SourceVersionWarning,
    is_version,
    list_src_versions,
    load_src_cfg,
    parse_src_key,
    version_token,
    version_tuple,
)
from pricu.config.models import SourceConfig, TableConfig
from pricu.data.marker import ABSENT, BROKEN, MARKER_FILE, UNMARKED, folder_state

logger = logging.getLogger(__name__)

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
    """Get the folder of a source below the base data directory.

    It holds one folder per version (see :func:`version_data_dir`); a
    versionless source keeps its files here directly.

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


def version_data_dir(
    source_name: str,
    version: str,
    data_dir_override: str | os.PathLike[str] | None = None,
) -> Path:
    """The folder of one version of a source: ``{data_dir}/{source_name}/v{token}/``.

    The token is the version with ``_`` for ``.`` (``3.1`` -> ``v3_1``).
    """
    return src_data_dir(source_name, data_dir_override) / version_token(version)


def src_cfg_dir(
    src_cfg: SourceConfig, data_dir_override: str | os.PathLike[str] | None = None
) -> Path:
    """The folder of a source configuration: its version folder, or the source folder if versionless."""
    if src_cfg.version is None:
        return src_data_dir(src_cfg.name, data_dir_override)
    return version_data_dir(src_cfg.name, src_cfg.version, data_dir_override)


def raw_csv_path(src_dir: Path, filename: str) -> Path:
    """Get the path to a raw file of a source folder.

    Args:
        src_dir: The source folder (see :func:`src_cfg_dir`).
        filename: File name relative to it (e.g., 'hosp/admissions.csv.gz').
    """
    return src_dir / filename


def imported_table_path(src_dir: Path, table_name: str) -> Path:
    """Get the path for a non-partitioned imported Parquet file: ``{src_dir}/{table_name}.parquet``.

    Args:
        src_dir: The source folder (see :func:`src_cfg_dir`).
        table_name: Table name (e.g., 'admissions').
    """
    return src_dir / f"{table_name}.parquet"


def imported_partition_path(src_dir: Path, table_name: str, partition_index: int) -> Path:
    """Get the path of one partition: ``{src_dir}/{table_name}/{partition_index}.parquet``.

    Args:
        src_dir: The source folder (see :func:`src_cfg_dir`).
        table_name: Table name (e.g., 'chartevents').
        partition_index: Zero-based partition index.
    """
    return src_dir / table_name / f"{partition_index}.parquet"


def table_parquet_paths(src_dir: Path, table_cfg: TableConfig) -> list[Path]:
    """Get all expected Parquet file paths for a table.

    Args:
        src_dir: The source folder (see :func:`src_cfg_dir`).
        table_cfg: Table configuration.
    """
    if table_cfg.is_partitioned:
        return [
            imported_partition_path(src_dir, table_cfg.table_name, i)
            for i in range(table_cfg.n_partitions)
        ]
    return [imported_table_path(src_dir, table_cfg.table_name)]


def is_table_imported(src_dir: Path, table_cfg: TableConfig) -> bool:
    """Check if a table has been imported (all expected Parquet files exist).

    Args:
        src_dir: The source folder (see :func:`src_cfg_dir`).
        table_cfg: Table configuration.
    """
    return all(p.exists() for p in table_parquet_paths(src_dir, table_cfg))


# ---------------------------------------------------------------------------
# Which version folder an entry point uses
# ---------------------------------------------------------------------------

Entry = Literal["attach", "import", "download"]

# Warnings given once per process.
_warned: set[tuple[str, str]] = set()


@dataclass(frozen=True)
class ResolvedSrc:
    """The configuration and folder an entry point works on.

    Attributes:
        cfg: The resolved configuration (its ``version`` names the folder).
        src_dir: The folder: ``<data_dir>/<name>/v<token>/``, or
            ``<data_dir>/<name>/`` for a versionless source.
        state: The folder's state (see :func:`pricu.data.marker.folder_state`).
        states: The state of every supported version folder present, by version.
    """

    cfg: SourceConfig
    src_dir: Path
    state: str
    states: dict[str, str] = field(default_factory=dict)


def _flat_entries(family_dir: Path) -> list[str]:
    """Entries of a source folder that are not version folders (hidden ones aside)."""
    if not family_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in family_dir.iterdir()
        if not p.name.startswith(".") and not (p.is_dir() and _is_token(p.name))
    )


def _is_token(name: str) -> bool:
    if not name.startswith("v"):
        return False
    return is_version(name[1:].replace("_", "."))


def _cli_data_dir(data_dir_override: str | os.PathLike[str] | None) -> str:
    return "" if data_dir_override is None else f" --data-dir {shlex.quote(str(data_dir_override))}"


def move_instructions(
    name: str, version: str, data_dir_override: str | os.PathLike[str] | None
) -> str:
    """Shell commands that move the flat files of a source into a version folder and mark it."""
    family = src_data_dir(name, data_dir_override)
    target = family / version_token(version)
    fam, tgt = shlex.quote(str(family)), shlex.quote(str(target) + "/")
    return (
        f"mkdir {shlex.quote(str(target))}\n"
        f"find {fam} -mindepth 1 -maxdepth 1 ! -name 'v[0-9]*' -exec mv {{}} {tgt} \\;\n"
        f"pricu mark {name}@{version}{_cli_data_dir(data_dir_override)}"
    )


def _flat_data_error(
    name: str, versions: list[str], data_dir_override: str | os.PathLike[str] | None
) -> SourceVersionError:
    family = src_data_dir(name, data_dir_override)
    head = (
        f"The data of '{name}' in {family} is not in a version folder. pricu keeps each "
        f"version of a dataset in its own folder, e.g. {family / version_token(versions[-1])}. "
        "pricu never moves your data; "
    )
    if len(versions) == 1:
        return SourceVersionError(
            head
            + f"if this is version {versions[0]}, move it with:\n\n"
            + move_instructions(name, versions[0], data_dir_override)
        )
    choices = "\n\n".join(
        f"for version {v}:\n" + move_instructions(name, v, data_dir_override)
        for v in reversed(versions)
    )
    return SourceVersionError(
        head + f"pricu supports versions {', '.join(versions)}. Their files have the same "
        "names and columns, so pricu cannot tell them apart: check which version you "
        "have (e.g. on its download page) and move it with the commands of that "
        f"version. The import then checks the row counts of every table.\n\n{choices}"
    )


def next_step(key: str, state: str, data_dir_override: str | os.PathLike[str] | None) -> str:
    """What to run for a version folder in *state* to make it usable."""
    dd = _cli_data_dir(data_dir_override)
    py_dd = "" if data_dir_override is None else f", data_dir={str(data_dir_override)!r}"
    if state == ABSENT:
        return f"download it with `pricu download {key}{dd}`, then import it with pricu.import_src({key!r}{py_dd})"
    if state == "downloading":
        return f"its download is incomplete: run `pricu download {key}{dd}` again"
    if state in ("raw", "importing"):
        return f"import it with pricu.import_src({key!r}{py_dd})"
    if state == "complete":
        return "it is imported"
    return f"check it and write its marker with `pricu mark {key}{dd}`"


def _describe(
    name: str, states: dict[str, str], data_dir_override: str | os.PathLike[str] | None
) -> str:
    return "\n".join(
        f"  {name}@{v}: {s}; {next_step(f'{name}@{v}', s, data_dir_override)}"
        for v, s in states.items()
    )


def _scan(
    cfg: SourceConfig, versions: list[str], data_dir_override: str | os.PathLike[str] | None
) -> dict[str, str]:
    """The state of each supported version folder present, oldest first."""
    states = {}
    for version in versions:
        folder = version_data_dir(cfg.name, version, data_dir_override)
        state = folder_state(folder, cfg.model_copy(update={"version": version}))
        if state != ABSENT:
            states[version] = state
    return states


def resolve_src_dir(
    source: str | SourceConfig,
    data_dir_override: str | os.PathLike[str] | None,
    entry: Entry,
) -> ResolvedSrc:
    """The configuration and folder *entry* works on (see *Versions* in the data guide).

    A key ``name@version`` or a configuration with a version is explicit; a
    plain name picks a version by the entry point's rule:

    - ``attach``: the latest complete version.
    - ``import``: the latest version that is downloaded or partly imported,
      else the latest complete one.
    - ``download``: the latest supported version.

    Raises:
        SourceVersionError: If the folders are not in a state the entry point
            can use, are not marked, or the data is not in version folders.
    """
    if isinstance(source, SourceConfig):
        cfg, explicit = source, True
    else:
        cfg, explicit = load_src_cfg(source), parse_src_key(source)[1] is not None
    if cfg.version is None:  # versionless: the source folder itself
        folder = src_data_dir(cfg.name, data_dir_override)
        return ResolvedSrc(cfg, folder, folder_state(folder, cfg))

    name = cfg.name
    family = src_data_dir(name, data_dir_override)
    versions = list_src_versions(name) if isinstance(source, str) else [cfg.version]
    if cfg.version not in versions:
        versions = sorted({*versions, cfg.version}, key=version_tuple)
    states = _scan(cfg, versions, data_dir_override)
    flat = _flat_entries(family)
    if flat and not states:
        raise _flat_data_error(name, versions, data_dir_override)
    if flat and ("flat", str(family)) not in _warned:
        _warned.add(("flat", str(family)))
        warnings.warn(
            f"{family} holds files beside its version folders ({', '.join(flat[:5])}"
            f"{', ...' if len(flat) > 5 else ''}); they are ignored.",
            SourceVersionWarning,
            stacklevel=3,
        )

    unmarked = [v for v, s in states.items() if s in (UNMARKED, BROKEN)]
    if explicit:
        state = states.get(cfg.version, ABSENT)
        if state in (UNMARKED, BROKEN):
            raise _unmarked_error(name, cfg.version, state, data_dir_override)
        return ResolvedSrc(
            cfg, version_data_dir(name, cfg.version, data_dir_override), state, states
        )

    if unmarked:
        raise _unmarked_error(name, unmarked[-1], states[unmarked[-1]], data_dir_override)
    if entry == "download":
        version = versions[-1]
    else:
        wanted = ("complete",) if entry == "attach" else ("raw", "importing")
        candidates = [v for v, s in states.items() if s in wanted]
        if not candidates and entry == "import":
            candidates = [v for v, s in states.items() if s == "complete"]
        if not candidates:
            latest = f"{name}@{versions[-1]}"
            listed = (
                _describe(name, states, data_dir_override)
                if states
                else (f"  none; {next_step(latest, ABSENT, data_dir_override)}")
            )
            need = "imported" if entry == "attach" else "downloaded"
            raise SourceVersionError(
                f"No {need} version of '{name}' in {family}. Versions present:\n{listed}"
            )
        version = candidates[-1]
        complete = [v for v, s in states.items() if s == "complete"]
        if entry == "attach" and len(complete) > 1 and ("several", name) not in _warned:
            _warned.add(("several", name))
            warnings.warn(
                f"Several versions of '{name}' are imported ({', '.join(complete)}); "
                f"using {name}@{version}. Name the version in the key to choose another.",
                SourceVersionWarning,
                stacklevel=3,
            )
        elif version != versions[-1]:
            logger.info(
                "Using %s@%s, the latest version of '%s' in %s (latest supported: %s)",
                name,
                version,
                name,
                family,
                versions[-1],
            )
    chosen = cfg if version == cfg.version else load_src_cfg(f"{name}@{version}")
    return ResolvedSrc(
        chosen,
        version_data_dir(name, version, data_dir_override),
        states.get(version, ABSENT),
        states,
    )


def _unmarked_error(
    name: str, version: str, state: str, data_dir_override: str | os.PathLike[str] | None
) -> SourceVersionError:
    folder = version_data_dir(name, version, data_dir_override)
    why = "has no marker" if state == UNMARKED else "has a marker pricu cannot read"
    return SourceVersionError(
        f"{folder} {why} ({MARKER_FILE}). Check that it holds {name}@{version} and write "
        f"its marker with:\n\npricu mark {name}@{version}{_cli_data_dir(data_dir_override)}"
    )
