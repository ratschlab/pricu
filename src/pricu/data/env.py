"""Attached sources: lazy access to the imported Parquet tables."""

from __future__ import annotations

import itertools
import logging
import os
import threading
import warnings
import weakref
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any, TypeVar

import polars as pl

from pricu.config.loader import SourceVersionError, parse_src_key
from pricu.config.models import SourceConfig, TableConfig
from pricu.data.marker import Marker, read_marker
from pricu.data.paths import (
    as_path,
    imported_partition_path,
    imported_table_path,
    is_table_imported,
    next_step,
    resolve_src_dir,
    src_cfg_dir,
    src_data_dir,
    table_parquet_paths,
)

logger = logging.getLogger(__name__)

# Track live environments for ``invalidate_src``.
_envs: weakref.WeakSet[SourceEnv] = weakref.WeakSet()


class SourceTable:
    """One imported table, read on demand.

    Args:
        table_cfg: The table's configuration.
        source_name: Source name.
        data_dir: Base data directory (see :func:`attach_src`); the table is
            read from ``<data_dir>/<source_name>/``.
        src_dir: The source folder to read from instead, e.g. a version
            folder (see :attr:`SourceEnv.src_dir`).
        source_key: The key named in import hints, e.g. ``"sic@1.0.8"``;
            *source_name* by default.
    """

    def __init__(
        self,
        table_cfg: TableConfig,
        source_name: str,
        data_dir: str | os.PathLike[str] | None = None,
        *,
        src_dir: str | os.PathLike[str] | None = None,
        source_key: str | None = None,
    ) -> None:
        self._table_cfg = table_cfg
        self._source_name = source_name
        self._source_key = source_key or source_name
        self._src_dir = (
            Path(src_dir) if src_dir is not None else src_data_dir(source_name, data_dir)
        )
        self._cached_df: pl.DataFrame | None = None

    @property
    def config(self) -> TableConfig:
        """The table configuration."""
        return self._table_cfg

    @property
    def columns(self) -> list[str]:
        """Column names from config (no I/O required)."""
        return self._table_cfg.ricu_col_names

    @property
    def schema(self) -> dict[str, pl.DataType]:
        """Schema from a lazy scan of the Parquet file(s). Minimal I/O."""
        lf = self.lazy()
        return dict(lf.collect_schema())

    @property
    def df(self) -> pl.DataFrame:
        """Eagerly load the full table. Cached after first access."""
        if self._cached_df is None:
            self._cached_df = self.lazy().collect()
        return self._cached_df

    def lazy(self) -> pl.LazyFrame:
        """Return a LazyFrame over the table's Parquet file(s).

        Raises:
            FileNotFoundError: If the table is not imported, or, for a
                partitioned table, if any partition file is missing (e.g. an
                interrupted import). Use :meth:`scan_partitions` to read a
                subset of partitions.
        """
        if self._table_cfg.is_partitioned:
            paths = table_parquet_paths(self._src_dir, self._table_cfg)
            missing = [p for p in paths if not p.exists()]
            if len(missing) == len(paths):
                raise self._not_imported(
                    f"No Parquet files found for table '{self._table_cfg.table_name}' "
                    f"of source '{self._source_name}'. Run import_src() first."
                )
            if missing:
                raise FileNotFoundError(
                    f"Table '{self._table_cfg.table_name}' of source '{self._source_name}' "
                    f"is only partly imported; missing partition files: "
                    f"{', '.join(p.name for p in missing)}. "
                    f"Re-import it with import_src(..., force=True)."
                )
            return pl.scan_parquet(paths)
        else:
            path = imported_table_path(self._src_dir, self._table_cfg.table_name)
            if not path.exists():
                raise self._not_imported(f"Parquet file not found: {path}. Run import_src() first.")
            return pl.scan_parquet(path)

    def _not_imported(self, message: str) -> FileNotFoundError:
        """The error for a table without Parquet files; names the import call it needs."""
        name = self._table_cfg.table_name
        if self._table_cfg.import_on_request:
            message = (
                f"Table '{name}' of source '{self._source_name}' is imported only on "
                f"request, as it is large. Import it with "
                f"pricu.import_src({self._source_key!r}, tables=[{name!r}])."
            )
        return FileNotFoundError(message)

    def scan_partitions(self, indices: list[int]) -> pl.LazyFrame:
        """Return a LazyFrame over some partitions of a partitioned table.

        Args:
            indices: Zero-based partition indices.

        Raises:
            ValueError: If the table is not partitioned.
            FileNotFoundError: If a partition file is missing.
        """
        if not self._table_cfg.is_partitioned:
            raise ValueError(
                f"Table '{self._table_cfg.table_name}' is not partitioned. Use .lazy() instead."
            )

        paths = [
            imported_partition_path(self._src_dir, self._table_cfg.table_name, i) for i in indices
        ]

        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing partition files: {missing}")

        return pl.scan_parquet(paths)

    def clear_cache(self) -> None:
        """Clear the cached DataFrame."""
        self._cached_df = None

    def __repr__(self) -> str:
        status = "loaded" if self._cached_df is not None else "not loaded"
        part = (
            f", {self._table_cfg.n_partitions} partitions" if self._table_cfg.is_partitioned else ""
        )
        return (
            f"SourceTable('{self._table_cfg.table_name}', "
            f"source='{self._source_name}', {status}{part})"
        )


class SourceEnv:
    """An attached source, usually created by :func:`attach_src`.

    Tables are attributes or items (``env.admissions``, ``env["admissions"]``),
    each a :class:`SourceTable`.

    Args:
        src_cfg: The source's configuration.
        data_dir: Base data directory (see :func:`attach_src`).
        src_dir: The folder to read, as :func:`attach_src` resolved it.
            Default: the version folder ``<data_dir>/<name>/v<token>/``, or
            ``<data_dir>/<name>/`` for a versionless configuration. No folder
            check is made here; :func:`attach_src` makes them.
        marker: The folder's marker, if any.
    """

    def __init__(
        self,
        src_cfg: SourceConfig,
        data_dir: str | os.PathLike[str] | None = None,
        *,
        src_dir: str | os.PathLike[str] | None = None,
        marker: Marker | None = None,
    ) -> None:
        self._src_cfg = src_cfg
        self._data_dir = as_path(data_dir)
        self._src_dir = Path(src_dir) if src_dir is not None else src_cfg_dir(src_cfg, data_dir)
        self._marker = marker
        self._tables: dict[str, SourceTable] = {}
        _envs.add(self)

    @property
    def config(self) -> SourceConfig:
        """The source configuration."""
        return self._src_cfg

    @property
    def src_dir(self) -> Path:
        """The folder the tables are read from."""
        return self._src_dir

    @property
    def source_marker(self) -> Marker | None:
        """The folder's marker as read on attach: version, state, per-table import record."""
        return self._marker

    @property
    def id_cfg(self) -> dict[str, Any]:
        """ID configuration for this source."""
        return {k: v.model_dump() for k, v in self._src_cfg.id_cfg.items()}

    def tables(self) -> list[str]:
        """All table names defined for this source."""
        return self._src_cfg.table_names

    def available_tables(self) -> list[str]:
        """Table names that have been imported (Parquet files exist)."""
        return [
            name
            for name, tbl_cfg in self._src_cfg.tables.items()
            if is_table_imported(self._src_dir, tbl_cfg)
        ]

    def _get_table(self, name: str) -> SourceTable:
        """Get or create a SourceTable for the given table name."""
        if name not in self._tables:
            if name not in self._src_cfg.tables:
                raise AttributeError(
                    f"Source '{self._src_cfg.name}' has no table '{name}'. "
                    f"Available: {self.tables()}"
                )
            self._tables[name] = SourceTable(
                self._src_cfg.tables[name],
                self._src_cfg.name,
                src_dir=self._src_dir,
                source_key=self._src_cfg.key,
            )
        return self._tables[name]

    def __getattr__(self, name: str) -> SourceTable:
        """Access tables as attributes: env.admissions."""
        if name.startswith("_"):
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
        return self._get_table(name)

    def __getitem__(self, key: str) -> SourceTable:
        """Access tables by key: env['admissions']."""
        return self._get_table(key)

    def clear_cache(self) -> None:
        """Clear cached DataFrames from all tables."""
        for table in list(self._tables.values()):
            table.clear_cache()

    def __repr__(self) -> str:
        available = self.available_tables()
        total = len(self._src_cfg.tables)
        return f"SourceEnv('{self._src_cfg.key}', {len(available)}/{total} tables imported)"


# ---------------------------------------------------------------------------
# Caches derived from an environment's tables
# ---------------------------------------------------------------------------

_T = TypeVar("_T")

CacheToken = tuple[Path, int, int]

# Caches keyed by source name (a plain ``str`` key, or a tuple starting with it).
# Entries are ``(token, value)``; see :func:`cache_token`.
_env_caches: list[MutableMapping[Any, Any]] = []
_epochs: dict[str, int] = {}
_epoch_counter = itertools.count(1)
_all_epoch = 0
_dirs: dict[str, Path] = {}  # source directory used to fill the cache
_epoch_lock = threading.Lock()


def register_env_cache(cache: MutableMapping[Any, Any]) -> None:
    """Register a cache for :func:`clear_env_caches`; use it via :func:`cache_get` / :func:`cache_put`."""
    _env_caches.append(cache)


def _key_source(key: Any) -> str:
    return key if isinstance(key, str) else key[0]


def cache_token(env: SourceEnv) -> CacheToken:
    """Return the token for *env*: its resolved data directory and clear epochs.

    Take the token before computing a value and pass it to :func:`cache_put`.
    A value whose computation overlapped a clear, or that read another
    directory, is then never served.
    """
    name = env.config.name
    data_dir = _env_dir(env).resolve()
    with _epoch_lock:
        return (data_dir, _epochs.get(name, 0), _all_epoch)


def _env_dir(env: SourceEnv) -> Path:
    """The folder an environment reads (stand-ins without one: the default folder)."""
    folder = getattr(env, "_src_dir", None)
    if folder is not None:
        return Path(folder)
    cfg = env.config
    version = getattr(cfg, "version", None)
    base = src_data_dir(cfg.name, getattr(env, "_data_dir", None))
    return base if version is None else src_cfg_dir(cfg, getattr(env, "_data_dir", None))


def _clear_locked(source_name: str | None) -> bool:
    """Evict a source's entries (``None``: all) and outdate running fills.

    Returns whether there were entries.

    The caller holds ``_epoch_lock``.
    """
    global _all_epoch
    if source_name is None:
        _all_epoch = next(_epoch_counter)
        _dirs.clear()
    else:
        _epochs[source_name] = next(_epoch_counter)
        _dirs.pop(source_name, None)
    dropped = False
    for cache in _env_caches:
        for key in [k for k in list(cache) if source_name in (None, _key_source(k))]:
            cache.pop(key, None)
            dropped = True
    return dropped


def _evict_other_dir_locked(source_name: str, data_dir: Path) -> Path | None:
    """Evict the source if its entries stem from another directory; return that one.

    Returns ``None`` if there was nothing to evict. The caller holds
    ``_epoch_lock`` and warns about a returned directory.
    """
    recorded = _dirs.get(source_name)
    if recorded is None or recorded == data_dir:
        return None
    return recorded if _clear_locked(source_name) else None


def _warn_dir_changed(source_name: str, previous: Path, current: Path) -> None:
    warnings.warn(
        f"Source '{source_name}' is now read from {current}, but cached results were "
        f"computed from {previous}; they were discarded.",
        stacklevel=4,
    )


def cache_get(
    cache: MutableMapping[Any, tuple[CacheToken, _T]], key: Any, env: SourceEnv
) -> _T | None:
    """Return the value for *key* if its token matches *env*, else ``None``.

    Warn and evict all entries for the source if its cache belongs to a
    different data directory.
    """
    name, data_dir = env.config.name, cache_token(env)[0]
    with _epoch_lock:
        previous = _evict_other_dir_locked(name, data_dir)
    if previous is not None:
        _warn_dir_changed(name, previous, data_dir)
    entry = cache.get(key)
    if entry is None:
        return None
    token, value = entry
    return value if token == cache_token(env) else None


def cache_put(
    cache: MutableMapping[Any, tuple[CacheToken, _T]], key: Any, token: CacheToken, value: _T
) -> None:
    """Cache *value* under *key*, tagged with *token* (see :func:`cache_token`).

    Skip the fill if the source was cleared since the token was taken. If the
    source's entries stem from another data directory, warn, evict them and
    skip the fill.
    """
    name, data_dir = _key_source(key), token[0]
    with _epoch_lock:
        if token[1:] != (_epochs.get(name, 0), _all_epoch):
            return  # outdated fill: must neither be stored nor evict newer entries
        previous = _evict_other_dir_locked(name, data_dir)
        if previous is None:
            _dirs[name] = data_dir
            cache[key] = (token, value)
    if previous is not None:
        _warn_dir_changed(name, previous, data_dir)


def clear_env_caches(source_name: str | None = None) -> None:
    """Drop registered cache entries: those of *source_name*, or all of them.

    Values still being computed are not stored afterwards (their token is
    outdated).
    """
    with _epoch_lock:
        _clear_locked(source_name)


# ---------------------------------------------------------------------------
# Global registry
# ---------------------------------------------------------------------------

_registry: dict[str, SourceEnv] = {}


def attach_src(
    source: str | SourceConfig,
    data_dir: str | os.PathLike[str] | None = None,
) -> SourceEnv:
    """Attach a source version: create its :class:`SourceEnv` and register it by name.

    One version of a source is attached at a time. Attaching another version
    of an attached source replaces it, after the new folder has passed its
    checks.

    Args:
        source: Source key or configuration: ``"miiv@2.2"``, or ``"miiv"`` for
            the latest imported version (see *Versions* in the data guide).
        data_dir: Base data directory (str or path), holding one folder per
            source and in it one per version (``<data_dir>/miiv/v3_1/``).
            ``None``: ``$PRICU_DATA_PATH``, else ``~/.local/share/pricu``
            (macOS: ``~/Library/Application Support/pricu``).

    Returns:
        The source environment.

    Raises:
        FileNotFoundError: If there is no configuration for *source*.
        SourceVersionError: If the version is not imported, its folder is not
            marked, or its imported files changed since the import.
    """
    from pricu.data.fingerprint import attach_check

    data_dir = as_path(data_dir)
    resolved = resolve_src_dir(source, data_dir, "attach")
    src_cfg, src_dir = resolved.cfg, resolved.src_dir
    if src_cfg.version is not None and resolved.state != "complete":
        raise SourceVersionError(
            f"{src_cfg.key} is not imported in {src_dir} (state: {resolved.state}): "
            f"{next_step(src_cfg.key, resolved.state, data_dir)}"
        )
    marker = read_marker(src_dir, src_cfg)
    if marker is not None:
        # A versionless folder may hold only some of its tables, so its state does
        # not gate attaching. Its recorded tables are still checked below.
        if src_cfg.version is not None and marker["state"] != "complete":
            raise SourceVersionError(
                f"The import of {src_dir} is incomplete (state: {marker['state']}); "
                f"run pricu.import_src again"
            )
        attach_check(src_cfg, src_dir, marker)

    env = SourceEnv(src_cfg, data_dir, src_dir=src_dir, marker=marker)
    previous = _registry.get(src_cfg.name)
    clear_env_caches(src_cfg.name)
    _registry[src_cfg.name] = env
    if previous is not None and previous.config.key != src_cfg.key:
        logger.info("Attached %s in place of %s", src_cfg.key, previous.config.key)
    return env


def detach_src(source_name: str) -> None:
    """Unregister an attached source.

    Args:
        source_name: Source name, or a key ``name@version`` that must match
            the attached version.

    Raises:
        KeyError: If the source is not attached, or another version is.
    """
    key = source_name
    source_name, version = parse_src_key(key)
    if source_name not in _registry:
        raise KeyError(
            f"Source '{source_name}' is not attached. Attached: {list(_registry.keys())}"
        )
    env = _registry[source_name]
    if version is not None and env.config.version != version:
        raise KeyError(f"{key} is not attached; {env.config.key} is")
    del _registry[source_name]
    clear_env_caches(source_name)


def invalidate_src(source_name: str, src_dir: str | os.PathLike[str]) -> None:
    """Drop what was loaded or derived from a source's tables, after they were rewritten.

    Clears every environment of the source that reads *src_dir* (attached or
    not, as long as it is referenced), and the caches derived from the tables.
    """
    target = Path(src_dir).resolve()
    try:
        for env in list(_envs):
            if env.config.name == source_name and env.src_dir.resolve() == target:
                env.clear_cache()
    finally:
        clear_env_caches(source_name)


def attached_srcs() -> dict[str, SourceEnv]:
    """Return the attached sources by name."""
    return dict(_registry)


def get_src(source_name: str) -> SourceEnv:
    """Return an attached source.

    Args:
        source_name: Source name, or a key ``name@version`` that must match
            the attached version.

    Raises:
        KeyError: If the source is not attached, or another version is.
    """
    name, version = parse_src_key(source_name)
    if name not in _registry:
        raise KeyError(f"Source '{name}' is not attached. Attached: {list(_registry.keys())}")
    env = _registry[name]
    if version is not None and env.config.version != version:
        raise KeyError(f"{source_name} is not attached; {env.config.key} is")
    return env
