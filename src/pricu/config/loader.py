"""Load and parse ICU data source configurations from JSON files."""

from __future__ import annotations

import copy
import json
import re
from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from .models import (
    ColumnConfig,
    ConceptConfig,
    IdLevelConfig,
    PartitionConfig,
    SourceConfig,
    TableConfig,
    TableDefaults,
)


def _default_config_dir() -> Path:
    """Resolve the bundled config directory via importlib.resources."""
    return Path(str(resources.files("pricu.config") / "data_sources"))


def _read_json(path: Path) -> Any:
    """Read and parse a JSON file."""
    with open(path) as f:
        return json.load(f)


# Dot-separated integers without leading zeros give each version one spelling
# and allow numeric tuple ordering.
_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*))*")
_TOKEN_RE = re.compile(r"v((0|[1-9][0-9]*)(_(0|[1-9][0-9]*))*)")


class SourceVersionError(ValueError):
    """A source key, version or data folder does not match a supported version."""


class SourceVersionWarning(UserWarning):
    """A caveat about selecting or accepting a source version."""


def is_version(text: str) -> bool:
    """Whether *text* is a version such as ``"3.1"`` (no leading zeros)."""
    return _VERSION_RE.fullmatch(text) is not None


def version_tuple(version: str) -> tuple[int, ...]:
    """The version as integers, for ordering (``"3.10"`` after ``"3.9"``)."""
    if not is_version(version):
        raise SourceVersionError(f"Malformed version {version!r}: expected e.g. '3.1'")
    return tuple(int(part) for part in version.split("."))


def version_token(version: str) -> str:
    """The version as it appears in file and folder names: ``"3.1"`` -> ``"v3_1"``."""
    version_tuple(version)
    return "v" + version.replace(".", "_")


def parse_src_key(key: str) -> tuple[str, str | None]:
    """Split a source key ``name@version`` into name and version.

    A plain ``name`` gives ``(name, None)``.

    Raises:
        SourceVersionError: If the key is malformed.
    """
    name, sep, version = key.partition("@")
    if not name or "@" in version or (sep and not is_version(version)):
        raise SourceVersionError(
            f"Malformed source key {key!r}: expected 'name' or 'name@version', e.g. 'miiv@3.1'"
        )
    return name, (version if sep else None)


def src_cfg_path(source_name: str, config_dir: Path | None = None) -> Path:
    """Path of a source's base configuration file.

    A source's configuration is ``<config_dir>/<source>/<source>.json``. A
    custom ``config_dir`` may also hold it as ``<config_dir>/<source>.json``.

    Args:
        source_name: Source name or key, e.g. ``"mimic_demo"`` or ``"miiv@3.1"``.
        config_dir: See :func:`load_src_cfg`.

    Raises:
        FileNotFoundError: If there is no configuration for the source.
        ValueError: If the source has a configuration in both layouts.
    """
    source_name = parse_src_key(source_name)[0]
    config_dir = config_dir or _default_config_dir()
    nested = config_dir / source_name / f"{source_name}.json"
    flat = config_dir / f"{source_name}.json"
    if nested.is_file() and flat.is_file():
        raise ValueError(f"Source '{source_name}' has two configurations: {nested} and {flat}")
    for path in (nested, flat):
        if path.is_file():
            return path
    available = list_available_sources(config_dir)
    raise FileNotFoundError(f"No config file for '{source_name}'. Available: {available}")


def _read_src_json(path: Path) -> dict[str, Any]:
    """A source configuration file: one object, possibly wrapped in a one-element array."""
    raw = _read_json(path)
    if isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError(f"Expected single-element array in {path}, got {len(raw)} elements")
        raw = raw[0]
    if not isinstance(raw, dict):
        raise ValueError(f"Expected an object in {path}, got {type(raw).__name__}")
    return raw


def _overlay_paths(base: Path) -> dict[str, Path]:
    """The version overlays beside a base file in its own folder, by version.

    Raises:
        ValueError: If a JSON file in the folder is neither the base nor an overlay.
    """
    if base.parent.name != base.stem:
        return {}  # flat custom layout: versionless
    overlays: dict[str, Path] = {}
    for path in sorted(base.parent.glob("*.json")):
        if path == base:
            continue
        match = _TOKEN_RE.fullmatch(path.stem)
        if match is None:
            raise ValueError(
                f"{path}: unexpected file; a source folder holds '{base.name}' and "
                "overlays named 'v<version>.json' with '_' for '.', e.g. 'v3_1.json'"
            )
        overlays[match.group(1).replace("_", ".")] = path
    return overlays


def list_src_versions(source_name: str, config_dir: Path | None = None) -> list[str]:
    """List a source's versions from oldest to newest. The newest is the default.

    Args:
        source_name: Source name, e.g. ``"miiv"``.
        config_dir: See :func:`load_src_cfg`.

    Returns:
        The versions, empty for a versionless custom source.
    """
    return sorted(_overlay_paths(src_cfg_path(source_name, config_dir)), key=version_tuple)


def load_src_cfg(source_name: str, config_dir: Path | None = None) -> SourceConfig:
    """Load the configuration of a source, resolved for one version.

    Args:
        source_name: Source key: ``"name"`` (the latest version) or
            ``"name@version"``, e.g. ``"miiv@2.2"``.
        config_dir: Directory with a folder ``<source>/`` holding the base
            ``<source>.json`` and one overlay ``v<version>.json`` per version,
            or with flat ``<source>.json`` files (versionless).
            ``None``: the bundled configurations.

    Returns:
        The source configuration. Its ``version`` is ``None`` for a
        versionless source.

    Raises:
        FileNotFoundError: If there is no configuration for the source.
        SourceVersionError: If the key is malformed or names an unknown version.
        ValueError: If a configuration file is invalid.
    """
    name, version = parse_src_key(source_name)
    path = src_cfg_path(name, config_dir)
    overlays = _overlay_paths(path)
    if not overlays:
        if version is not None:
            raise SourceVersionError(
                f"Source '{name}' has no versions ({path} has no overlay files); "
                f"use the plain name '{name}'"
            )
        # Flat custom configurations are versionless. Any "version" field is file metadata.
        raw = {k: v for k, v in _read_src_json(path).items() if k != "version"}
        return SourceConfig.model_validate(raw)
    resolved = _resolve_versions(path, overlays)
    versions = list(resolved)
    if version is None:
        version = versions[-1]
    if version not in resolved:
        raise SourceVersionError(
            f"Source '{name}' has no version {version!r}. Supported: "
            f"{', '.join(versions)} (default {versions[-1]})"
        )
    return SourceConfig.model_validate(copy.deepcopy(resolved[version]))


def load_all_src_cfgs(config_dir: Path | None = None) -> dict[str, SourceConfig]:
    """Load the configurations of all sources, each at its default version.

    Args:
        config_dir: See :func:`load_src_cfg`.

    Returns:
        Source name to configuration.

    Raises:
        ValueError: If a file declares another source name than its own.
    """
    config_dir = config_dir or _default_config_dir()
    configs = {}

    for name in list_available_sources(config_dir):
        cfg = load_src_cfg(name, config_dir)
        if cfg.name != name:
            path = src_cfg_path(name, config_dir)
            raise ValueError(f"Source config {path.name} declares name '{cfg.name}'")
        configs[name] = cfg

    return configs


def list_available_sources(config_dir: Path | None = None) -> list[str]:
    """List the sources that have a configuration, sorted.

    Args:
        config_dir: See :func:`load_src_cfg`.
    """
    config_dir = config_dir or _default_config_dir()

    if not config_dir.exists():
        return []

    nested = {p.parent.name for p in config_dir.glob("*/*.json") if p.stem == p.parent.name}
    flat = {p.stem for p in config_dir.glob("*.json")}
    return sorted(nested | flat)


# ---------------------------------------------------------------------------
# Version overlays
# ---------------------------------------------------------------------------

# An overlay may use the model's fields as keys at each level. Maps (``tables``, ``cols``,
# ``id_cfg``) may gain new entries. Nested models merge key by key. Every other value
# replaces the base value.
_Schema = tuple[type[BaseModel], dict[str, Any]]
_TABLE_SCHEMA: _Schema = (
    TableConfig,
    {
        "cols": ("map", (ColumnConfig, {})),
        "defaults": (TableDefaults, {}),
        "partitioning": (PartitionConfig, {}),
    },
)
_SOURCE_SCHEMA: _Schema = (
    SourceConfig,
    {
        "id_cfg": ("map", (IdLevelConfig, {})),
        "tables": ("map", _TABLE_SCHEMA),
    },
)
# Set from the folder, the file name or the table's key, never by an overlay.
_RESERVED = {SourceConfig: {"name", "version"}, TableConfig: {"table_name"}}
_MISSING = object()


def _normalize_src(raw: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy a source object and normalize field shapes for merging.

    Wrap strings in lists for ``files``, ``time_vars`` and ``class_prefix``.
    Convert an empty ``defaults`` list to an object.
    """
    out = copy.deepcopy(raw)
    if isinstance(out.get("class_prefix"), str):
        out["class_prefix"] = [out["class_prefix"]]
    tables = out.get("tables")
    if isinstance(tables, dict):
        for tbl in tables.values():
            if not isinstance(tbl, dict):
                continue
            if isinstance(tbl.get("files"), str):
                tbl["files"] = [tbl["files"]]
            if tbl.get("defaults") == []:
                tbl["defaults"] = {}
            defaults = tbl.get("defaults")
            if isinstance(defaults, dict) and isinstance(defaults.get("time_vars"), str):
                defaults["time_vars"] = [defaults["time_vars"]]
    return out


def _check_overlay(
    overlay: dict[str, Any], base: Any, schema: _Schema, where: str, path: Path
) -> None:
    """Check an overlay object against the original base, level by level."""
    model, nested = schema
    reserved = _RESERVED.get(model, set())
    for key, value in overlay.items():
        at = f"{where}.{key}" if where else key
        if key in reserved:
            raise ValueError(f"{path}: '{at}' cannot be set by a version overlay")
        if key not in model.model_fields:
            raise ValueError(f"{path}: '{at}' is not a field of {model.__name__}")
        base_value = base.get(key, _MISSING) if isinstance(base, dict) else _MISSING
        if value is None:
            # Require an explicit null for an unspecified row count on a new table.
            new_count = key == "num_rows" and base is _MISSING
            if base_value is _MISSING and not new_count:
                raise ValueError(f"{path}: '{at}' is null but the base has no such key")
            continue
        kind = nested.get(key)
        if kind is None or not isinstance(value, dict):
            continue
        if kind[0] == "map":
            entry_schema = kind[1]
            for entry, entry_value in value.items():
                entry_at = f"{at}.{entry}"
                entry_base = (
                    base_value.get(entry, _MISSING) if isinstance(base_value, dict) else _MISSING
                )
                if entry_value is None:
                    if entry_base is _MISSING:
                        raise ValueError(
                            f"{path}: '{entry_at}' is null but the base has no such entry"
                        )
                    continue
                if not isinstance(entry_value, dict):
                    raise ValueError(f"{path}: '{entry_at}' must be an object or null")
                _check_overlay(entry_value, entry_base, entry_schema, entry_at, path)
        else:
            _check_overlay(value, base_value, kind, at, path)


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Merge an overlay into a base: objects key by key, ``null`` deletes, else replace."""
    out = dict(base)
    for key, value in overlay.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _check_scalars(overlay: dict[str, Any], path: Path) -> None:
    """Validate version-scoped field types for comparison and hashing."""
    url = overlay.get("url")
    if url is not None and not isinstance(url, str):
        raise ValueError(f"{path}: 'url' must be a string or null, got {type(url).__name__}")
    tables = overlay["tables"] if overlay.get("tables") is not None else {}
    if not isinstance(tables, dict):
        raise ValueError(f"{path}: 'tables' must be an object, got {type(tables).__name__}")
    for name, tbl in tables.items():
        rows = tbl.get("num_rows") if isinstance(tbl, dict) else None
        if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int)):
            raise ValueError(
                f"{path}: 'tables.{name}.num_rows' must be an integer or null, "
                f"got {type(rows).__name__}"
            )


def _check_complete(base: dict[str, Any], overlay: dict[str, Any], path: Path) -> None:
    """Each version states its URL and the row count of every counted table."""
    # Treat null base values as missing.
    if base.get("url") is not None and "url" not in overlay:
        raise ValueError(f"{path}: 'url' missing (the base has one; set it or null)")
    tables = overlay.get("tables") or {}
    for name, tbl in base.get("tables", {}).items():
        over = tables.get(name, _MISSING)
        if over is None or tbl.get("num_rows") is None:
            continue  # deleted, or never counted
        if over is _MISSING or "num_rows" not in over:
            raise ValueError(f"{path}: 'tables.{name}.num_rows' missing (set it or null)")
    for name, over in tables.items():
        if name not in base.get("tables", {}) and "num_rows" not in over:
            raise ValueError(f"{path}: new table 'tables.{name}' needs 'num_rows' (or null)")


def _broken_references(cfg: SourceConfig) -> set[str]:
    """The table and column references of a configuration that name nothing."""
    broken = set()
    for level, id_cfg in cfg.id_cfg.items():
        if id_cfg.table is not None and id_cfg.table not in cfg.tables:
            broken.add(f"id_cfg.{level}.table: unknown table '{id_cfg.table}'")
    for name, tbl in cfg.tables.items():
        d = tbl.defaults
        named = [
            ("id_var", d.id_var),
            ("index_var", d.index_var),
            ("val_var", d.val_var),
            ("unit_var", d.unit_var),
            *(("time_vars", col) for col in d.time_vars),
        ]
        if tbl.partitioning is not None:
            named.append(("partitioning.col", tbl.partitioning.col))
        for role, col in named:
            if col is not None and col not in tbl.cols:
                broken.add(f"tables.{name}.{role}: unknown column '{col}'")
    return broken


def _projection(raw: dict[str, Any]) -> tuple[Any, ...]:
    """The version-scoped values of a source object: URL and row counts, missing included."""
    tables = raw.get("tables", {})
    return (
        raw.get("url"),
        tuple(sorted((t, tbl.get("num_rows")) for t, tbl in tables.items())),
    )


def _resolve_versions(base_path: Path, overlays: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Every version of a source, resolved from its base and overlays and checked.

    Returns:
        The resolved configuration objects by version, oldest first. Callers
        validate a copy, so that no two calls share a configuration.

    Raises:
        ValueError: If an overlay or the base breaks a rule of the layout.
    """
    stamp = tuple(
        (p, p.stat().st_mtime_ns, p.stat().st_size) for p in (base_path, *overlays.values())
    )
    cached = _resolved_cache.get(base_path)
    if cached is not None and cached[0] == stamp:
        return cached[1]

    family = base_path.stem
    if "@" in family:
        raise ValueError(f"{base_path}: a source name must not contain '@'")
    base = _normalize_src(_read_src_json(base_path))
    if base.get("name") != family:
        raise ValueError(f"{base_path}: declares name {base.get('name')!r}, expected '{family}'")
    # The version-scoped fields come from the overlays only.
    stripped = copy.deepcopy(base)
    stripped.pop("url", None)
    for tbl in stripped.get("tables", {}).values():
        if isinstance(tbl, dict):
            tbl.pop("num_rows", None)

    try:
        base_broken = _broken_references(SourceConfig.model_validate(copy.deepcopy(base)))
    except ValidationError as exc:
        raise ValueError(f"{base_path}: invalid configuration: {exc}") from exc
    resolved: dict[str, dict[str, Any]] = {}
    projections: dict[tuple[Any, ...], str] = {}
    for version, path in overlays.items():
        overlay = _read_json(path)
        if not isinstance(overlay, dict):
            raise ValueError(f"{path}: expected an object")
        declared = overlay.get("version")
        if declared != version:
            raise ValueError(
                f"{path}: 'version' is {declared!r}, but the file name says {version!r}"
            )
        overlay = _normalize_src({k: v for k, v in overlay.items() if k != "version"})
        _check_overlay(overlay, base, _SOURCE_SCHEMA, "", path)
        _check_scalars(overlay, path)
        _check_complete(base, overlay, path)
        merged = _merge(stripped, overlay)
        projection = _projection(merged)
        if projection in projections:
            raise ValueError(
                f"{path}: version {version} has the same URL and row counts as "
                f"version {projections[projection]}; versions must differ in them"
            )
        projections[projection] = version
        merged["version"] = version
        try:
            cfg = SourceConfig.model_validate(copy.deepcopy(merged))
        except ValidationError as exc:
            raise ValueError(f"{path}: the resolved configuration is invalid: {exc}") from exc
        # Allow inherited broken references. Reject any introduced by the overlay.
        broken = _broken_references(cfg) - base_broken
        if broken:
            raise ValueError(f"{path}: broken references: {'; '.join(sorted(broken))}")
        resolved[version] = merged

    base_version = projections.get(_projection(base))
    if base_version is None:
        raise ValueError(
            f"{base_path}: its URL and row counts match none of the versions "
            f"{sorted(overlays, key=version_tuple)}; they must equal those of exactly one"
        )
    resolved = {v: resolved[v] for v in sorted(resolved, key=version_tuple)}
    _resolved_cache[base_path] = (stamp, resolved)
    return resolved


# Cache resolved versions by base file until a file in its folder changes.
_resolved_cache: dict[Path, tuple[tuple[Any, ...], dict[str, dict[str, Any]]]] = {}


# Module-level cache for concept dictionary
_concept_dict_cache: dict[str, ConceptConfig] | None = None


def _default_concept_dict_dir() -> Path:
    """Resolve the bundled concept-dict directory via importlib.resources."""
    return Path(str(resources.files("pricu.config") / "concept_dict"))


def load_concept_dict(
    config_dir: Path | None = None,
    *,
    force_reload: bool = False,
) -> dict[str, ConceptConfig]:
    """Load the concept dictionary.

    Args:
        config_dir: Directory of the dictionary's JSON files, one per category.
            ``None``: the bundled dictionary, cached after the first load.
        force_reload: Ignore the cache of the bundled dictionary.

    Returns:
        Concept name to configuration.

    Raises:
        ValueError: If a file is malformed or a concept is defined twice.
    """
    global _concept_dict_cache

    if _concept_dict_cache is not None and not force_reload and config_dir is None:
        return _concept_dict_cache

    config_dir = config_dir or _default_concept_dict_dir()
    concepts: dict[str, ConceptConfig] = {}
    origin: dict[str, Path] = {}

    for path in sorted(config_dir.glob("*.json")):
        raw = _read_json(path)

        if not isinstance(raw, dict):
            raise ValueError(f"Expected top-level dict in {path}, got {type(raw).__name__}")

        for concept_name, concept_spec in raw.items():
            if not isinstance(concept_spec, dict):
                raise ValueError(
                    f"Expected dict for concept '{concept_name}' in {path}, "
                    f"got {type(concept_spec).__name__}"
                )
            # A stale or duplicated file must not silently redefine a concept
            if concept_name in origin:
                raise ValueError(
                    f"Concept '{concept_name}' defined in both "
                    f"{origin[concept_name].name} and {path.name}"
                )
            origin[concept_name] = path
            for key in concept_spec.get("sources") or {}:
                try:
                    parse_src_key(key)
                except SourceVersionError as exc:
                    raise ValueError(f"Concept '{concept_name}' in {path.name}: {exc}") from None
            concept_spec["name"] = concept_name
            concepts[concept_name] = ConceptConfig.model_validate(concept_spec)

    # Only cache when using default directory
    if config_dir == _default_concept_dict_dir():
        _concept_dict_cache = concepts

    return concepts


# Concepts of ricu that have another name here
_RICU_NAMES = {"abx": "abx_ind"}


def load_concept_cfg(
    concept_name: str,
    config_dir: Path | None = None,
) -> ConceptConfig:
    """Load the configuration of a concept.

    Args:
        concept_name: Concept name, e.g. ``"hr"``.
        config_dir: See :func:`load_concept_dict`.

    Returns:
        The concept configuration.

    Raises:
        KeyError: If the concept does not exist.
    """
    concepts = load_concept_dict(config_dir)
    if concept_name not in concepts:
        if _RICU_NAMES.get(concept_name) in concepts:
            raise KeyError(
                f"No concept '{concept_name}'. Use '{_RICU_NAMES[concept_name]}' instead."
            )
        available = list_concepts(config_dir)
        raise KeyError(
            f"No concept '{concept_name}'. Available: {available[:10]}... ({len(available)} total)"
        )
    return concepts[concept_name]


def list_concepts(config_dir: Path | None = None) -> list[str]:
    """List the concepts of the dictionary, sorted.

    Args:
        config_dir: See :func:`load_concept_dict`.
    """
    return sorted(load_concept_dict(config_dir).keys())


def list_concept_categories(config_dir: Path | None = None) -> list[str]:
    """List the concept categories (the stems of the dictionary's JSON files), sorted.

    Args:
        config_dir: See :func:`load_concept_dict`.
    """
    config_dir = config_dir or _default_concept_dict_dir()
    if not config_dir.exists():
        return []
    return sorted(p.stem for p in config_dir.glob("*.json"))
