"""Load and parse ICU data source configurations from JSON files."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from .models import ConceptConfig, SourceConfig


def _default_config_dir() -> Path:
    """Resolve the bundled config directory via importlib.resources."""
    return Path(str(resources.files("pricu.config") / "data_sources"))


def _read_json(path: Path) -> Any:
    """Read and parse a JSON file."""
    with open(path) as f:
        return json.load(f)


def load_src_cfg(source_name: str, config_dir: Path | None = None) -> SourceConfig:
    """Load the configuration of a source.

    Args:
        source_name: Source name, e.g. ``"mimic_demo"``.
        config_dir: Directory of ``<source>.json`` files. ``None``: the
            bundled configurations.

    Returns:
        The source configuration.

    Raises:
        FileNotFoundError: If there is no configuration for the source.
        ValueError: If the JSON structure is invalid.
    """
    config_dir = config_dir or _default_config_dir()
    path = config_dir / f"{source_name}.json"

    if not path.exists():
        available = list_available_sources(config_dir)
        raise FileNotFoundError(f"No config file for '{source_name}'. Available: {available}")

    raw = _read_json(path)

    # JSON files are wrapped in a single-element array
    if isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError(f"Expected single-element array in {path}, got {len(raw)} elements")
        raw = raw[0]

    return SourceConfig.model_validate(raw)


def load_all_src_cfgs(config_dir: Path | None = None) -> dict[str, SourceConfig]:
    """Load the configurations of all sources.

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
            raise ValueError(f"Source config {name}.json declares name '{cfg.name}'")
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

    return sorted(p.stem for p in config_dir.glob("*.json"))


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
            concept_spec["name"] = concept_name
            concepts[concept_name] = ConceptConfig.model_validate(concept_spec)

    # Only cache when using default directory
    if config_dir == _default_concept_dict_dir():
        _concept_dict_cache = concepts

    return concepts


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
