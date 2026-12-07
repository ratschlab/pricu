"""
pricu: Python interface to intensive care data

A Python port of ricu for harmonizing and analyzing ICU data across multiple databases.
"""

# The single source of the package version: pyproject.toml reads it at build time
# ([tool.setuptools.dynamic]), so the wheel metadata always matches this value.
__version__ = "0.1.0"

# First import: caps the Polars thread pool before anything uses it (respects a
# user-set POLARS_MAX_THREADS); see pricu._threads.
from . import _threads  # noqa: F401  (import side effect)

# Core exports
from ._log import setup_logging
from .config.loader import load_concept_cfg, load_concept_dict
from .core.tables import BinMode, IdTable, TsTable, WinTable
from .data.cohort import clip_max_len, clip_to_windows, expand_to_grid, extract_ts, stay_windows
from .data.concepts import load_concept, load_concepts
from .data.download import DownloadError, DownloadWarning, download_src
from .data.env import SourceEnv, SourceTable, attach_src, attached_srcs, detach_src, get_src
from .data.exclusion import (
    Exclusion,
    apply_exclusions,
    count_obs_per_stay,
    max_gap_per_stay,
)
from .data.importer import import_src, import_table
from .data.meds import MedsExportReport, MedsValidationReport, export_meds, validate_meds

# Future exports
# from .clinical.scores import calculate_sofa, calculate_saps2

__all__ = [
    "__version__",
    "BinMode",
    "IdTable",
    "TsTable",
    "WinTable",
    "DownloadError",
    "DownloadWarning",
    "SourceEnv",
    "SourceTable",
    "Exclusion",
    "MedsExportReport",
    "MedsValidationReport",
    "apply_exclusions",
    "attach_src",
    "attached_srcs",
    "clip_max_len",
    "clip_to_windows",
    "count_obs_per_stay",
    "detach_src",
    "download_src",
    "expand_to_grid",
    "export_meds",
    "extract_ts",
    "get_src",
    "import_src",
    "import_table",
    "load_concept",
    "load_concept_cfg",
    "load_concept_dict",
    "load_concepts",
    "max_gap_per_stay",
    "setup_logging",
    "stay_windows",
    "validate_meds",
]
