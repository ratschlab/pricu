"""Python port of ricu for harmonizing and analyzing ICU data across sources."""

# [tool.setuptools.dynamic] reads this value into the wheel metadata at build time.
__version__ = "0.2.0.dev0"

# Set the default POLARS_MAX_THREADS before Polars initializes its thread pool,
# preserving any user override.
from . import _threads  # noqa: F401  (import side effect)

# Core exports
from ._log import setup_logging
from .config.loader import (
    SourceVersionError,
    SourceVersionWarning,
    list_src_versions,
    load_concept_cfg,
    load_concept_dict,
)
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
from .data.fingerprint import SourceCheck, check_src_fingerprint, mark_src_dir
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
    "SourceCheck",
    "SourceEnv",
    "SourceTable",
    "SourceVersionError",
    "SourceVersionWarning",
    "Exclusion",
    "MedsExportReport",
    "MedsValidationReport",
    "apply_exclusions",
    "attach_src",
    "attached_srcs",
    "check_src_fingerprint",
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
    "list_src_versions",
    "load_concept",
    "load_concept_cfg",
    "load_concept_dict",
    "load_concepts",
    "mark_src_dir",
    "max_gap_per_stay",
    "setup_logging",
    "stay_windows",
    "validate_meds",
]
