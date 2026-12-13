"""Data loading, import, and environment management."""

from pricu.core.tables import BinMode

from .adapters import SourceAdapter, get_adapter
from .cohort import clip_max_len, clip_to_windows, expand_to_grid, extract_ts, stay_windows
from .concepts import load_concept, load_concepts
from .env import SourceEnv, SourceTable, attach_src, attached_srcs, detach_src, get_src
from .fingerprint import SourceCheck, check_src_fingerprint, mark_src_dir
from .importer import import_src, import_table

__all__ = [
    "BinMode",
    "SourceAdapter",
    "SourceCheck",
    "SourceEnv",
    "SourceTable",
    "attach_src",
    "attached_srcs",
    "check_src_fingerprint",
    "clip_max_len",
    "clip_to_windows",
    "detach_src",
    "expand_to_grid",
    "extract_ts",
    "get_adapter",
    "get_src",
    "import_src",
    "import_table",
    "load_concept",
    "load_concepts",
    "mark_src_dir",
    "stay_windows",
]
