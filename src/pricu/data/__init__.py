"""Data loading, import, and environment management."""

from pricu.core.tables import BinMode

from .adapters import SourceAdapter, get_adapter
from .cohort import clip_max_len, clip_to_windows, expand_to_grid, extract_ts, stay_windows
from .concepts import load_concept, load_concepts
from .env import SourceEnv, SourceTable, attach_src, attached_srcs, detach_src, get_src
from .importer import import_src, import_table

__all__ = [
    "BinMode",
    "SourceAdapter",
    "SourceEnv",
    "SourceTable",
    "attach_src",
    "attached_srcs",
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
    "stay_windows",
]
