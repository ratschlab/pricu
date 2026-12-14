"""Callback system for concept loading."""

from pricu.data.callbacks.eicu import *  # noqa: F401, F403
from pricu.data.callbacks.general import *  # noqa: F401, F403
from pricu.data.callbacks.miiv import *  # noqa: F401, F403
from pricu.data.callbacks.mimic import *  # noqa: F401, F403
from pricu.data.callbacks.registry import (
    _NAMESPACE,
    _OP_MAP,
    _r_c,
    parse_callback,
)

__all__ = [  # noqa: F405
    "parse_callback",
    "_NAMESPACE",
]
