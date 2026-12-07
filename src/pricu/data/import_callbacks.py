"""Import-time table callbacks for data transformation during CSV → Parquet import.

Table callbacks transform DataFrames after CSV reading but before Parquet writing.
They are declared in source JSON configs via the ``callback`` field on table configs.
No source shipped with pricu uses one; ``TABLE_CALLBACKS`` is the registry.
"""

from __future__ import annotations

from collections.abc import Callable

import polars as pl

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


TABLE_CALLBACKS: dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {}
