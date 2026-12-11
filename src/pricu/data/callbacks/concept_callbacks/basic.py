"""Basic concept callbacks: imputation, BMI and year correction."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _drop_sub_cols
from pricu.data.callbacks.concept_callbacks._common import collect_dots

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable


def bmi(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """BMI = weight / (height/100)^2, filtered to [10, 100]."""
    cnc = ["weight", "height"]
    res = collect_dots(cnc, sub_tables, merge=True)

    # Filter bounds [10, 100] and drop nulls
    result = res.with_columns(
        (pl.col("weight") / (pl.col("height") / 100) ** 2).alias("bmi")
    ).filter(pl.col("bmi").is_not_null() & pl.col("bmi").ge(10) & pl.col("bmi").le(100))
    return _drop_sub_cols(result, cnc)
