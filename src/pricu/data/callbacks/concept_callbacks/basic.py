"""Basic concept callbacks: imputation, BMI and year correction."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _drop_sub_cols, _rebuild
from pricu.data.callbacks.concept_callbacks._common import collect_dots

if TYPE_CHECKING:
    from collections.abc import Callable

    from pricu.core.tables import IdTable, TsTable


def map_imputation(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """MAP = coalesce(map_raw, (SBP + 2*DBP) / 3), in time steps that have one."""
    cnc = ["sbp", "dbp", "map_raw"]
    # R expects sub-concepts in this order: map_raw, sbp, dbp
    # but sub_tables is keyed by concept name — collect_dots handles ordering
    res = collect_dots(cnc, sub_tables, merge=True)

    result = res.with_columns(
        pl.coalesce(
            pl.col("map_raw"),
            (pl.col("sbp") + 2 * pl.col("dbp")) / 3,
        ).alias("map")
    ).filter(pl.col("map").is_not_null())
    return _drop_sub_cols(result, cnc)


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


def miiv_year_correction_callback(in_var: str, out_var: str) -> Callable[..., TsTable | IdTable]:
    """Factory for MIIV year correction.

    MIMIC-IV gives age and year for the patient's anchor year. The years between the
    anchor year and the admission are added, both in the patient's shifted dates.

    Returns a callback function that:
    1. Merges _admityear, _anchoryear, in_var
    2. Computes shift = year(_admityear) - _anchoryear
    3. Returns out_var = in_var + shift
    """

    def _callback(
        sub_tables: dict[str, IdTable | TsTable],
        *,
        interval: timedelta | None = None,
    ) -> TsTable | IdTable:
        cnc = ["_admityear", "_anchoryear", in_var]
        res = collect_dots(cnc, sub_tables, merge=True)

        # Compute shift: year of admittime - anchoryear
        # _admityear is a Datetime/Date column in MIIV, _anchoryear is integer
        df = res.df

        # Extract year from _admityear (which may be Date, Datetime, or Int)
        admit_col = df.get_column("_admityear")
        if admit_col.dtype == pl.Date:
            year_expr = pl.col("_admityear").dt.year()
        elif admit_col.dtype in (
            pl.Datetime,
            pl.Datetime("us"),
            pl.Datetime("ns"),
            pl.Datetime("ms"),
        ):
            year_expr = pl.col("_admityear").dt.year()
        elif admit_col.dtype in (pl.Int64, pl.Int32, pl.Float64):
            year_expr = pl.col("_admityear").cast(pl.Int64)
        else:
            year_expr = pl.col("_admityear").cast(pl.Int64)

        shift_expr = (year_expr - pl.col("_anchoryear")).fill_null(0).alias("__shift__")

        new_df = df.with_columns(shift_expr)
        new_df = new_df.with_columns((pl.col(in_var) + pl.col("__shift__")).alias(out_var))

        # Drop intermediate columns
        drop_cols = [c for c in cnc + ["__shift__"] if c in new_df.columns]
        new_df = new_df.drop(drop_cols)

        return _rebuild(res, new_df)

    return _callback
