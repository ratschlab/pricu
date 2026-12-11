"""Treatment-indicator concept callbacks (boolean OR patterns)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _drop_sub_cols
from pricu.data.callbacks.concept_callbacks._common import collect_dots

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable


def _boolean_or_callback(
    callback_name: str,
    concept_names: list[str],
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Generic boolean-OR indicator: merge sub-concepts, then any() per row.

    Uses three-valued logic, like R's ``any()``: TRUE if any sub-concept is
    TRUE, FALSE if all are FALSE, and missing otherwise (no TRUE and at least
    one missing value), so an unknown row is not reported as a negative.
    """
    res = collect_dots(concept_names, sub_tables, merge=True)

    present_cols = [c for c in concept_names if c in res.columns]
    if not present_cols:
        raise ValueError(f"No sub-concept columns found for {callback_name}")

    # any_horizontal follows Kleene logic, which matches R's any() with NA.
    any_expr = pl.any_horizontal(*[pl.col(c).cast(pl.Boolean) for c in present_cols]).alias(
        callback_name
    )

    result = res.with_columns(any_expr)
    return _drop_sub_cols(result, present_cols)


def anti_coag_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Anticoagulant indicator."""
    cnc = ["hep_ind", "oth_anti_coag_ind"]
    return _boolean_or_callback("anti_coag_ind", cnc, sub_tables, interval=interval)


def sed_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Sedation indicator."""
    cnc = ["benzdia_ind", "prop_ind", "oth_sed_ind"]
    return _boolean_or_callback("sed_ind", cnc, sub_tables, interval=interval)


def pain_killer_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Pain killer indicator."""
    cnc = ["op_pain_ind", "nonop_pain_ind"]
    return _boolean_or_callback("pain_killer_ind", cnc, sub_tables, interval=interval)


def diur_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Diuretic indicator."""
    cnc = ["loop_diur_ind", "oth_diur_ind"]
    return _boolean_or_callback("diur_ind", cnc, sub_tables, interval=interval)


def blood_prod_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Blood product indicator."""
    cnc = ["inf_rbc_ind", "ffp_ind", "plat_ind", "inf_alb_ind"]
    return _boolean_or_callback("blood_prod_ind", cnc, sub_tables, interval=interval)
