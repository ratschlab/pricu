"""Helpers shared by several concept-callback topic modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload

import polars as pl

from pricu.core.merge import _merge_tables

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable, WinTable


@overload
def collect_dots(
    concept_names: list[str],
    sub_tables: dict[str, IdTable | TsTable],
    *,
    merge: Literal[True],
) -> TsTable | IdTable: ...


@overload
def collect_dots(
    concept_names: list[str],
    sub_tables: dict[str, IdTable | TsTable],
    *,
    merge: Literal[False] = ...,
) -> dict[str, IdTable | TsTable] | TsTable | IdTable: ...


def collect_dots(
    concept_names: list[str],
    sub_tables: dict[str, IdTable | TsTable],
    *,
    merge: bool = False,
) -> dict[str, IdTable | TsTable] | TsTable | IdTable:
    """Validate sub-concept tables and optionally merge them.

    Port of R's ``collect_dots()``.

    Args:
        concept_names: Expected sub-concept names.
        sub_tables: Dict mapping sub-concept name → loaded table.
        merge: If ``True``, full-outer-join all tables on meta_vars.
            If ``False``, return the dict of tables (or single table for
            single-concept case).

    Returns:
        If *merge* is ``True``: A single merged table.
        If *merge* is ``False`` and single concept: the single table.
        If *merge* is ``False`` and multiple: dict of tables.
    """

    # Single concept → return its table directly (R does this)
    if len(concept_names) == 1:
        name = concept_names[0]
        if name not in sub_tables:
            raise ValueError(f"Expected sub-concept '{name}' not found in loaded tables")
        return sub_tables[name]

    # Validate all expected sub-concepts are present
    missing = set(concept_names) - set(sub_tables.keys())
    if missing:
        raise ValueError(f"Missing sub-concepts: {missing}")

    # Order tables to match concept_names order
    ordered = {name: sub_tables[name] for name in concept_names}

    if not merge:
        return ordered

    # Full outer join all tables on meta_vars
    return _merge_tables(list(ordered.values()))


def _is_true(expr: pl.Expr) -> pl.Expr:
    """NA-safe True test, as R's ``is_true``: False for NA/False.

    A logical input aggregated by ``sum`` is a count, which is true unless it is 0.
    """
    return expr.cast(pl.Boolean).fill_null(False)


def _carry_units(
    df: pl.DataFrame,
    *sources: IdTable | TsTable | WinTable | None,
) -> dict[str, str] | None:
    """Collect the units of *sources* for the columns present in *df*.

    Direct table construction would otherwise drop the ``units`` metadata. This
    mirrors the units handling in ``_rebuild`` and ``_reconstruct``. Returns
    ``None`` when no unit applies.
    """
    merged: dict[str, str] = {}
    for src in sources:
        if src is None:
            continue
        units = src.units
        if units:
            merged.update(units)
    cols = set(df.columns)
    return {k: v for k, v in merged.items() if k in cols} or None
