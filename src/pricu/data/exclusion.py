"""Cohort exclusion primitives: per-stay summaries, gap detection, attrition.

Reusable building blocks for cohort filtering on top of the windowing/grid
machinery in :mod:`pricu.data.cohort`. They mirror the exclusion steps of
R cohort builders on top of ricu (e.g. YAIB): :func:`count_obs_per_stay`,
:func:`max_gap_per_stay` and :func:`apply_exclusions`. Clinical thresholds
are left to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import polars as pl

from pricu.core.tables import IdTable, TsTable
from pricu.data.cohort import _coerce_join_id


def count_obs_per_stay(data: TsTable, *, count_var: str = "count") -> IdTable:
    """Count the rows of each stay, as R's ``summary_step(x, "count")``.

    On a merged sparse time series (not a grid) this is the number of time
    steps with an observation.

    Args:
        data: Time series, one row per stay and time step.
        count_var: Name of the count column.

    Returns:
        An :class:`~pricu.IdTable` ``[<id>, count_var]``. Stays without rows
        are absent (count 0).
    """
    id_var = data.id_vars[0]
    out = data.df.group_by(id_var, maintain_order=True).agg(pl.len().alias(count_var))
    return IdTable(out, id_vars=[id_var], validate=False, _finalize=False)


def max_gap_per_stay(
    data: TsTable,
    windows: IdTable,
    *,
    interval: timedelta,
    start_var: str = "start",
    end_var: str = "end",
    gap_var: str = "max_gap",
) -> IdTable:
    """Return the longest run of empty time steps in each stay's window.

    Same result as R's ``longest_rle(n_obs_per_row(map_to_grid(x)) > 0, FALSE)``,
    but computed from the observed time steps and the window edges, without
    building the grid. A step is empty if all data columns are null; a stay
    without observations in its window gets the window's number of steps.

    Args:
        data: Time series.
        windows: Windows, as from :func:`~pricu.stay_windows`.
        interval: Time step of *data* and the windows.
        start_var: Start column.
        end_var: End column.
        gap_var: Name of the gap column.

    Returns:
        An :class:`~pricu.IdTable` ``[<id>, gap_var]`` (in time steps), one row
        per stay in *windows*.
    """
    id_var = windows.id_vars[0]
    idx = data.index_var
    interval_us = int(interval.total_seconds() * 1_000_000)

    # Occupied = rows with any non-null data var (R's `n_obs_per_row > 0`).
    data_vars = data.data_vars()
    occ_df = data.df
    if data_vars:
        occ_df = occ_df.filter(pl.any_horizontal([pl.col(c).is_not_null() for c in data_vars]))
    occ_df = occ_df.select([id_var, idx])

    win_df = windows.df.select([id_var, start_var, end_var])

    # Align the id dtype before any join (see _coerce_join_id).
    occ_df, win_df = _coerce_join_id(occ_df, win_df, id_var)

    # Per-stay last cell index C (and the full-cohort row set, so stays with no
    # occupied cells still get a row).
    full = win_df.with_columns(
        ((pl.col(end_var) - pl.col(start_var)).dt.total_microseconds() // interval_us).alias(
            "__C__"
        )
    ).select([id_var, "__C__"])

    # Occupied cell indices, clipped to the window and deduped (one cell/step).
    occ = (
        occ_df.join(win_df, on=id_var, how="inner")
        .filter((pl.col(idx) >= pl.col(start_var)) & (pl.col(idx) <= pl.col(end_var)))
        .with_columns(
            ((pl.col(idx) - pl.col(start_var)).dt.total_microseconds() // interval_us).alias(
                "__cell__"
            )
        )
        .select([id_var, "__cell__"])
        .unique()
        .sort([id_var, "__cell__"])
    )

    per = occ.group_by(id_var, maintain_order=True).agg(
        pl.col("__cell__").min().alias("__first__"),
        pl.col("__cell__").max().alias("__last__"),
        # interior empty-run = max(consecutive diff - 1); null when <2 occupied.
        (pl.col("__cell__").diff().drop_nulls() - 1).max().alias("__interior__"),
    )

    out = (
        full.join(per, on=id_var, how="left")
        .with_columns(
            pl.when(pl.col("__first__").is_null())
            .then(pl.col("__C__") + 1)  # no observations → every cell empty
            .otherwise(
                pl.max_horizontal(
                    pl.col("__first__"),  # leading
                    pl.col("__C__") - pl.col("__last__"),  # trailing
                    pl.col("__interior__").fill_null(0),  # interior (0 if single obs)
                )
            )
            .alias(gap_var)
        )
        .select([id_var, gap_var])
    )
    return IdTable(out, id_vars=[id_var], validate=False, _finalize=False)


@dataclass(frozen=True)
class Exclusion:
    """A named exclusion step for :func:`apply_exclusions`.

    Attributes:
        name: Step name, the ``step`` column of the attrition table.
        ids: The stays to exclude: a DataFrame with the cohort's id column.
            Duplicates and ids outside the cohort are allowed.
    """

    name: str
    ids: pl.DataFrame


def apply_exclusions(
    windows: IdTable,
    exclusions: list[Exclusion],
) -> tuple[IdTable, pl.DataFrame]:
    """Apply exclusion steps in order and count the attrition, as R's ``exclude``.

    Args:
        windows: The cohort; its first id column is the key.
        exclusions: The steps, applied in order.

    Returns:
        ``(included, attrition)``: an :class:`~pricu.IdTable` of the remaining
        ids, and a DataFrame with one row per step: ``step``, ``incl_n``
        (stays left after it), ``excl_n_total`` (unique ids in the step that
        are valid ids of the cohort's id type, in the cohort or not) and
        ``excl_n`` (stays it removed).
    """
    id_var = windows.id_vars[0]
    survivors = windows.df.select(id_var).unique()
    id_dtype = survivors.schema[id_var]

    rows: list[dict[str, object]] = []
    for ex in exclusions:
        # Cast first, then deduplicate: distinct spellings can collapse on the
        # cast. Ids that cannot be cast become null; they can never match a
        # stay, so they are dropped and do not count towards ``excl_n_total``.
        excl = ex.ids.select(pl.col(id_var).cast(id_dtype, strict=False)).drop_nulls().unique()
        excl_n_total = excl.height
        new_removed = survivors.join(excl, on=id_var, how="semi").height
        survivors = survivors.join(excl, on=id_var, how="anti")
        rows.append(
            {
                "step": ex.name,
                "incl_n": survivors.height,
                "excl_n_total": excl_n_total,
                "excl_n": new_removed,
            }
        )

    attrition = pl.DataFrame(
        rows,
        schema={"step": pl.Utf8, "incl_n": pl.Int64, "excl_n_total": pl.Int64, "excl_n": pl.Int64},
        orient="row",
    )
    included = IdTable(survivors, id_vars=[id_var], validate=False, _finalize=False)
    return included, attrition
