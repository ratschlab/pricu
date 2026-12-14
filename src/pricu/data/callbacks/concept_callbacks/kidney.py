"""Kidney concept callbacks: urine output."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _drop_sub_cols
from pricu.data.callbacks.concept_callbacks._common import collect_dots

if TYPE_CHECKING:
    from pricu.core.tables import IdTable, TsTable


def rel_urine_rate(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """Relative urine rate = urine_rate / weight."""
    cnc = ["urine_rate", "weight"]
    res = collect_dots(cnc, sub_tables, merge=True)

    result = res.with_columns((pl.col("urine_rate") / pl.col("weight")).alias("rel_urine_rate"))
    return _drop_sub_cols(result, cnc)


def urine24(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    min_win: timedelta = timedelta(hours=12),
) -> TsTable | IdTable | pl.DataFrame:
    """Sum urine output over a sliding 24-hour window on each stay's time grid.

    The grid spans the first through last observation. An empty ``TsTable``
    returns an empty ``Float64`` ``urine24`` column with the input metadata.
    For non-time-series input, rename the column.

    Uses Polars windows for R's ``slide()`` in ``callback-cncpt.R``.
    """
    from pricu.core.tables import TsTable
    from pricu.core.ts_utils import _temporary_column_names

    res = collect_dots(["urine"], sub_tables, merge=True)

    if not isinstance(res, TsTable):
        # Non-time-series: just rename
        return res.rename({"urine": "urine24"})

    ival = res.interval
    id_vars = res.id_vars
    idx_var = res.index_var

    if len(res) == 0:
        return TsTable(
            res.df.drop("urine").with_columns(pl.lit(None, dtype=pl.Float64).alias("urine24")),
            id_vars=id_vars,
            index_var=idx_var,
            interval=ival,
            bin_mode=res.bin_mode,
            validate=False,
        )

    min_steps = int(-(-min_win.total_seconds() // ival.total_seconds()))  # ceiling division
    step_factor = timedelta(hours=24).total_seconds() / ival.total_seconds()

    # Fill gaps per stay: one grid row per interval step from the first to the
    # last observation. ricu 0.6.3 passes collapse()'s duration to fill_gaps()
    # as the absolute grid end by mistake. This port does not copy that.
    ival_us = ival // timedelta(microseconds=1)
    t_us = pl.col(idx_var).dt.total_microseconds()
    (
        lo_col,
        hi_col,
        n_col,
        k_col,
        pos_col,
        block_col,
        head_col,
        tail_col,
        total_col,
        win_len_col,
    ) = _temporary_column_names(
        res.df.columns,
        "__lo__",
        "__hi__",
        "__n__",
        "__k__",
        "__pos__",
        "__blk__",
        "__head__",
        "__tail__",
        "__total__",
        "__win_len__",
    )
    bounds = (
        res.df.group_by(id_vars, maintain_order=True)
        .agg(t_us.min().alias(lo_col), t_us.max().alias(hi_col))
        .with_columns(((pl.col(hi_col) - pl.col(lo_col)) // ival_us + 1).alias(n_col))
    )

    # Left-join onto the grid to retain every grid step and discard off-grid observations.
    grid = (
        bounds.with_columns(pl.int_ranges(0, pl.col(n_col)).alias(k_col))
        .explode(k_col)
        .select(
            id_vars
            + [(pl.col(lo_col) + pl.col(k_col) * ival_us).cast(pl.Duration("us")).alias(idx_var)]
        )
    )
    filled_df = grid.join(res.df, on=id_vars + [idx_var], how="left").sort(
        id_vars + [idx_var], maintain_order=True
    )

    # R's slide(before=24h, after=0) covers the closed interval [t-24h, t].
    # Both endpoints count, hence the extra step.
    window_steps = int(timedelta(hours=24).total_seconds() / ival.total_seconds()) + 1

    # Use the last window_steps grid rows, or the available rows at the stay
    # start. Nulls occupy grid steps and add nothing to the sum.
    #
    # Use sequential partial sums in blocks of window_steps rows (van Herk).
    # A window combines a block tail and a block head without subtraction.
    # Earlier values leave no rounding residue, and all-zero windows sum to
    # exactly zero. For non-negative inputs, this matches a sequential window
    # sum up to floating-point rounding.
    wsteps = window_steps
    pos = pl.int_range(pl.len()).over(id_vars)  # row number within the patient
    block_keys = [*id_vars, block_col]
    urine = pl.col("urine").cast(pl.Float64).fill_null(0.0)
    win_start = pl.col(pos_col) - (wsteps - 1)
    result_df = (
        filled_df.with_columns(pos.alias(pos_col))
        .with_columns((pl.col(pos_col) // wsteps).alias(block_col))
        .with_columns(
            urine.cum_sum().over(block_keys).alias(head_col),
            urine.cum_sum(reverse=True).over(block_keys).alias(tail_col),
        )
        .with_columns(
            # window starts a block (or is cut off by the stay start): head only;
            # otherwise tail of the previous block (row i - wsteps + 1) + head
            pl.when((win_start <= 0) | (win_start % wsteps == 0))
            .then(pl.col(head_col))
            .otherwise(pl.col(tail_col).shift(wsteps - 1) + pl.col(head_col))
            .alias(total_col),
            pl.min_horizontal(pl.col(pos_col) + 1, pl.lit(wsteps)).alias(win_len_col),
        )
        .with_columns(
            pl.when(pl.col(win_len_col) < min_steps)
            .then(None)
            .otherwise(pl.col(total_col) * step_factor / pl.col(win_len_col))
            .cast(pl.Float64)
            .alias("urine24")
        )
        .drop("urine", pos_col, block_col, head_col, tail_col, total_col, win_len_col)
    )

    return TsTable(
        result_df,
        id_vars=id_vars,
        index_var=idx_var,
        interval=ival,
        bin_mode=res.bin_mode,
        validate=False,
    )
