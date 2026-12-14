"""SIC (Salzburg ICU Database) specific item callbacks."""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from pricu.data.callbacks.general import (
    _add_weight_to_df,
    _expand_df,
    calc_dur,
)


def sic_rate_kg(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    stop_var: str | None = None,
    env: object = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert SIC medication rates to ``mcg/kg/min`` and expand each interval.

    As in R's ``sic_rate_kg()`` in ``callback-itm.R``, convert grams to
    micrograms by multiplying by ``1e6``, divide by patient weight, and update
    the unit. Expand from ``index_var`` to ``stop_var``.
    """
    # unit_var is optional. Without a unit column, every amount is converted from
    # grams, as R does (``val_var * 10^6 / weight``).
    if (
        df is None
        or val_var is None
        or stop_var is None
        or interval is None
        or id_var is None
        or index_var is None
    ):
        return df

    from pricu.core.tables import IdTable

    if isinstance(df, IdTable):
        df = df.df

    # Convert grams to micrograms where the unit is "g", as R's convert_unit() does.
    if unit_var in df.columns:
        is_g = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)^g$")
        df = df.with_columns(
            pl.when(is_g)
            .then(pl.col(val_var).cast(pl.Float64, strict=False) * 1_000_000)
            .otherwise(pl.col(val_var).cast(pl.Float64, strict=False))
            .alias(val_var),
            pl.when(is_g).then(pl.lit("mcg")).otherwise(pl.col(unit_var)).alias(unit_var),
        )
    else:
        df = df.with_columns(
            (pl.col(val_var).cast(pl.Float64, strict=False) * 1_000_000).alias(val_var)
        )

    df = _add_weight_to_df(df, None, env, interval, id_var)
    df = df.with_columns(
        (pl.col(val_var) / pl.col("weight").cast(pl.Float64, strict=False)).alias(val_var)
    )

    if unit_var in df.columns:
        df = df.with_columns((pl.col(unit_var).cast(pl.Utf8) + pl.lit("/kg/min")).alias(unit_var))

    step_us = int(interval.total_seconds() * 1_000_000)
    keep = [id_var, index_var, val_var]
    if unit_var in df.columns:
        keep.append(unit_var)

    df = _expand_df(df, [id_var], index_var, stop_var, step_us, keep)
    df = df.filter(pl.col(val_var).is_not_null())

    return df


def sic_dur(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    stop_var: str | None = None,
    grp_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Compute each infusion's duration as ``max(stop_var) - min(index_var)``.

    SICdb ends a medication row at every rate change and starts a new one,
    without an infusion ID. Within each stay and ``grp_var``, a row whose start
    is at or before the latest end so far belongs to the same infusion. A later
    start opens a new infusion. A missing end counts as the row's start. Times
    are already on the loading grid, so rows that touch on that grid merge, as
    in R, which bins before the item callback.

    This differs from R's ``sic_dur`` in ricu 0.6.3, which passes no grouping
    to ``calc_dur`` and returns one span for the whole stay.
    """
    if df is None or val_var is None or stop_var is None or index_var is None or id_var is None:
        return df

    from pricu.core.tables import IdTable
    from pricu.core.ts_utils import _temporary_column_names

    if isinstance(df, IdTable):
        df = df.df
    keys = [id_var] + ([grp_var] if grp_var else [])
    (inf,) = _temporary_column_names(df.columns, "__infusion__")
    end = pl.coalesce(pl.col(stop_var), pl.col(index_var))
    df = df.sort([*keys, index_var], maintain_order=True).with_columns(end.alias(stop_var))
    df = df.with_columns(
        (pl.col(index_var) > pl.col(stop_var).cum_max().shift(1).over(keys))
        .fill_null(True)
        .alias(inf)
    )
    df = df.with_columns(pl.col(inf).cum_sum().over(keys))
    res = calc_dur(df, val_var, index_var, stop_var, inf, keys, index_var)
    return res.sort([*keys, index_var], maintain_order=True).drop(inf)


def sic_death(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Check whether death occurred less than 72 hours after ICU discharge.

    Rows must be on the case level because the death offsets are per case.
    Compare the raw ``offsetofdeath`` from the ``cases`` table with the
    unshifted ``timeofstay`` in ``val_var``. Both are seconds relative to the
    case's first admission. The loaded ``index_var`` values are already shifted
    and binned, so the raw offset is read from ``cases`` instead. The result
    therefore depends neither on the loading interval nor on the ICU time shift.
    Patient-level admission offsets are not used, since they would shift the
    result for readmissions.

    A death before discharge gives ``True``. A missing death gives ``False``,
    as with R's ``is_true``. A death exactly 72 hours after discharge gives
    ``False``. CRAN ricu 0.6.3 has no SICdb item for ``death`` or ``death_icu``.
    """
    if df is None or val_var is None or index_var is None or id_var is None:
        return df
    env = kwargs.get("env")
    if env is None:
        raise ValueError("sic_death needs the source environment (env) for the cases table")

    from pricu.core.tables import IdTable

    if isinstance(df, IdTable):
        df = df.df

    levels = sorted(env.config.id_cfg.values(), key=lambda lv: lv.position)  # type: ignore[attr-defined]
    case_id = levels[-1].id
    if id_var != case_id:
        raise ValueError(
            f"sic_death needs the case level ({case_id!r}): the death offsets are "
            f"per case, but the rows are keyed on {id_var!r}"
        )
    raw = (
        env["cases"]  # type: ignore[index]
        .df.select(
            pl.col(case_id).cast(df.schema[id_var]),
            pl.col(index_var).cast(pl.Float64).alias("__death__"),
        )
        .unique(subset=[case_id])
    )
    df = df.join(raw, on=case_id, how="left", maintain_order="left")
    result = (pl.col("__death__") - pl.col(val_var).cast(pl.Float64)) < 72 * 3600
    # R's is_true: NA -> FALSE
    return df.with_columns(result.fill_null(False).alias(val_var)).drop("__death__")
