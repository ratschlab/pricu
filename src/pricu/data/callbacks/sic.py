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
    """Convert SIC medication amount/min to mcg/kg/min and expand across time window.

    Mirrors R's ``sic_rate_kg()`` (callback-itm.R):
    1. Convert g → mcg (multiply by 1e6) where unit is "g"
    2. Add patient weight, divide value by weight
    3. Update unit string to include "/kg/"
    4. Expand intervals from index_var to stop_var
    """
    # unit_var is optional: ricu's own sic items carry no unit column, and then
    # the amount is converted unconditionally (R: ``val_var * 10^6 / weight``).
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

    # 1. Convert g → mcg: val * 1e6 where unit contains "g"
    #    R: g_to_mcg <- convert_unit(binary_op(`*`, 1000000), "mcg", "g")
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
        # No unit column — apply conversion unconditionally
        df = df.with_columns(
            (pl.col(val_var).cast(pl.Float64, strict=False) * 1_000_000).alias(val_var)
        )

    # 2. Add weight and divide
    df = _add_weight_to_df(df, None, env, interval, id_var)
    df = df.with_columns(
        (pl.col(val_var) / pl.col("weight").cast(pl.Float64, strict=False)).alias(val_var)
    )

    # 3. Update unit: "mcg" → "mcg/kg/min"
    if unit_var in df.columns:
        df = df.with_columns((pl.col(unit_var).cast(pl.Utf8) + pl.lit("/kg/min")).alias(unit_var))

    # 4. Expand intervals from index_var to stop_var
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
    """Duration of each infusion: ``max(stop_var) - min(index_var)``.

    SICdb ends a medication row at every rate change and starts a new one,
    without an infusion id. Rows of one stay (and ``grp_var``) whose start
    is at or before the latest end so far therefore belong to the same
    infusion. A later start opens a new infusion. A missing end counts as the
    row's start. Times are already on the grid of the loading interval, so
    rows merge when they touch on that grid (as in R, which bins before the
    item callback).

    R's ``sic_dur`` (ricu 0.6.3) passes no grouping to ``calc_dur`` and
    returns one duration from the first start to the last end of the whole
    stay. The R reference uses this rule as well (an in-memory patch).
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
    """Check if death occurred within 72 hours of ICU discharge.

    Computes ``offsetofdeath - timeofstay < 72 h`` per case in raw seconds,
    both relative to the case's first admission. The result does not depend
    on the loading interval or on the ICU shift of the time columns: the
    raw death offset is read from the source's ``cases`` table (the loaded
    ``index_var`` is already shifted and binned) and ``val_var``
    (``timeofstay``) arrives unshifted. A missing death gives False (R's
    ``is_true``), a death before discharge gives True, exactly 72 h gives
    False.

    The ricu callback computes ``index_var - (adm_time +
    secs(val_var))`` with ``adm_time`` = ``offsetafterfirstadmission``. That
    subtracts the patient level offset from a death time that is relative to
    the case, so it is wrong for every readmission. CRAN ricu 0.6.3 has no
    SICdb item for ``death`` or ``death_icu``. ``adm_time`` is not used here.

    The raw death offsets are per case, so the rows must be on the case level.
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
