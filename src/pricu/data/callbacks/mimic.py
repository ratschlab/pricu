"""MIMIC and MIIV-specific item callbacks.

Ports MIMIC/MIIV drug-rate expansions, duration computations, sampling,
and ICU death determination from R's callback-itm.R.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from pricu.core.tables import WinTable

from pricu.data.callbacks.general import (
    _add_weight_to_df,
    _expand_df,
    _expand_intervals_df,
    calc_dur,
)

CallbackFn = Callable[..., object]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MIMIC callbacks
# ---------------------------------------------------------------------------


def mimic_rate_cv(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    grp_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """CareVue simple rate expansion: infer intervals from observation gaps.

    Mirrors R's ``mimic_rate_cv()``.
    """
    if df is None or index_var is None or index_var not in df.columns:
        return df
    if interval is None or id_var is None:
        return df

    keep_vars = [v for v in [val_var, unit_var] if v]
    return _expand_intervals_df(
        df, id_var, index_var, interval, keep_vars=keep_vars, grp_var=grp_var
    )


def mimic_kg_rate(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Normalise rate by body weight: val /= weight, unit "mcgmin"→"mcg/kg/min".

    Mirrors R's ``mimic_kg_rate()``.  Used before ``mimic_rate_cv`` for drugs
    where the dose is recorded without weight normalisation (e.g. phenylephrine).
    """
    if df is None or val_var is None or interval is None or id_var is None:
        return df

    df = _add_weight_to_df(df, None, env=kwargs.get("env"), interval=interval, id_var=id_var)
    if "weight" not in df.columns:
        return df

    df = df.with_columns(
        (pl.col(val_var).cast(pl.Float64, strict=False) / pl.col("weight")).alias(val_var)
    )
    if unit_var and unit_var in df.columns:
        df = df.with_columns(
            pl.col(unit_var).str.replace("mcgmin", "mcg/kg/min", literal=True).alias(unit_var)
        )
    return df


def mimic_dur_incv(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    grp_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Compute duration from observation span per group (CareVue, no stop_var).

    Mirrors R's ``mimic_dur_incv()``: uses index_var as both min and max, so
    duration = max(index_var) - min(index_var) per group.
    """
    if df is None or val_var is None or index_var is None or id_var is None:
        return df
    return calc_dur(df, val_var, index_var, index_var, grp_var, [id_var], index_var)


def grp_mount_to_rate(min_dur: timedelta, extra_dur: timedelta) -> CallbackFn:
    """Factory: group CareVue infusion events, sum amounts, return rate as WinTable.

    Mirrors R's ``grp_mount_to_rate()``.

    For each (id_var, grp_var) group:
    - Start = min(index_var); end = max(index_var)
    - Total amount = sum(val_var)
    - Duration: if span==0 → min_dur; else span + extra_dur
    - Rate = total_amount / duration_in_interval_units
    - Unit = original_unit + "/" + interval_time_unit  (e.g. "ml/min"); the
      unit is NA when a group has several units (R's ``get_one_unique``)
    Returns a WinTable with dur_var="dur_var".

    The rate is per unit of the item's time step, as in R. The ``dex`` concept
    is a ``unt_cncpt`` and converts it to ``ml/hr`` at concept level
    (``align_units``), as R does.
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        grp_var: str | None = None,
        unit_var: str | None = None,
        index_var: str | None = None,
        interval: timedelta | None = None,
        id_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | WinTable | None:
        from pricu.core.tables import IdTable, WinTable

        if df is None or val_var is None or index_var is None or id_var is None:
            return df
        if index_var not in df.columns or interval is None:
            return df

        # Unwrap typed table to plain DataFrame to prevent metadata re-wrapping
        raw = df.df if isinstance(df, IdTable) else df

        by_cols = [id_var] + ([grp_var] if grp_var and grp_var in raw.columns else [])

        agg_exprs: list[pl.Expr] = [
            pl.col(index_var).min().alias(index_var),
            pl.col(index_var).max().alias("__max_time"),
            pl.col(val_var).sum().alias(val_var),
        ]
        if unit_var and unit_var in raw.columns:
            # R's get_one_unique(unit, na.rm = TRUE): the group's single
            # non-missing unit, NA when there are several (or none).
            units = pl.col(unit_var).drop_nulls().unique()
            agg_exprs.append(
                pl.when(units.len() == 1).then(units.first()).otherwise(None).alias(unit_var)
            )

        result = raw.group_by(by_cols).agg(agg_exprs)

        # dur = max_time - min_time
        result = result.with_columns(
            (pl.col("__max_time") - pl.col(index_var)).alias("dur_var")
        ).drop("__max_time")

        # Determine interval's time unit for rate denominator
        interval_secs = interval.total_seconds()
        if interval_secs < 60:
            time_unit_us = 1_000_000.0
            time_unit_str = "sec"
        elif interval_secs < 3600:
            time_unit_us = 60_000_000.0
            time_unit_str = "min"
        else:
            time_unit_us = 3_600_000_000.0
            time_unit_str = "hr"

        min_dur_us = int(min_dur.total_seconds() * 1_000_000)
        extra_dur_us = int(extra_dur.total_seconds() * 1_000_000)

        # If span==0: use min_dur; else: span + extra_dur
        dur_us = pl.col("dur_var").dt.total_microseconds()
        result = result.with_columns(
            pl.when(dur_us == 0)
            .then(pl.duration(microseconds=min_dur_us).cast(pl.Duration("us")))
            .otherwise((dur_us + extra_dur_us).cast(pl.Duration("us")))
            .alias("dur_var")
        )

        # rate = amount / duration_in_time_unit
        dur_in_unit = pl.col("dur_var").dt.total_microseconds().cast(pl.Float64) / time_unit_us
        result = result.with_columns(
            (pl.col(val_var).cast(pl.Float64, strict=False) / dur_in_unit).alias(val_var)
        )

        # unit = original + "/" + time_unit_str
        if unit_var and unit_var in result.columns:
            result = result.with_columns(
                pl.concat_str(pl.col(unit_var), pl.lit("/" + time_unit_str)).alias(unit_var)
            )

        return WinTable(
            result,
            id_vars=[id_var],
            index_var=index_var,
            interval=interval,
            dur_var="dur_var",
            validate=False,
        )

    return _cb


def mimic_rate_mv(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    stop_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Expand from index_var to stop_var (MIMIC-MV rate).

    Mirrors R's ``mimic_rate_mv()``.
    """
    if df is None:
        return df
    if stop_var is None or stop_var not in df.columns:
        return df
    if index_var is None or index_var not in df.columns or interval is None or id_var is None:
        return df

    step_us = int(interval.total_seconds() * 1_000_000)
    keep_cols = [c for c in [id_var, index_var, val_var, unit_var] if c and c in df.columns]
    return _expand_df(df, [id_var], index_var, stop_var, step_us, keep_cols)


def mimic_dur_inmv(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    grp_var: str | None = None,
    stop_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Compute duration from index_var to stop_var per group.

    Mirrors R's ``mimic_dur_inmv()``.
    """
    if df is None or val_var is None or index_var is None or id_var is None:
        return df
    if stop_var is None or stop_var not in df.columns:
        return df
    return calc_dur(df, val_var, index_var, stop_var, grp_var, [id_var], index_var)


def mimic_sampling(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    aux_time: str | None = None,
    index_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Combine index_var and aux_time; set val_var to non-null indicator.

    Mirrors R's ``mimic_sampling()``.
    """
    if df is None:
        return df
    if aux_time is None or aux_time not in df.columns:
        return df
    if index_var is None or index_var not in df.columns:
        return df

    # combine_date_time: use aux_time if not null, else index + 12h
    new_index = (
        pl.when(pl.col(aux_time).is_null())
        .then(pl.col(index_var) + pl.duration(hours=12))
        .otherwise(pl.col(aux_time))
        .alias(index_var)
    )
    df = df.with_columns(new_index)

    if val_var and val_var in df.columns:
        df = df.with_columns(pl.col(val_var).is_not_null().alias(val_var))
    return df


def mimic_age(s: pl.Series) -> pl.Series:
    """Compute age from DOB duration.

    R: ``as.double(x, units = "days") / -365``; cap at 90.

    After time normalization, DOB is a negative Duration (birth before
    admission). Converting to days and dividing by -365 gives age in years.
    """
    us_per_day = 86_400_000_000.0
    days = s.dt.total_microseconds().cast(pl.Float64) / us_per_day
    age = days / -365.0
    return age.clip(upper_bound=90.0).alias(s.name)


def distribute_amount(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    end_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Distribute total amount over time window as a constant rate.

    Mirrors R's ``distribute_amount()``.
    """
    if df is None or val_var is None or end_var is None or index_var is None:
        return df
    if end_var not in df.columns or index_var not in df.columns:
        return df
    if interval is None or id_var is None:
        return df

    hr_us = 3_600_000_000  # 1 hour in microseconds
    step_us = int(interval.total_seconds() * 1_000_000)

    # Filter: end >= start
    df = df.filter(pl.col(end_var) >= pl.col(index_var))
    if df.is_empty():
        return df

    # If duration == 0, set end = start + 1h
    df = df.with_columns(
        pl.when(pl.col(end_var) == pl.col(index_var))
        .then((pl.col(index_var).dt.total_microseconds() + hr_us).cast(pl.Duration("us")))
        .otherwise(pl.col(end_var))
        .alias(end_var)
    )

    # rate = amount / duration_hours (in 1h units)
    dur_us = pl.col(end_var).dt.total_microseconds() - pl.col(index_var).dt.total_microseconds()
    df = df.with_columns(
        (pl.col(val_var).cast(pl.Float64, strict=False) / (dur_us / hr_us)).alias(val_var)
    )

    keep_cols = [c for c in [id_var, index_var, val_var] if c and c in df.columns]
    df = _expand_df(df, [id_var], index_var, end_var, step_us, keep_cols)

    if unit_var is not None:
        df = df.with_columns(pl.lit("units/hr").alias(unit_var))
    return df


def mimv_rate(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    dur_var: str | None = None,
    amount_var: str | None = None,
    auom_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Compute rate = amount / duration where val_var is null.

    Mirrors R's ``mimv_rate()``.
    """
    if df is None or val_var is None:
        return df
    if dur_var is None or amount_var is None or auom_var is None:
        return df
    if dur_var not in df.columns or amount_var not in df.columns or auom_var not in df.columns:
        return df

    # Where val_var is null: rate = amount / duration_hours
    # Use total_microseconds for fractional hours (total_hours returns int).
    dur_hours = pl.col(dur_var).dt.total_microseconds() / 3_600_000_000.0

    val_expr = (
        pl.when(pl.col(val_var).is_null())
        .then(pl.col(amount_var).cast(pl.Float64, strict=False) / dur_hours)
        .otherwise(pl.col(val_var))
        .alias(val_var)
    )

    if unit_var and unit_var in df.columns:
        # unit = auom_var + "/hour"
        unit_expr = (
            pl.when(pl.col(val_var).is_null())
            .then(pl.concat_str(pl.col(auom_var), pl.lit("/hour")))
            .otherwise(pl.col(unit_var))
            .alias(unit_var)
        )
        return df.with_columns(val_expr, unit_expr)
    return df.with_columns(val_expr)


# ---------------------------------------------------------------------------
# Antibiotic prescriptions
# ---------------------------------------------------------------------------


def mimic_abx_presc(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    index_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Shift antibiotic prescription time forward 12h; mark administration.

    Mirrors R's ``mimic_abx_presc()``: MIMIC's ``prescriptions`` table carries
    only an order *date* for antibiotics, so CRAN's config shifts the order time
    by 12h (mins(720L)) as a coarse administration-time approximation, then marks
    the row TRUE (used by the CRAN ``abx`` concept feeding ``susp_inf``).
    """
    if df is None or val_var is None or index_var is None or index_var not in df.columns:
        return df
    return df.with_columns(
        (pl.col(index_var) + pl.duration(minutes=720)).alias(index_var),
        pl.lit(True).alias(val_var),
    )
