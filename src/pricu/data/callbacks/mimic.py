"""MIMIC-III CareVue and MetaVision callbacks from R's ``callback-itm.R``.

Covers drug rates, durations, sampling and ICU death.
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
    assume_weight: bool = False,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Divide the rate by body weight and convert ``mcgmin`` to ``mcg/kg/min``.

    Mirrors R's ``mimic_kg_rate()`` and runs before ``mimic_rate_cv`` for
    rates recorded without weight adjustment, such as phenylephrine. For
    *assume_weight* see :func:`with_assumed_weight`.
    """
    if df is None or val_var is None or interval is None or id_var is None:
        return df

    env = kwargs.get("env")
    df = _add_weight_to_df(df, None, env, interval, id_var, assume=assume_weight)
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
    """Use the span of ``index_var`` within each CareVue group as its duration.

    CareVue has no ``stop_var``, so ``index_var`` serves as both start and end.
    Mirrors R's ``mimic_dur_incv()``.
    """
    if df is None or val_var is None or index_var is None or id_var is None:
        return df
    return calc_dur(df, val_var, index_var, index_var, grp_var, [id_var], index_var)


def mimic_death_icu(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    env: object = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Determine ICU death from MIMIC-III transfers, as in R's ``mimic_death_icu()``.

    Applies the ``miiv_death_icu`` logic to MIMIC-III's ``curr_careunit`` column.
    """
    if df is None or val_var is None or env is None or id_var is None:
        return df

    icustays_df = env["icustays"].df  # type: ignore[index]
    icu_wards: list[str] = sorted(icustays_df["first_careunit"].drop_nulls().unique().to_list())

    transfers_df = env["transfers"].df  # type: ignore[index]
    ward_col = "curr_careunit"
    if ward_col not in transfers_df.columns or "eventtype" not in transfers_df.columns:
        raise ValueError(
            "mimic_death_icu: the transfers table lacks the curr_careunit/eventtype "
            "columns; the import is incomplete or broken"
        )

    transfer_id = "hadm_id" if "hadm_id" in transfers_df.columns else id_var

    # Sort by intime, as ricu does, so the discharge check follows event order.
    if "intime" not in transfers_df.columns:
        raise ValueError(
            "mimic_death_icu: the transfers table lacks the intime column needed to order "
            "the transfers; the import is incomplete or broken"
        )
    transfers_sorted = transfers_df.sort([transfer_id, "intime"])

    last_ward = (
        transfers_sorted.with_columns(
            pl.col("eventtype").shift(-1).over(transfer_id).alias("__next_event")
        )
        .filter(pl.col("__next_event") == "discharge")
        .select([transfer_id, pl.col(ward_col).alias("__last_ward")])
        .unique(subset=[transfer_id], keep="last")
    )

    # As in ricu's mi_death_icu, clear the flag if the transfer before discharge
    # names a non-ICU ward or has no ward name. Keep the hospital death flag if
    # there is no preceding transfer.
    non_icu = last_ward.filter(
        ~pl.col("__last_ward").is_in(pl.Series(icu_wards).implode()).fill_null(False)
    ).select(transfer_id)

    if transfer_id != id_var:
        if transfer_id in icustays_df.columns and id_var in icustays_df.columns:
            mapping = icustays_df.select([transfer_id, id_var]).unique()
            non_icu_ids = (
                non_icu.join(mapping, on=transfer_id, how="inner").select(id_var).to_series()
            )
        else:
            raise ValueError(
                f"mimic_death_icu: the icustays table lacks {transfer_id!r} or {id_var!r}, "
                "so transfers cannot be mapped to stays"
            )
    else:
        non_icu_ids = non_icu[transfer_id]

    df = df.with_columns(
        pl.when(pl.col(id_var).is_in(non_icu_ids.implode()))
        .then(pl.lit(False))
        .otherwise(pl.col(val_var))
        .alias(val_var)
    )

    df = df.with_columns(
        (pl.col(val_var).is_not_null() & (pl.col(val_var).cast(pl.Int32, strict=False) == 1)).alias(
            val_var
        )
    )
    return df


def grp_mount_to_rate(min_dur: timedelta, extra_dur: timedelta) -> CallbackFn:
    """Create a CareVue infusion-rate callback matching R's ``grp_mount_to_rate()``.

    For each ``(id_var, grp_var)`` group, measure the span from the first to
    the last ``index_var`` and divide the sum of ``val_var`` by the duration.
    Use ``min_dur`` for a zero span and add ``extra_dur`` to a positive span.
    Express the rate per unit of the item's time step. Append that time unit
    to the group's sole non-missing unit (for example, ``ml/min``), leaving
    the unit missing if ``get_one_unique`` cannot select one.

    Return a ``WinTable`` with ``dur_var="dur_var"``. The ``dex`` concept uses
    ``unt_cncpt`` and ``align_units`` to convert the rate to ``ml/hr``, as in R.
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
            # As R's get_one_unique(unit, na.rm = TRUE): keep the unit only when the
            # group has exactly one distinct non-null unit.
            units = pl.col(unit_var).drop_nulls().unique()
            agg_exprs.append(
                pl.when(units.len() == 1).then(units.first()).otherwise(None).alias(unit_var)
            )

        result = raw.group_by(by_cols).agg(agg_exprs)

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

        dur_us = pl.col("dur_var").dt.total_microseconds()
        result = result.with_columns(
            pl.when(dur_us == 0)
            .then(pl.duration(microseconds=min_dur_us).cast(pl.Duration("us")))
            .otherwise((dur_us + extra_dur_us).cast(pl.Duration("us")))
            .alias("dur_var")
        )

        dur_in_unit = pl.col("dur_var").dt.total_microseconds().cast(pl.Float64) / time_unit_us
        result = result.with_columns(
            (pl.col(val_var).cast(pl.Float64, strict=False) / dur_in_unit).alias(val_var)
        )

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
    """Compute age in years from the birth offset relative to admission.

    Birth precedes admission, so divide the offset in days by ``-365``.
    Cap the result at 90, as in R.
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

    # Give zero-length windows one hour so the rate has a positive denominator.
    df = df.with_columns(
        pl.when(pl.col(end_var) == pl.col(index_var))
        .then((pl.col(index_var).dt.total_microseconds() + hr_us).cast(pl.Duration("us")))
        .otherwise(pl.col(end_var))
        .alias(end_var)
    )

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

    # Use total_microseconds to preserve fractional hours.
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


def _mimic_normalize_units(
    df: pl.DataFrame,
    val_var: str,
    unit_var: str,
) -> pl.DataFrame:
    """Normalize MIMIC CareVue and MetaVision shorthand units to standard form.

    Ports the unit block shared by R's ``mimic_cv_rate_no_weight()`` and
    ``mimic_mv_rate_no_weight()``. Replace ``unit`` and ``units`` with ``U``,
    then add slashes to ``Umin``, ``Uhr``, ``mghr`` and ``mcgmin``. Convert
    hourly rates to per-minute rates by dividing by 60. Then convert
    ``mcg/min`` to ``mg/min`` by dividing by 1000.
    """
    # Step 1: "unit(s)" → "U", case-insensitive like R's sub_trans(). ``units?``
    # keeps the plural whole because the regex engine is leftmost-first, unlike R's
    # POSIX leftmost-longest. As in ricu, the predicate is narrower than the
    # replacement and only the first match is replaced.
    has_units = pl.col(unit_var).str.contains("(?i)units?")
    df = df.with_columns(
        pl.when(has_units)
        .then(pl.col(unit_var).str.replace("(?i)(units?|_U)", "U"))
        .otherwise(pl.col(unit_var))
        .alias(unit_var)
    )

    # Step 2: rename shorthand tokens (value unchanged)
    for old, new in [("Umin", "U/min"), ("Uhr", "U/hr"), ("mghr", "mg/hr"), ("mcgmin", "mcg/min")]:
        df = df.with_columns(
            pl.when(pl.col(unit_var) == old)
            .then(pl.lit(new))
            .otherwise(pl.col(unit_var))
            .alias(unit_var)
        )

    # Step 3: /hr → /min (divide val by 60)
    has_per_hr = pl.col(unit_var).str.contains("(?i)/(hour|hr|h)")
    df = df.with_columns(
        pl.when(has_per_hr)
        .then(pl.col(val_var).cast(pl.Float64, strict=False) / 60.0)
        .otherwise(pl.col(val_var))
        .alias(val_var),
        pl.when(has_per_hr)
        .then(pl.col(unit_var).str.replace("(?i)/(hour|hr|h)", "/min"))
        .otherwise(pl.col(unit_var))
        .alias(unit_var),
    )

    # Step 4: mcg/min → mg/min (divide val by 1000)
    has_mcg = pl.col(unit_var) == "mcg/min"
    df = df.with_columns(
        pl.when(has_mcg)
        .then(pl.col(val_var).cast(pl.Float64, strict=False) / 1000.0)
        .otherwise(pl.col(val_var))
        .alias(val_var),
        pl.when(has_mcg).then(pl.lit("mg/min")).otherwise(pl.col(unit_var)).alias(unit_var),
    )

    return df


def mimic_cv_rate_no_weight(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    stop_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    grp_var: str | None = None,
    dose_var: str | None = None,
    doseunit_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Normalize CareVue drug-rate units and expand inferred intervals.

    As in R's ``mimic_cv_rate_no_weight()``, infer end times with
    ``expand_intervals`` because ``inputevents_cv`` has no stop time. Match
    bare ``kg`` to undo weight normalization in units such as ``mcgkgmin``.
    """
    if df is None or val_var is None or index_var is None:
        return df
    if index_var not in df.columns or interval is None or id_var is None:
        return df

    # Optional: compute rate from dose where rate is missing
    if (
        dose_var
        and doseunit_var
        and dose_var in df.columns
        and doseunit_var in df.columns
        and unit_var
        and unit_var in df.columns
    ):
        # Drop ml and mEq rows
        df = df.filter(~pl.col(doseunit_var).str.contains("(?i)(ml|meq)").fill_null(False))

        if stop_var and stop_var in df.columns:
            dur_min = (
                (
                    pl.col(stop_var).dt.total_microseconds()
                    - pl.col(index_var).dt.total_microseconds()
                )
                / 60_000_000.0
            ).clip(lower_bound=1.0)

            where_null = pl.col(unit_var).is_null()
            df = df.with_columns(
                pl.when(where_null)
                .then(pl.col(dose_var).cast(pl.Float64, strict=False) / dur_min)
                .otherwise(pl.col(val_var))
                .alias(val_var),
                pl.when(where_null)
                .then(pl.concat_str(pl.col(doseunit_var), pl.lit("/min")))
                .otherwise(pl.col(unit_var))
                .alias(unit_var),
            )

        df = df.filter(pl.col(doseunit_var) != "dose")

    # Add weight from env and reverse weight normalization ("kg" bare pattern)
    df = _add_weight_to_df(df, None, env=kwargs.get("env"), interval=interval, id_var=id_var)
    if unit_var and unit_var in df.columns and "weight" in df.columns:
        has_kg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)kg")
        remove_kg = pl.col(unit_var).str.replace("(?i)kg", "")
        df = df.with_columns(
            pl.when(has_kg)
            .then(pl.col(val_var).cast(pl.Float64, strict=False) * pl.col("weight"))
            .otherwise(pl.col(val_var))
            .alias(val_var),
            pl.when(has_kg).then(remove_kg).otherwise(pl.col(unit_var)).alias(unit_var),
        )

    if unit_var and unit_var in df.columns:
        df = _mimic_normalize_units(df, val_var, unit_var)

    keep_vars = [v for v in [val_var, unit_var] if v]
    return _expand_intervals_df(
        df, id_var, index_var, interval, keep_vars=keep_vars, grp_var=grp_var
    )


def mimic_mv_rate_no_weight(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    stop_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    dose_var: str | None = None,
    doseunit_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Normalize MetaVision drug-rate units and expand to ``stop_var``.

    As in R's ``mimic_mv_rate_no_weight()``, use the end times supplied by
    ``inputevents_mv``. Match ``/kg/`` to undo weight normalization in units
    such as ``mcg/kg/min``.
    """
    if df is None or val_var is None or stop_var is None or index_var is None:
        return df
    if stop_var not in df.columns or index_var not in df.columns:
        return df
    if interval is None or id_var is None:
        return df

    # Optional: compute rate from dose where rate is missing
    if (
        dose_var
        and doseunit_var
        and dose_var in df.columns
        and doseunit_var in df.columns
        and unit_var
        and unit_var in df.columns
    ):
        dur_min = (
            (pl.col(stop_var).dt.total_microseconds() - pl.col(index_var).dt.total_microseconds())
            / 60_000_000.0
        ).clip(lower_bound=1.0)

        where_null = pl.col(unit_var).is_null()
        df = df.with_columns(
            pl.when(where_null)
            .then(pl.col(dose_var).cast(pl.Float64, strict=False) / dur_min)
            .otherwise(pl.col(val_var))
            .alias(val_var),
            pl.when(where_null)
            .then(pl.concat_str(pl.col(doseunit_var), pl.lit("/min")))
            .otherwise(pl.col(unit_var))
            .alias(unit_var),
        )
        df = df.filter(pl.col(doseunit_var) != "dose")

    # Add weight from env and reverse /kg/ normalization
    df = _add_weight_to_df(df, None, env=kwargs.get("env"), interval=interval, id_var=id_var)
    if unit_var and unit_var in df.columns and "weight" in df.columns:
        has_kg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)/kg/")
        remove_kg = pl.col(unit_var).str.replace("(?i)/kg/", "/")
        df = df.with_columns(
            pl.when(has_kg)
            .then(pl.col(val_var).cast(pl.Float64, strict=False) * pl.col("weight"))
            .otherwise(pl.col(val_var))
            .alias(val_var),
            pl.when(has_kg).then(remove_kg).otherwise(pl.col(unit_var)).alias(unit_var),
        )

    if unit_var and unit_var in df.columns:
        df = _mimic_normalize_units(df, val_var, unit_var)

    step_us = int(interval.total_seconds() * 1_000_000)
    keep_cols = [c for c in [id_var, index_var, val_var, unit_var] if c and c in df.columns]
    return _expand_df(df, [id_var], index_var, stop_var, step_us, keep_cols)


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
