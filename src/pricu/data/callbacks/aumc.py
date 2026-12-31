"""AUMC (AmsterdamUMCdb) specific item callbacks.

Ports the AUMC drug-rate, duration, mortality, and Dutch-text helpers from
R's callback-itm.R. ``aumc_death_icu`` has no CRAN counterpart.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import polars as pl

from pricu.data.callbacks.general import (
    CallbackFn,
    _add_weight_to_df,
    _expand_df,
    calc_dur,
)


def _unwrap(df: Any) -> pl.DataFrame:
    """Unwrap typed tables to a bare polars DataFrame."""
    from pricu.core.tables import IdTable, TsTable, WinTable

    if isinstance(df, (IdTable, TsTable, WinTable)):
        return df.df
    return df  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Series-level transform (used inside transform_fun)
# ---------------------------------------------------------------------------


def aumc_rass(s: pl.Series) -> pl.Series:
    """Parse the first two characters of Dutch RASS text as an integer.

    Mirrors R's ``aumc_rass``.
    """
    return (
        s.cast(pl.Utf8, strict=False).str.slice(0, 2).str.strip_chars().cast(pl.Int64, strict=False)
    )


# ---------------------------------------------------------------------------
# Row-level callbacks
# ---------------------------------------------------------------------------


def aumc_bxs(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    dir_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Negate val_var when dir_var == '-' (base excess sign).

    Mirrors R's ``aumc_bxs``.
    """
    if df is None or val_var is None or dir_var is None:
        return df
    df = _unwrap(df)
    if val_var not in df.columns or dir_var not in df.columns:
        return df
    return df.with_columns(
        pl.when(pl.col(dir_var) == "-")
        .then(-1.0 * pl.col(val_var).cast(pl.Float64, strict=False))
        .otherwise(pl.col(val_var).cast(pl.Float64, strict=False))
        .alias(val_var)
    )


def aumc_death(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    index_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Set ``val_var`` true when death minus discharge is under 72 hours.

    As in R's ``aumc_death``, a missing date gives
    false. ``index_var`` (``dateofdeath``) and ``val_var`` (``dischargedat``)
    are durations relative to admission.
    """
    if df is None or val_var is None or index_var is None:
        return df
    df = _unwrap(df)
    if val_var not in df.columns or index_var not in df.columns:
        return df
    diff = pl.col(index_var) - pl.col(val_var)
    cond = diff < pl.duration(hours=72)
    return df.with_columns(cond.fill_null(False).alias(val_var))


def aumc_death_icu(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    death_date: str | None = None,
    index_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Flag ``val_var`` for the ``"Overleden"`` (deceased) discharge destination.

    As in R's ``aumc_death_icu``, clear
    the flag if ``death_date - index_var`` exceeds 24 hours.
    """
    if df is None or val_var is None or index_var is None:
        return df
    df = _unwrap(df)
    if val_var not in df.columns or index_var not in df.columns:
        return df

    is_deceased = pl.col(val_var).cast(pl.Utf8, strict=False) == "Overleden"
    df = df.with_columns(is_deceased.fill_null(False).alias(val_var))

    if death_date and death_date in df.columns:
        too_late = (pl.col(death_date) - pl.col(index_var)) > pl.duration(hours=24)
        df = df.with_columns(
            pl.when(too_late.fill_null(False)).then(False).otherwise(pl.col(val_var)).alias(val_var)
        )
    return df


def aumc_dur(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    stop_var: str | None = None,
    grp_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Duration: ``max(stop_var) - min(index_var)`` per group.

    Mirrors R's ``aumc_dur``, which is a thin
    wrapper around ``calc_dur``.
    """
    if df is None or val_var is None or stop_var is None or index_var is None or id_var is None:
        return df
    df = _unwrap(df)
    return calc_dur(df, val_var, index_var, stop_var, grp_var, [id_var], index_var)


def aumc_rate(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    rate_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Compose unit_var := paste(unit_var, rate_var, sep='/').

    Mirrors R's ``aumc_rate``.
    """
    if df is None or unit_var is None or rate_var is None:
        return df
    df = _unwrap(df)
    if unit_var not in df.columns or rate_var not in df.columns:
        return df
    return df.with_columns(
        (
            pl.col(unit_var).cast(pl.Utf8, strict=False)
            + pl.lit("/")
            + pl.col(rate_var).cast(pl.Utf8, strict=False)
        ).alias(unit_var)
    )


# ---------------------------------------------------------------------------
# Continuous-infusion rate callbacks
# ---------------------------------------------------------------------------


def aumc_rate_kg(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    rel_weight: str | None = None,
    rate_uom: str | None = None,
    stop_var: str | None = None,
    env: object = None,
    interval: timedelta | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    assume_weight: bool = False,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert AUMC drug rates to ``{unit}/kg/{time}`` and expand them.

    As in R's ``aumc_rate_kg``, drop rows with null
    ``unit_var`` or ``rate_uom``. Convert mg to mcg and ``uur`` to minutes,
    and label ``µg`` as ``mcg``. Divide ``val_var`` by patient weight where
    ``rel_weight`` is false. Join ``unit_var`` and ``rate_uom`` with ``/kg/``
    and expand from ``index_var`` to ``stop_var`` at the configured interval.
    """
    if (
        df is None
        or val_var is None
        or unit_var is None
        or rel_weight is None
        or rate_uom is None
        or stop_var is None
        or interval is None
        or index_var is None
        or id_var is None
    ):
        return df
    df = _unwrap(df)
    for col in (unit_var, rate_uom, val_var, rel_weight, stop_var, index_var):
        if col not in df.columns:
            return df

    df = df.with_columns(pl.col(val_var).cast(pl.Float64, strict=False).alias(val_var))

    df = df.filter(pl.col(unit_var).is_not_null() & pl.col(rate_uom).is_not_null())

    is_mg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)^mg$")
    df = df.with_columns(
        pl.when(is_mg).then(pl.col(val_var) * 1000.0).otherwise(pl.col(val_var)).alias(val_var),
        pl.when(is_mg).then(pl.lit("mcg")).otherwise(pl.col(unit_var)).alias(unit_var),
    )

    is_uur = pl.col(rate_uom).cast(pl.Utf8, strict=False).str.contains("(?i)^uur$")
    df = df.with_columns(
        pl.when(is_uur).then(pl.col(val_var) / 60.0).otherwise(pl.col(val_var)).alias(val_var),
        pl.when(is_uur).then(pl.lit("min")).otherwise(pl.col(rate_uom)).alias(rate_uom),
    )

    df = _add_weight_to_df(df, None, env, interval, id_var, assume=assume_weight)

    if rel_weight in df.columns and "weight" in df.columns:
        rw = pl.col(rel_weight).cast(pl.Boolean, strict=False).fill_null(False)
        df = df.with_columns(
            pl.when(~rw)
            .then(pl.col(val_var) / pl.col("weight").cast(pl.Float64, strict=False))
            .otherwise(pl.col(val_var))
            .alias(val_var)
        )

    df = df.with_columns(
        pl.when(pl.col(unit_var).cast(pl.Utf8, strict=False) == "µg")
        .then(pl.lit("mcg"))
        .otherwise(pl.col(unit_var))
        .alias(unit_var)
    )

    df = df.with_columns(
        (
            pl.col(unit_var).cast(pl.Utf8, strict=False)
            + pl.lit("/kg/")
            + pl.col(rate_uom).cast(pl.Utf8, strict=False)
        ).alias(unit_var)
    )

    step_us = int(interval.total_seconds() * 1_000_000)
    keep = [id_var, index_var, val_var, unit_var]
    df = _expand_df(df, [id_var], index_var, stop_var, step_us, keep)
    return df.filter(pl.col(val_var).is_not_null())


def aumc_rate_expand(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    rate_uom: str | None = None,
    stop_var: str | None = None,
    rate_unit: str | None = None,  # noqa: ARG001 (config compat)
    env: object = None,
    interval: timedelta | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    rel_weight: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert AUMC continuous infusions to per-minute rates and expand them.

    As in R's ``aumc_rate_expand``, drop rows with
    null ``unit_var`` or ``rate_uom`` and convert ``uur`` and ``dag`` rates
    to per-minute rates. Add ``/min`` where needed and standardize the first
    case-insensitive ``(units?|IE)`` match to ``U`` in ``unit_var``. Drop
    rows whose unit contains ``ml/`` and expand from ``index_var`` to ``stop_var``.

    Not in R: where the column ``rel_weight`` is true, the rate is per kg. Multiply it
    by the patient weight. Without a weight, the rate is missing.
    """
    if (
        df is None
        or val_var is None
        or unit_var is None
        or rate_uom is None
        or stop_var is None
        or interval is None
        or index_var is None
        or id_var is None
    ):
        return df
    df = _unwrap(df)
    for col in (unit_var, rate_uom, val_var, stop_var, index_var):
        if col not in df.columns:
            return df

    df = df.with_columns(pl.col(val_var).cast(pl.Float64, strict=False).alias(val_var))

    df = df.filter(pl.col(unit_var).is_not_null() & pl.col(rate_uom).is_not_null())

    is_uur = pl.col(rate_uom).cast(pl.Utf8, strict=False).str.contains("(?i)^uur$")
    is_dag = pl.col(rate_uom).cast(pl.Utf8, strict=False).str.contains("(?i)^dag$")
    df = df.with_columns(
        pl.when(is_uur)
        .then(pl.col(val_var) / 60.0)
        .when(is_dag)
        .then(pl.col(val_var) / (24.0 * 60.0))
        .otherwise(pl.col(val_var))
        .alias(val_var),
        pl.when(is_uur | is_dag).then(pl.lit("min")).otherwise(pl.col(rate_uom)).alias(rate_uom),
    )

    has_min = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)/min")
    df = df.with_columns(
        pl.when(~has_min)
        .then(pl.col(unit_var).cast(pl.Utf8, strict=False) + pl.lit("/min"))
        .otherwise(pl.col(unit_var))
        .alias(unit_var)
    )

    # ``units?`` keeps the plural whole. The regex engine is leftmost-first, unlike R's
    # POSIX leftmost-longest. Replace only the first match, as in R's sub().
    has_units = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)(units?|IE)")
    df = df.with_columns(
        pl.when(has_units)
        .then(pl.col(unit_var).cast(pl.Utf8, strict=False).str.replace("(?i)(units?|IE)", "U"))
        .otherwise(pl.col(unit_var))
        .alias(unit_var)
    )

    df = df.filter(~pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)ml/"))

    if rel_weight is not None and rel_weight in df.columns:
        df = _add_weight_to_df(df, None, env, interval, id_var)
        weight = pl.col("weight") if "weight" in df.columns else pl.lit(None)
        rate = pl.col(val_var)
        per_kg = pl.col(rel_weight).cast(pl.Boolean, strict=False).fill_null(False)
        df = df.with_columns(
            pl.when(per_kg).then(rate * weight.cast(pl.Float64)).otherwise(rate).alias(val_var)
        )

    step_us = int(interval.total_seconds() * 1_000_000)
    keep = [id_var, index_var, val_var, unit_var]
    df = _expand_df(df, [id_var], index_var, stop_var, step_us, keep)
    return df.filter(pl.col(val_var).is_not_null())


def aumc_rate_instantaneous(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    rate_uom: str | None = None,  # noqa: ARG001 (config compat)
    stop_var: str | None = None,
    rate_unit: str | None = None,  # noqa: ARG001 (config compat)
    env: object = None,  # noqa: ARG001
    interval: timedelta | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert bolus doses to per-minute rates and expand them.

    As in R's ``aumc_rate_instantaneous``, divide
    ``val_var`` by ``stop_var - index_var`` in minutes, with a one-minute
    minimum. Add ``/min`` to ``unit_var`` where needed and expand from
    ``index_var`` to ``stop_var``.
    """
    if (
        df is None
        or val_var is None
        or unit_var is None
        or stop_var is None
        or interval is None
        or index_var is None
        or id_var is None
    ):
        return df
    df = _unwrap(df)
    for col in (unit_var, val_var, stop_var, index_var):
        if col not in df.columns:
            return df

    df = df.with_columns(pl.col(val_var).cast(pl.Float64, strict=False).alias(val_var))

    dur_us = pl.col(stop_var).dt.total_microseconds() - pl.col(index_var).dt.total_microseconds()
    dur_min = (dur_us.cast(pl.Float64) / 60_000_000.0).clip(lower_bound=1.0)
    df = df.with_columns((pl.col(val_var) / dur_min).alias(val_var))

    has_min = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)/min")
    df = df.with_columns(
        pl.when(~has_min)
        .then(pl.col(unit_var).cast(pl.Utf8, strict=False) + pl.lit("/min"))
        .otherwise(pl.col(unit_var))
        .alias(unit_var)
    )

    step_us = int(interval.total_seconds() * 1_000_000)
    keep = [id_var, index_var, val_var, unit_var]
    df = _expand_df(df, [id_var], index_var, stop_var, step_us, keep)
    return df.filter(pl.col(val_var).is_not_null())


def aumc_rate_units(mcg_to_units: float) -> CallbackFn:
    """Create a callback that converts mass-based doses to units/min.

    Mirrors R's ``aumc_rate_units``. Where
    ``rate_uom`` is null, first sum ``val_var`` by ID and time, divide by the
    interval in minutes, and set ``rate_uom`` to ``"min"``. Then normalize
    ``dag`` and ``uur`` rates to minutes. Label ``µg`` as ``mcg``, convert
    mg to mcg, then apply ``mcg_to_units``. Join both units in ``unit_var``
    with ``/`` and expand from ``index_var`` to ``stop_var``.
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        unit_var: str | None = None,
        rate_uom: str | None = None,
        stop_var: str | None = None,
        env: object = None,  # noqa: ARG001
        interval: timedelta | None = None,
        index_var: str | None = None,
        id_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if (
            df is None
            or val_var is None
            or unit_var is None
            or rate_uom is None
            or stop_var is None
            or interval is None
            or index_var is None
            or id_var is None
        ):
            return df
        df = _unwrap(df)
        for col in (unit_var, rate_uom, val_var, stop_var, index_var):
            if col not in df.columns:
                return df

        df = df.with_columns(pl.col(val_var).cast(pl.Float64, strict=False).alias(val_var))

        interval_min = interval.total_seconds() / 60.0
        frac = 1.0 / interval_min if interval_min > 0 else 1.0

        is_null_rate = pl.col(rate_uom).is_null()
        sum_expr = (
            pl.when(is_null_rate)
            .then(pl.col(val_var))
            .otherwise(pl.lit(None).cast(pl.Float64))
            .sum()
            .over([id_var, index_var])
        )
        df = df.with_columns(
            pl.when(is_null_rate).then(sum_expr * frac).otherwise(pl.col(val_var)).alias(val_var),
            pl.when(is_null_rate).then(pl.lit("min")).otherwise(pl.col(rate_uom)).alias(rate_uom),
        )

        is_dag = pl.col(rate_uom).cast(pl.Utf8, strict=False).str.contains("(?i)^dag$")
        df = df.with_columns(
            pl.when(is_dag).then(pl.col(val_var) / 24.0).otherwise(pl.col(val_var)).alias(val_var),
            pl.when(is_dag).then(pl.lit("uur")).otherwise(pl.col(rate_uom)).alias(rate_uom),
        )
        is_uur = pl.col(rate_uom).cast(pl.Utf8, strict=False).str.contains("(?i)^uur$")
        df = df.with_columns(
            pl.when(is_uur).then(pl.col(val_var) / 60.0).otherwise(pl.col(val_var)).alias(val_var),
            pl.when(is_uur).then(pl.lit("min")).otherwise(pl.col(rate_uom)).alias(rate_uom),
        )

        df = df.with_columns(
            pl.when(pl.col(unit_var).cast(pl.Utf8, strict=False) == "µg")
            .then(pl.lit("mcg"))
            .otherwise(pl.col(unit_var))
            .alias(unit_var)
        )
        is_mg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)^mg$")
        df = df.with_columns(
            pl.when(is_mg).then(pl.col(val_var) * 1000.0).otherwise(pl.col(val_var)).alias(val_var),
            pl.when(is_mg).then(pl.lit("mcg")).otherwise(pl.col(unit_var)).alias(unit_var),
        )
        is_mcg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)^mcg$")
        df = df.with_columns(
            pl.when(is_mcg)
            .then(pl.col(val_var) * float(mcg_to_units))
            .otherwise(pl.col(val_var))
            .alias(val_var),
            pl.when(is_mcg).then(pl.lit("units")).otherwise(pl.col(unit_var)).alias(unit_var),
        )

        df = df.with_columns(
            (
                pl.col(unit_var).cast(pl.Utf8, strict=False)
                + pl.lit("/")
                + pl.col(rate_uom).cast(pl.Utf8, strict=False)
            ).alias(unit_var)
        )

        step_us = int(interval.total_seconds() * 1_000_000)
        keep = [id_var, index_var, val_var, unit_var]
        df = _expand_df(df, [id_var], index_var, stop_var, step_us, keep)
        return df.filter(pl.col(val_var).is_not_null())

    return _cb
