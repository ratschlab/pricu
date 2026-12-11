"""AUMC (AmsterdamUMCdb) specific item callbacks.

Ports the AUMC drug-rate, duration, mortality, and Dutch-text helpers from
R's callback-itm.R and callback-icu-mortality.R.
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
    """Extract integer RASS score from Dutch text.

    Mirrors R's ``aumc_rass`` (callback-itm.R:1454):
    ``as.integer(substr(x, 1L, 2L))`` — first two characters parsed as int.
    AUMC RASS values look like ``"-5 - Niet wakker"`` or ``"+4 - Strijdlustig"``.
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

    Mirrors R's ``aumc_bxs`` (callback-itm.R:1449-1452).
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
    """val_var := is_true(index_var - val_var < 72h).

    Mirrors R's ``aumc_death`` (callback-itm.R:1434-1440).  After time
    normalization both ``index_var`` (dateofdeath) and ``val_var``
    (dischargedat) are Duration relative to admission.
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
    """ICU mortality from discharge destination, validated by death timestamp.

    Mirrors R's ``aumc_death_icu`` (callback-icu-mortality.R:8-20):
    1. ``val_var := (val_var == "Overleden")``  (Dutch for "Deceased")
    2. If ``death_date - index_var > 24h``, force ``val_var := FALSE``.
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

    Mirrors R's ``aumc_dur`` (callback-itm.R:1313-1315), which is a thin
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

    Mirrors R's ``aumc_rate`` (callback-itm.R:1471-1475).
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
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert AUMC drug rate to {unit}/kg/{time} and expand across time.

    Mirrors R's ``aumc_rate_kg`` (callback-itm.R:1137-1157):
    1. Drop rows where ``unit_var`` or ``rate_uom`` is null.
    2. ``mg → mcg`` on ``unit_var`` (val * 1000).
    3. ``uur → min`` on ``rate_uom`` (val / 60).
    4. Add patient weight; for rows where ``rel_weight`` is FALSE, divide
       ``val_var`` by weight.
    5. Replace ``"µg"`` with ``"mcg"``.
    6. Set ``unit_var := paste(unit_var, rate_uom, sep="/kg/")``.
    7. Expand from ``index_var`` to ``stop_var`` at the configured interval.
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

    df = _add_weight_to_df(df, None, env, interval, id_var)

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
    env: object = None,  # noqa: ARG001
    interval: timedelta | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """AUMC continuous infusion → /min rate, drop ml/, expand.

    Mirrors R's ``aumc_rate_expand`` (callback-itm.R:1160-1192):
    1. Drop rows where ``unit_var`` or ``rate_uom`` is null.
    2. ``uur → min`` (val / 60), ``dag → min`` (val / (24*60)) on ``rate_uom``.
    3. Append ``"/min"`` to ``unit_var`` if not already present.
    4. Streamline ``(units?|IE)`` (case-insensitive) → ``U`` in ``unit_var``.
    5. Drop rows whose ``unit_var`` contains ``"ml/"``.
    6. Expand from ``index_var`` to ``stop_var``.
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

    # ``units?`` keeps the plural whole (the regex engine is leftmost-first, unlike
    # R's POSIX leftmost-longest); only the first match is replaced, as in R's sub().
    has_units = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)(units?|IE)")
    df = df.with_columns(
        pl.when(has_units)
        .then(pl.col(unit_var).cast(pl.Utf8, strict=False).str.replace("(?i)(units?|IE)", "U"))
        .otherwise(pl.col(unit_var))
        .alias(unit_var)
    )

    df = df.filter(~pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)ml/"))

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
    """Instantaneous (bolus) drug → /min rate based on duration, then expand.

    Mirrors R's ``aumc_rate_instantaneous`` (callback-itm.R:1196-1224):
    1. ``duration_min := max(1, (stop_var - index_var) in minutes)``
    2. ``val_var := val_var / duration_min``
    3. Append ``"/min"`` to ``unit_var`` if not already present.
    4. Expand from ``index_var`` to ``stop_var``.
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
    """Factory: convert mcg-style drug to units/min via ``mcg_to_units`` factor.

    Mirrors R's ``aumc_rate_units`` (callback-itm.R:1227-1257).  Used for
    insulin-style concepts where a per-rate scale collapses dose ladders.

    Cascade of conversions:
      - ``rate_uom``: ``dag → uur`` (val/24), ``uur → min`` (val/60).
      - ``unit_var``: ``µg → mcg`` (rename), ``mg → mcg`` (val*1000),
        ``mcg → units`` (val * mcg_to_units).
      - For rows where ``rate_uom`` is null: aggregate ``val_var`` per
        (id, index) group and multiply by ``frac = 1 / interval_min``,
        then set ``rate_uom = "min"``.
      - Compose ``unit_var := paste(unit_var, rate_uom, sep="/")``.
      - Expand from ``index_var`` to ``stop_var``.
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

        # null-rate handling: per (id, index) sum val_var * frac; rate_uom = "min"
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

        # rate_uom: dag → uur (val/24), uur → min (val/60)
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

        # unit_var cascade: µg → mcg (rename), mg → mcg (*1000), mcg → units (*factor)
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

        # compose unit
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
