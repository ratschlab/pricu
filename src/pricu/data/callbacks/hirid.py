"""HiRID (High time Resolution ICU Dataset) specific item callbacks."""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from pricu.data.callbacks.general import (
    _add_weight_to_df,
    _expand_intervals_df,
    calc_dur,
)

# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


def hirid_death(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    sub_var: str | None = None,
    env: object = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Check if patient died (discharge_status == "dead").

    Mirrors R's ``hirid_death`` (callback-itm.R:280):
    1. Take last observation per patient
    2. Inner join with ``general`` table rows where discharge_status == "dead"
    3. Set val_var = TRUE
    """
    if df is None or val_var is None or id_var is None or index_var is None:
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    # 1. Last observation per patient (sort by index_var, take last)
    res = raw.sort(index_var).group_by(id_var).last()

    # 2. Load general table, filter to dead patients
    general = env["general"].df  # type: ignore[index]
    dead_ids = general.filter(pl.col("discharge_status") == "dead").select(pl.col("patientid"))

    # 3. Inner join keeps only dead patients
    res = res.join(dead_ids, left_on=id_var, right_on="patientid", how="inner")

    # 4. Set val_var = True, drop discharge_status if present
    res = res.with_columns(pl.lit(True).alias(val_var))
    if "discharge_status" in res.columns:
        res = res.drop("discharge_status")

    return res


# hirid_death_icu is identical to hirid_death in R (HiRID has single care level)
hirid_death_icu = hirid_death


def hirid_rate(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    grp_var: str | None = None,
    env: object = None,
    index_var: str | None = None,
    id_var: str | None = None,
    interval: timedelta | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert pharma doses to per-minute rates and expand intervals.

    Mirrors R's ``hirid_rate`` (callback-itm.R:1105-1127):
    1. Keep only the most common unit
    2. Sum val_var by [meta_vars, grp_var]
    3. Divide by interval in minutes
    4. Expand intervals
    """
    if (
        df is None
        or val_var is None
        or unit_var is None
        or interval is None
        or id_var is None
        or index_var is None
    ):
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    # 1. Most common unit (mode)
    if unit_var in raw.columns:
        unit_counts = raw.group_by(unit_var).len().sort("len", descending=True)
        if unit_counts.height > 0:
            most_common_unit = unit_counts[unit_var][0]
            old_row = raw.height
            raw = raw.filter(pl.col(unit_var) == most_common_unit)
            dif = old_row - raw.height
            if dif > 0:
                import logging

                logging.getLogger(__name__).debug(
                    "hirid_rate: lost %d (%.1f%%) entries due to unexpected units",
                    dif,
                    100 * dif / old_row if old_row > 0 else 0,
                )

    # 2. Sum by meta_vars + grp_var
    meta = [id_var, index_var]
    by_cols = meta + ([grp_var] if grp_var and grp_var in raw.columns else [])
    keep_extra = [unit_var] if unit_var in raw.columns else []
    raw = raw.group_by(by_cols).agg(
        pl.col(val_var).sum(),
        *[pl.col(c).first() for c in keep_extra],
    )

    # 3. Divide by interval in minutes → rate per minute
    frac = 1.0 / (interval.total_seconds() / 60.0)
    raw = raw.with_columns((pl.col(val_var) * frac).alias(val_var))

    # Update unit string
    if unit_var in raw.columns:
        raw = raw.with_columns((pl.col(unit_var).cast(pl.Utf8) + pl.lit("/min")).alias(unit_var))

    # 4. Expand intervals
    keep = [val_var] + ([unit_var] if unit_var in raw.columns else [])
    raw = _expand_intervals_df(raw, id_var, index_var, interval, keep, grp_var)
    raw = raw.filter(pl.col(val_var).is_not_null())

    return raw


def hirid_rate_kg(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    grp_var: str | None = None,
    env: object = None,
    index_var: str | None = None,
    id_var: str | None = None,
    interval: timedelta | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert pharma doses to mcg/kg/min rates and expand intervals.

    Mirrors R's ``hirid_rate_kg`` (callback-itm.R:1078-1103):
    1. Convert mg → µg (multiply by 1000)
    2. Filter to µg only
    3. Sum by [meta_vars, grp_var]
    4. Add weight, divide by weight × interval
    5. Expand intervals
    """
    if (
        df is None
        or val_var is None
        or unit_var is None
        or interval is None
        or id_var is None
        or index_var is None
    ):
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    # 1. mg → µg conversion
    if unit_var in raw.columns:
        is_mg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)^mg$")
        raw = raw.with_columns(
            pl.when(is_mg)
            .then(pl.col(val_var).cast(pl.Float64, strict=False) * 1000)
            .otherwise(pl.col(val_var).cast(pl.Float64, strict=False))
            .alias(val_var),
            pl.when(is_mg).then(pl.lit("\u00b5g")).otherwise(pl.col(unit_var)).alias(unit_var),
        )

    # 2. Filter to µg only
    if unit_var in raw.columns:
        old_row = raw.height
        raw = raw.filter(pl.col(unit_var).cast(pl.Utf8, strict=False) == "\u00b5g")
        dif = old_row - raw.height
        if dif > 0:
            import logging

            logging.getLogger(__name__).debug(
                "hirid_rate_kg: lost %d (%.1f%%) entries due to unexpected units",
                dif,
                100 * dif / old_row if old_row > 0 else 0,
            )

    # 3. Sum by meta_vars + grp_var
    meta = [id_var, index_var]
    by_cols = meta + ([grp_var] if grp_var and grp_var in raw.columns else [])
    raw = raw.group_by(by_cols).agg(
        pl.col(val_var).sum(),
        *[pl.col(c).first() for c in [unit_var] if c in raw.columns],
    )

    # 4. Add weight and divide
    raw = _add_weight_to_df(raw, None, env, interval, id_var)
    frac = 1.0 / (interval.total_seconds() / 60.0)
    raw = raw.with_columns(
        (frac * pl.col(val_var) / pl.col("weight").cast(pl.Float64, strict=False)).alias(val_var)
    )

    # Update unit
    if unit_var in raw.columns:
        raw = raw.with_columns(pl.lit("mcg/kg/min").alias(unit_var))

    # Drop weight column
    if "weight" in raw.columns:
        raw = raw.drop("weight")

    # 5. Expand intervals
    keep = [val_var] + ([unit_var] if unit_var in raw.columns else [])
    raw = _expand_intervals_df(raw, id_var, index_var, interval, keep, grp_var)
    raw = raw.filter(pl.col(val_var).is_not_null())

    return raw


def hirid_duration(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    grp_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Compute duration of treatment episodes.

    Mirrors R's ``hirid_duration`` (callback-itm.R:1309):
    ``calc_dur(x, val_var, index_var, index_var, grp_var)``
    """
    if df is None or val_var is None or index_var is None or id_var is None:
        return df
    return calc_dur(df, val_var, index_var, index_var, grp_var, [id_var], index_var)


def hirid_urine(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    id_var: str | None = None,
    index_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert cumulative urine output to differential (per-interval).

    Mirrors R's ``hirid_urine`` (callback-itm.R:1381-1392):
    1. Compute diff of consecutive val_var values per patient
    2. Set negative diffs to 0 (reset events)
    3. Set unit_var to "mL"
    """
    if df is None or val_var is None or id_var is None:
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    # Sort by id and time
    sort_cols = [id_var]
    if index_var and index_var in raw.columns:
        sort_cols.append(index_var)
    raw = raw.sort(sort_cols)

    # Compute diff: current - previous within each patient
    # R: res <- c(x[1L], diff(x)); res[res < 0] <- 0
    prev = pl.col(val_var).shift(1).over(id_var)
    diff_val = pl.col(val_var) - prev
    # First value per patient: keep as-is (no previous value)
    is_first = prev.is_null()
    raw = raw.with_columns(
        pl.when(is_first)
        .then(pl.col(val_var))
        .otherwise(pl.when(diff_val < 0).then(0.0).otherwise(diff_val))
        .alias(val_var)
    )

    # Set unit
    if unit_var and unit_var in raw.columns:
        raw = raw.with_columns(pl.lit("mL").alias(unit_var))

    return raw


def hirid_vent(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    interval: timedelta | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Compute ventilation episode durations with gap tolerance.

    Mirrors R's ``hirid_vent`` (callback-itm.R:1572-1582):
    Uses padded_capped_diff with 4h tolerance and 12h max gap to determine
    episode durations, then converts to win_tbl format.
    """
    if df is None or id_var is None or index_var is None:
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    # Sort by patient and time
    raw = raw.sort([id_var, index_var])

    # padded_capped_diff: for each obs, compute gap to next obs within patient
    # pad = 4 hours (tolerance for last obs), cap = 12 hours (max gap)
    pad = timedelta(hours=4)
    cap = timedelta(hours=12)

    # Convert to the time unit used by the index_var (Duration)
    pad_us = int(pad.total_seconds() * 1_000_000)
    cap_us = int(cap.total_seconds() * 1_000_000)

    # Next observation time within patient
    next_idx = pl.col(index_var).shift(-1).over(id_var)
    diff = next_idx - pl.col(index_var)

    # R's padded_capped_diff(x, final=4h, max=12h):
    #   res <- c(diff(x), final);  res[res > max] <- final
    # i.e. the last obs *and* any gap larger than `max` both get `final`
    # (= pad = 4h). A gap above `max` means the episode ended, so the obs
    # before it covers a trailing 4h window, not the whole gap. Using `cap`
    # here instead would overstate ventilation (and the GCS sedation
    # imputation that depends on it).
    dur = (
        pl.when(diff.is_null())
        .then(pl.duration(microseconds=pad_us))
        .when(diff.dt.total_microseconds() > cap_us)
        .then(pl.duration(microseconds=pad_us))
        .otherwise(diff)
    )

    raw = raw.with_columns(dur.alias("dur_var"))

    # Keep as win_tbl format: [id_var, index_var, val_var, dur_var]
    if val_var and val_var in raw.columns:
        pass  # val_var already present
    return raw
