"""HiRID (High time Resolution ICU Dataset) specific item callbacks."""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from pricu.data.callbacks.general import (
    _add_weight_to_df,
    _expand_intervals_df,
    calc_dur,
    repeat_until_stop,
)

# ``recordstatus`` of the row that ends an infusion
_INFUSION_END = 776

# ---------------------------------------------------------------------------
# Apache admission type lookup tables (from callback-itm.R)
# ---------------------------------------------------------------------------

_APACHE_II_MAP: dict[str, str] = {
    "98": "Cardiovascular",
    "99": "Respiratory",
    "100": "Gastrointestinal",
    "101": "Neurologic",
    "102": "Other medical diseases",
    "106": "Other medical diseases",
    "103": "Trauma not surgical",
    "104": "Metabolic/Endocrinology",
    "105": "Hematologic",
    "107": "(Cardio)vascular surgical",
    "108": "Respiratory surgical",
    "109": "Gastrointestinal surgical",
    "110": "Neurologic surgical",
    "111": "Trauma surgical",
    "112": "Renal surgical",
    "113": "Other surgical",
    "114": "Other surgical",
}

_APACHE_IV_MAP: dict[str, str] = {
    "190": "Cardiovascular",
    "191": "Respiratory",
    "192": "Gastrointestinal",
    "193": "Neurologic",
    "197": "Other medical diseases",
    "198": "Other medical diseases",
    "206": "Other medical diseases",
    "194": "Trauma not surgical",
    "195": "Metabolic/Endocrinology",
    "196": "Hematologic",
    "199": "(Cardio)vascular surgical",
    "200": "Respiratory surgical",
    "201": "Gastrointestinal surgical",
    "202": "Neurologic surgical",
    "203": "Trauma surgical",
    "204": "Renal surgical",
    "205": "Other surgical",
}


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
    """Flag the last observation per patient for deaths recorded in ``general``.

    Keep patients whose ``discharge_status`` is ``"dead"`` and set ``val_var``
    to ``True``, as in R's ``hirid_death``.
    """
    if df is None or val_var is None or id_var is None or index_var is None:
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    res = raw.sort(index_var).group_by(id_var).last()

    general = env["general"].df  # type: ignore[index]
    dead_ids = general.filter(pl.col("discharge_status") == "dead").select(pl.col("patientid"))

    res = res.join(dead_ids, left_on=id_var, right_on="patientid", how="inner")

    res = res.with_columns(pl.lit(True).alias(val_var))
    if "discharge_status" in res.columns:
        res = res.drop("discharge_status")

    return res


# hirid_death_icu is identical to hirid_death in R (HiRID has single care level)
hirid_death_icu = hirid_death


def hirid_admission_type(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    sub_var: str | None = None,
    env: object = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Map Apache II/IV diagnosis codes to admission type categories.

    Mirrors R's ``hirid_admission_type``:
    1. Group by id_var, take last value
    2. Map based on sub_var: 9990002 → Apache II map, 9990004 → Apache IV map
    """
    if df is None or val_var is None or sub_var is None or id_var is None:
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    # Group by id_var and take last row (R: dt_gforce "last")
    res = raw.group_by(id_var).last()

    # Map values based on sub_var (9990002 = Apache II, 9990004 = Apache IV)
    # Values are Float64 (e.g. 98.0) — cast to Int64 first to get "98" not "98.0"
    val_str = pl.col(val_var).cast(pl.Int64, strict=False).cast(pl.Utf8, strict=False)
    sub_col = pl.col(sub_var)

    # Build combined mapping: when sub_var == 9990002 use apache_ii, etc.
    mapped = (
        pl.when(sub_col == 9990002)
        .then(val_str.replace_strict(_APACHE_II_MAP, default="Other"))
        .when(sub_col == 9990004)
        .then(val_str.replace_strict(_APACHE_IV_MAP, default="Other"))
        .otherwise(pl.lit("Other"))
    )
    res = res.with_columns(mapped.alias(val_var))

    return res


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

    Keep the most common unit to avoid summing unlike units. Sum ``val_var``
    by ``[meta_vars, grp_var]``, divide by the interval in minutes, then
    expand, as in R's ``hirid_rate``.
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

    meta = [id_var, index_var]
    by_cols = meta + ([grp_var] if grp_var and grp_var in raw.columns else [])
    keep_extra = [unit_var] if unit_var in raw.columns else []
    raw = raw.group_by(by_cols).agg(
        pl.col(val_var).sum(),
        *[pl.col(c).first() for c in keep_extra],
    )

    frac = 1.0 / (interval.total_seconds() / 60.0)
    raw = raw.with_columns((pl.col(val_var) * frac).alias(val_var))

    if unit_var in raw.columns:
        raw = raw.with_columns((pl.col(unit_var).cast(pl.Utf8) + pl.lit("/min")).alias(unit_var))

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
    assume_weight: bool = False,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert pharma doses to mcg/kg/min rates and expand intervals.

    Convert mg to µg and keep µg doses. Sum by ``[meta_vars, grp_var]``,
    divide by patient weight and the interval in minutes, then expand,
    as in R's ``hirid_rate_kg``.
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

    if unit_var in raw.columns:
        is_mg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)^mg$")
        raw = raw.with_columns(
            pl.when(is_mg)
            .then(pl.col(val_var).cast(pl.Float64, strict=False) * 1000)
            .otherwise(pl.col(val_var).cast(pl.Float64, strict=False))
            .alias(val_var),
            pl.when(is_mg).then(pl.lit("\u00b5g")).otherwise(pl.col(unit_var)).alias(unit_var),
        )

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

    meta = [id_var, index_var]
    by_cols = meta + ([grp_var] if grp_var and grp_var in raw.columns else [])
    raw = raw.group_by(by_cols).agg(
        pl.col(val_var).sum(),
        *[pl.col(c).first() for c in [unit_var] if c in raw.columns],
    )

    raw = _add_weight_to_df(raw, None, env, interval, id_var, assume=assume_weight)
    frac = 1.0 / (interval.total_seconds() / 60.0)
    raw = raw.with_columns(
        (frac * pl.col(val_var) / pl.col("weight").cast(pl.Float64, strict=False)).alias(val_var)
    )

    if unit_var in raw.columns:
        raw = raw.with_columns(pl.lit("mcg/kg/min").alias(unit_var))

    if "weight" in raw.columns:
        raw = raw.drop("weight")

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

    Mirrors R's ``hirid_duration``:
    ``calc_dur(x, val_var, index_var, index_var, grp_var)``
    """
    if df is None or val_var is None or index_var is None or id_var is None:
        return df
    return calc_dur(df, val_var, index_var, index_var, grp_var, [id_var], index_var)


def hirid_until_end(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    grp_var: str | None = None,
    status_var: str | None = None,
    index_var: str | None = None,
    id_var: str | None = None,
    interval: timedelta | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Repeat the total dose of an infusion from its first to its last row.

    The start, the end and the dose of an infusion are in different rows with
    the same ``grp_var``. An infusion without an end row keeps its rows, as its
    length is not known, and so do rows without a ``grp_var``.
    """
    if (
        df is None
        or val_var is None
        or grp_var is None
        or status_var is None
        or index_var is None
        or id_var is None
    ):
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df
    infusion = [id_var, grp_var]
    val, time = pl.col(val_var), pl.col(index_var)
    raw = raw.with_columns(
        (
            (pl.col(status_var) == _INFUSION_END).any().over(infusion)
            & pl.col(grp_var).is_not_null()
        ).alias("__ended"),
        pl.int_range(pl.len()).over(infusion).alias("__row"),
    )
    ended = pl.col("__ended")
    raw = (
        raw.with_columns(
            pl.when(ended).then(val.sum().over(infusion)).otherwise(val).alias(val_var),
            pl.when(ended).then(time.min().over(infusion)).otherwise(time).alias(index_var),
            pl.when(ended).then(time.max().over(infusion)).otherwise(time).alias("__stop"),
        )
        .filter(~ended | (pl.col("__row") == 0))
        .drop("__ended", "__row")
    )
    return repeat_until_stop(raw, val_var, "__stop", index_var, interval, id_var)


def hirid_urine(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    id_var: str | None = None,
    index_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert cumulative urine output to per-interval amounts.

    Difference consecutive ``val_var`` values per patient and treat negative
    differences as counter resets with zero output. Set ``unit_var`` to
    ``"mL"``, as in R's ``hirid_urine``.
    """
    if df is None or val_var is None or id_var is None:
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    sort_cols = [id_var]
    if index_var and index_var in raw.columns:
        sort_cols.append(index_var)
    raw = raw.sort(sort_cols, maintain_order=True)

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
    """Compute ventilation episode durations as a ``win_tbl``.

    As in R's ``hirid_vent``, use
    ``padded_capped_diff`` to assign a four-hour duration to the final
    observation and to observations followed by gaps over 12 hours.
    """
    if df is None or id_var is None or index_var is None:
        return df

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    # Of two entries in the same minute (times have no seconds here, as in R), the last one lasts
    # until the next entry. A stable sort keeps them in the row order of the source, as in R.
    raw = raw.sort([id_var, index_var], maintain_order=True)

    pad = timedelta(hours=4)
    cap = timedelta(hours=12)

    # Convert to the time unit used by the index_var (Duration)
    pad_us = int(pad.total_seconds() * 1_000_000)
    cap_us = int(cap.total_seconds() * 1_000_000)

    next_idx = pl.col(index_var).shift(-1).over(id_var)
    diff = next_idx - pl.col(index_var)

    # R's padded_capped_diff(x, final = 4h, max = 12h) computes
    #   res <- c(diff(x), final);  res[res > max] <- final
    # so the last observation and any gap above max both get final (pad). A gap above
    # max ends the episode, so the observation before it covers only a trailing pad
    # window. Using cap instead would overstate ventilation and the GCS sedation
    # imputation that depends on it.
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
