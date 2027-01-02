"""HiRID (High time Resolution ICU Dataset) specific item callbacks."""

from __future__ import annotations

import logging
from datetime import timedelta

import polars as pl

from pricu.core.tables import BinMode, _snap_duration_expr
from pricu.data.callbacks.general import (
    _add_weight_to_df,
    calc_dur,
    repeat_until_stop,
)

logger = logging.getLogger(__name__)

# ``recordstatus`` of the row that ends an infusion, and of a dose given at once
_INFUSION_END = 776
_SINGLE_DOSE = (544, 780)

# An infusion of at most this length counts as a dose given at once
_AT_ONCE = timedelta(minutes=1)

# Digits of a rate. Sums of parts of a dose can miss the last one, which matters at a limit
_DIGITS = 12

_ROUNDED = 'The dictionary entry of this rate needs "exact_time": true, as the times must be exact'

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


def _doses_in(df: pl.DataFrame, val_var: str, unit_var: str, unit: str) -> pl.DataFrame:
    """Leave out the doses that are not in *unit*.

    Their rows stay without a dose, as the time of the next dose starts there. A dose
    of 0 is one in every unit.
    """
    same = (pl.col(unit_var).cast(pl.Utf8) == unit).fill_null(False)
    lost = df.height - int(df.select(same.sum()).item())
    if lost:
        logger.debug("%d of %d doses are not in %s", lost, df.height, unit)
    return df.with_columns(pl.when(same | (pl.col(val_var) == 0)).then(val_var).alias(val_var))


def _rate_by_step(
    df: pl.DataFrame,
    val_var: str,
    grp_var: str | None,
    status_var: str | None,
    index_var: str,
    id_var: str,
    interval: timedelta,
    bin_mode: BinMode,
) -> pl.DataFrame:
    """Turn the doses in *val_var* into one rate per minute for each step.

    A dose is the amount since the previous record of the same infusion, so it is divided
    by the time since then, and the rate applies to this time. A dose at the start of an
    infusion belongs to the time until the next record. Rates of infusions that run at the
    same time are added up. A step gets their mean over the time in which the drug runs.

    A dose given at once is divided by the step and counts in its own step only. This also
    applies to a record without an infusion, to one without any other record, and to an
    infusion of at most one minute.

    Without steps (``BinMode.IRREGULAR``), each record of an infusion gives one row with
    the rate from there to the next row, or 0 if there is none. A dose given at once lasts
    for one interval.
    """
    infusion = [id_var] + ([grp_var] if grp_var and grp_var in df.columns else [])
    at_once = pl.col(infusion[1]).is_null() if len(infusion) > 1 else pl.lit(True)
    if status_var and status_var in df.columns:
        at_once = at_once | pl.col(status_var).is_in(_SINGLE_DOSE).fill_null(False)
    records = [*infusion, "__at_once"]
    dose, time, at_once_col = pl.col(val_var), pl.col(index_var), pl.col("__at_once")
    previous = pl.col("__previous")
    df = (
        df.with_columns(dose.cast(pl.Float64).fill_nan(None), at_once.alias("__at_once"))
        .group_by([*records, index_var])
        # the sum of no doses would be 0
        .agg(pl.when(dose.count() > 0).then(dose.sum()))
        .sort([*records, index_var])
        .with_columns(
            time.shift(1).over(records).alias("__previous"),
            time.shift(-1).is_not_null().over(records).alias("__has_next"),
        )
        .with_columns(
            (~at_once_col & previous.is_null() & pl.col("__has_next")).alias("__first"),
        )
    )
    first, after_first = pl.col("__first"), pl.col("__first").shift(1, fill_value=False)
    at_start = pl.when(after_first).then(dose.shift(1).fill_null(0.0)).otherwise(0.0)
    short = after_first & ~pl.col("__has_next") & (time - previous <= _AT_ONCE)
    df = (
        df.with_columns(dose + at_start, at_once_col | previous.is_null() | short)
        .filter(~first, dose.is_not_null())
        .drop("__first", "__has_next")
    )

    step = interval // timedelta(microseconds=1)
    minutes = pl.lit(60_000_000.0)
    columns, time_type = [id_var, index_var, val_var], df.schema[index_var]
    binned = bin_mode in (BinMode.LEFT, BinMode.RIGHT)
    start, stop = pl.col("__start"), pl.col("__stop")
    once = df.filter(at_once_col).with_columns(
        dose / (step / minutes), _snap_duration_expr(index_var, step, bin_mode)
    )
    runs = df.filter(~at_once_col).with_columns(
        previous.dt.total_microseconds().alias("__start"),
        time.dt.total_microseconds().alias("__stop"),
    )
    runs = runs.select(id_var, dose / ((stop - start) / minutes), "__start", "__stop")
    if not binned:
        since = time.dt.total_microseconds()
        once = once.select(id_var, val_var, since.alias("__start"), (since + step).alias("__stop"))
        runs = pl.concat([runs, once])
    runs = _add_up(runs, val_var, id_var)
    if not binned:
        runs = runs.with_columns(
            dose.fill_null(0.0).round_sig_figs(_DIGITS), start.cast(time_type).alias(index_var)
        )
        return runs.select(columns).sort([id_var, index_var])

    steps = pl.int_ranges(start // step, (stop - 1) // step + 1).alias("__step")
    runs = runs.filter(dose.is_not_null()).with_columns(steps).explode("__step")
    begin = pl.col("__step") * step
    length = pl.min_horizontal(stop, begin + step) - pl.max_horizontal(start, begin)
    runs = (
        runs.with_columns(length.alias("__length"))
        .group_by([id_var, "__step"])
        .agg(
            (dose * pl.col("__length")).sum(),
            pl.col("__length").filter(dose > 0).sum(),
        )
        .with_columns(
            pl.when(pl.col("__length") > 0).then(dose / pl.col("__length")).otherwise(0.0),
            (begin + (step if bin_mode == BinMode.RIGHT else 0)).cast(time_type).alias(index_var),
        )
    )
    both = pl.concat([runs.select(columns), once.select(columns)])
    rates = both.group_by([id_var, index_var]).agg(dose.sum().round_sig_figs(_DIGITS))
    return rates.sort([id_var, index_var])


def _add_up(runs: pl.DataFrame, val_var: str, id_var: str) -> pl.DataFrame:
    """Add up the rates in *val_var* that apply at the same time.

    The time from ``__start`` to ``__stop`` of each rate is cut where another rate of the
    stay starts or stops. Each piece gets the sum of its rates, and null if it has none.
    """
    at = [id_var, "__start"]
    cuts = pl.concat([runs.select(at), runs.select(id_var, pl.col("__stop").alias("__start"))])
    cuts = cuts.unique().sort(at).with_row_index("__piece")
    ends = cuts.select(id_var, pl.col("__start").alias("__stop"), pl.col("__piece").alias("__end"))
    pieces = cuts.with_columns(pl.col("__start").shift(-1).over(id_var).alias("__stop"))
    sums = (
        runs.join(cuts, on=at)
        .join(ends, on=[id_var, "__stop"])
        .select(pl.int_ranges("__piece", "__end").alias("__piece"), val_var)
        .explode("__piece")
        .group_by("__piece")
        .agg(pl.col(val_var).sum())
    )
    pieces = pieces.with_columns(pl.col("__piece").cast(pl.Int64))
    return pieces.join(sums, on="__piece", how="left")


def hirid_rate(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    grp_var: str | None = None,
    env: object = None,
    index_var: str | None = None,
    id_var: str | None = None,
    interval: timedelta | None = None,
    status_var: str | None = None,
    bin_mode: BinMode = BinMode.LEFT,
    exact_time: bool = True,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert pharma doses to rates per minute (:func:`_rate_by_step`).

     Keep the most common unit to avoid summing unlike units, as in R's ``hirid_rate``
    . R divides the doses of a step by the step. Here, a dose
     is divided by the time it was given over. This needs times that are not rounded to
     the step, so the dictionary entry sets ``exact_time``.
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
    if not exact_time:
        raise ValueError(_ROUNDED)

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    unit = None
    if unit_var in raw.columns:
        units = raw[unit_var].cast(pl.Utf8).drop_nulls().value_counts(name="n")
        units = units.sort("n", unit_var, descending=[True, False])
        unit = "" if units.is_empty() else units[unit_var][0]
        raw = raw.clear() if units.is_empty() else _doses_in(raw, val_var, unit_var, unit)

    raw = _rate_by_step(raw, val_var, grp_var, status_var, index_var, id_var, interval, bin_mode)
    return raw if unit is None else raw.with_columns(pl.lit(f"{unit}/min").alias(unit_var))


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
    status_var: str | None = None,
    bin_mode: BinMode = BinMode.LEFT,
    exact_time: bool = True,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert pharma doses to mcg/kg/min.

    Convert mg to µg, keep µg doses and divide by the patient weight, as in R's
    ``hirid_rate_kg``. The rates are those of
    :func:`hirid_rate`, and need ``exact_time`` as well.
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
    if not exact_time:
        raise ValueError(_ROUNDED)

    from pricu.core.tables import IdTable, TsTable

    raw = df.df if isinstance(df, (IdTable, TsTable)) else df

    has_unit = unit_var in raw.columns
    if has_unit:
        is_mg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)^mg$")
        raw = raw.with_columns(
            pl.when(is_mg)
            .then(pl.col(val_var).cast(pl.Float64, strict=False) * 1000)
            .otherwise(pl.col(val_var).cast(pl.Float64, strict=False))
            .alias(val_var),
            pl.when(is_mg).then(pl.lit("\u00b5g")).otherwise(pl.col(unit_var)).alias(unit_var),
        )

        raw = _doses_in(raw, val_var, unit_var, "\u00b5g")

    raw = _rate_by_step(raw, val_var, grp_var, status_var, index_var, id_var, interval, bin_mode)
    raw = _add_weight_to_df(raw, None, env, interval, id_var, assume=assume_weight)
    raw = raw.with_columns(pl.col(val_var) / pl.col("weight").cast(pl.Float64, strict=False))
    if has_unit:
        raw = raw.with_columns(pl.lit("mcg/kg/min").alias(unit_var))
    return raw.drop("weight", strict=False)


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
