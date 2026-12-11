"""eICU-specific item callbacks.

Ports eICU drug-rate conversions, duration computation, and admission
diagnosis classification from R's callback-itm.R.
"""

from __future__ import annotations

import logging
from datetime import timedelta

import polars as pl

from pricu.data.callbacks.general import (
    CallbackFn,
    _add_weight_to_df,
    _expand_intervals_df,
    calc_dur,
    group_measurements,
    sub_trans,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Series-level transforms specific to eICU
# ---------------------------------------------------------------------------


def eicu_extract_unit(s: pl.Series) -> pl.Series:
    """Extract unit from parenthesised content: 'drug name (unit)' → 'unit'."""
    s = s.cast(pl.Utf8, strict=False)
    # Remove trailing ')'
    s = s.str.replace(r"\)$", "", literal=False)
    # Remove everything up to and including the last '('
    s = s.str.replace(r"^.+\(", "", literal=False)
    # Empty strings → null
    return s.replace("", None)


def eicu_age(s: pl.Series) -> pl.Series:
    """R: as.numeric(ifelse(x == '> 89', 90, x))"""
    return (
        s.to_frame()
        .select(
            pl.when(pl.col(s.name) == "> 89")
            .then(90)
            .otherwise(pl.col(s.name).cast(pl.Float64, strict=False))
            .alias(s.name)
        )
        .to_series()
    )


# ---------------------------------------------------------------------------
# Unit-fixing helper
# ---------------------------------------------------------------------------


def _apply_eicu_fix_units(
    df: pl.DataFrame,
    val_var: str,
    unit_col: str,
    ml_to_mcg: float,
) -> pl.DataFrame:
    """Apply the standard eICU unit conversions to reach mcg/min."""
    conversions = [
        (r"/hr$", lambda s: s / 60, sub_trans(r"/hr$", r"/min")),
        (r"^mg/", lambda s: s * 1000, sub_trans(r"^mg/", r"mcg/")),
        (r"^units/", None, "mcg/kg/min"),  # set val → NA
        (r"^ml/", lambda s: s * ml_to_mcg, sub_trans(r"^ml/", r"mcg/")),
        (r"^nanograms/", lambda s: s / 1000, sub_trans(r"^nanograms/", r"mcg/")),
        (r"^Unknown$", None, "mcg/kg/min"),  # set val → NA
        (r"^ml$", None, "mcg/kg/min"),  # set val → NA
    ]

    for rgx, val_fn, new_unit in conversions:
        pattern = f"(?i){rgx}"
        mask = pl.col(unit_col).cast(pl.Utf8, strict=False).str.contains(pattern)

        if val_fn is None:
            # Set value to null (NA) for this unit
            new_val = pl.when(mask).then(pl.lit(None).cast(pl.Float64)).otherwise(pl.col(val_var))
        else:
            new_val = pl.when(mask).then(val_fn(pl.col(val_var))).otherwise(pl.col(val_var))

        if callable(new_unit):
            new_u = pl.when(mask).then(new_unit(pl.col(unit_col))).otherwise(pl.col(unit_col))
        else:
            new_u = pl.when(mask).then(pl.lit(new_unit)).otherwise(pl.col(unit_col))

        df = df.with_columns(new_val.alias(val_var), new_u.alias(unit_col))

    return df


# ---------------------------------------------------------------------------
# eICU rate callbacks
# ---------------------------------------------------------------------------


def eicu_rate_kg(ml_to_mcg: float) -> CallbackFn:
    """Factory: convert eICU drug rate to mcg/kg/min then expand.

    Mirrors R's ``eicu_rate_kg()``.
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        sub_var: str | None = None,
        weight_var: str | None = None,
        env: object = None,
        index_var: str | None = None,
        interval: timedelta | None = None,
        id_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if (
            df is None
            or val_var is None
            or sub_var is None
            or interval is None
            or id_var is None
            or index_var is None
        ):
            return df
        if sub_var not in df.columns:
            return df

        # Cast value to numeric
        df = df.with_columns(df[val_var].cast(pl.Float64, strict=False).alias(val_var))

        # Add weight
        df = _add_weight_to_df(df, weight_var, env, interval, id_var)
        actual_weight_col = weight_var or "weight"

        # Extract unit from sub_var parenthesised content
        df = df.with_columns(eicu_extract_unit(df[sub_var]).alias("unit_var"))

        # Where unit doesn't have /kg/: divide by weight, add /kg/ to unit
        has_kg = pl.col("unit_var").cast(pl.Utf8, strict=False).str.contains("(?i)/kg/")

        def add_kg(s: pl.Expr) -> pl.Expr:
            return s.str.replace("/", "/kg/", literal=True, n=1)

        df = df.with_columns(
            pl.when(~has_kg)
            .then(pl.col(val_var) / pl.col(actual_weight_col).cast(pl.Float64, strict=False))
            .otherwise(pl.col(val_var))
            .alias(val_var),
            pl.when(~has_kg)
            .then(add_kg(pl.col("unit_var")))
            .otherwise(pl.col("unit_var"))
            .alias("unit_var"),
        )

        # Apply standard unit fixes to reach mcg/kg/min
        df = _apply_eicu_fix_units(df, val_var, "unit_var", ml_to_mcg)

        # Expand intervals (fill forward at each time step)
        # NOTE: keep NA-valued rows through expansion so they participate in
        # diff_to_next calculations (matching R). Filter them out afterwards.
        df = _expand_intervals_df(df, id_var, index_var, interval, [val_var, "unit_var"])
        df = df.filter(pl.col(val_var).is_not_null())

        return df

    return _cb


def eicu_rate_without_kg(
    ml_to_mcg: float,
    per_hour: bool = False,
    return_mg: bool = False,
) -> CallbackFn:
    """Factory: convert eICU drug rate to mcg/min (without /kg normalization).

    Mirrors R's ``eicu_rate_without_kg()``.
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        sub_var: str | None = None,
        weight_var: str | None = None,
        env: object = None,
        index_var: str | None = None,
        interval: timedelta | None = None,
        id_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if (
            df is None
            or val_var is None
            or sub_var is None
            or interval is None
            or id_var is None
            or index_var is None
        ):
            return df
        if sub_var not in df.columns:
            return df

        # Cast to numeric
        df = df.with_columns(df[val_var].cast(pl.Float64, strict=False).alias(val_var))

        # Add weight
        df = _add_weight_to_df(df, weight_var, env, interval, id_var)
        actual_weight_col = weight_var or "weight"

        # Extract unit from sub_var
        df = df.with_columns(eicu_extract_unit(df[sub_var]).alias("unit_var"))

        # Where unit has /kg/: multiply by weight, remove /kg/ from unit
        has_kg = pl.col("unit_var").cast(pl.Utf8, strict=False).str.contains("(?i)/kg/")

        def remove_kg(s: pl.Expr) -> pl.Expr:
            return s.str.replace("/kg/", "/", literal=True)

        df = df.with_columns(
            pl.when(has_kg)
            .then(pl.col(val_var) * pl.col(actual_weight_col).cast(pl.Float64, strict=False))
            .otherwise(pl.col(val_var))
            .alias(val_var),
            pl.when(has_kg)
            .then(remove_kg(pl.col("unit_var")))
            .otherwise(pl.col("unit_var"))
            .alias("unit_var"),
        )

        # Apply standard unit fixes
        df = _apply_eicu_fix_units(df, val_var, "unit_var", ml_to_mcg)

        # Optional: convert mcg/min → mcg/hr
        if per_hour:
            df = df.with_columns(
                (pl.col(val_var) * 60).alias(val_var),
                pl.col("unit_var").str.replace("/min", "/hr", literal=True).alias("unit_var"),
            )

        # Optional: convert mcg → mg
        if return_mg:
            df = df.with_columns(
                (pl.col(val_var) / 1000).alias(val_var),
                pl.col("unit_var").str.replace("mcg", "mg", literal=True).alias("unit_var"),
            )

        # Expand intervals
        # NOTE: keep NA-valued rows through expansion so they participate in
        # diff_to_next calculations (matching R). Filter them out afterwards.
        df = _expand_intervals_df(df, id_var, index_var, interval, [val_var, "unit_var"])
        df = df.filter(pl.col(val_var).is_not_null())

        return df

    return _cb


def eicu_rate_units(
    ml_to_mcg: float,
    mcg_to_units: float,
    per_hour: bool = False,
) -> CallbackFn:
    """Factory: convert eICU drug rate to units/min.

    Mirrors R's ``eicu_rate_units()``.
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        sub_var: str | None = None,
        env: object = None,
        index_var: str | None = None,
        interval: timedelta | None = None,
        id_var: str | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if (
            df is None
            or val_var is None
            or sub_var is None
            or interval is None
            or id_var is None
            or index_var is None
        ):
            return df
        if sub_var not in df.columns:
            return df

        # Cast to numeric
        df = df.with_columns(df[val_var].cast(pl.Float64, strict=False).alias(val_var))

        # Extract unit from sub_var
        df = df.with_columns(eicu_extract_unit(df[sub_var]).alias("unit_var"))

        # Apply conversions: reach units/min
        conversions = [
            (r"/hr$", lambda s: s / 60, sub_trans(r"/hr$", r"/min")),
            (r"^mg/", lambda s: s * 1000, sub_trans(r"^mg/", r"mcg/")),
            (r"/kg/", None, "units/min"),  # set to NA
            (r"^ml/", lambda s: s * ml_to_mcg, sub_trans(r"^ml/", r"mcg/")),
            (r"^mcg/", lambda s: s * mcg_to_units, sub_trans(r"^mcg/", r"units/")),
        ]
        for rgx, val_fn, new_unit in conversions:
            pattern = f"(?i){rgx}"
            mask = pl.col("unit_var").cast(pl.Utf8, strict=False).str.contains(pattern)
            if val_fn is None:
                new_val = (
                    pl.when(mask).then(pl.lit(None).cast(pl.Float64)).otherwise(pl.col(val_var))
                )
            else:
                new_val = pl.when(mask).then(val_fn(pl.col(val_var))).otherwise(pl.col(val_var))
            if callable(new_unit):
                new_u = (
                    pl.when(mask).then(new_unit(pl.col("unit_var"))).otherwise(pl.col("unit_var"))
                )
            else:
                new_u = pl.when(mask).then(pl.lit(new_unit)).otherwise(pl.col("unit_var"))
            df = df.with_columns(new_val.alias(val_var), new_u.alias("unit_var"))

        if per_hour:
            df = df.with_columns(
                (pl.col(val_var) * 60).alias(val_var),
                pl.col("unit_var").str.replace("/min", "/hour", literal=True).alias("unit_var"),
            )

        # Expand intervals — keep NA-valued rows through expansion so they
        # participate in diff_to_next calculations (matching R).
        df = _expand_intervals_df(df, id_var, index_var, interval, [val_var, "unit_var"])
        df = df.filter(pl.col(val_var).is_not_null())
        return df

    return _cb


def eicu_duration(gap_length: timedelta) -> CallbackFn:
    """Factory: compute infusion durations by grouping consecutive measurements.

    Mirrors R's ``eicu_duration()``.
    """

    def _cb(
        df: pl.DataFrame | None,
        val_var: str | None = None,
        index_var: str | None = None,
        id_var: str | None = None,
        interval: timedelta | None = None,
        **kwargs: object,
    ) -> pl.DataFrame | None:
        if df is None or val_var is None or index_var is None or id_var is None or interval is None:
            return df
        df = group_measurements(df, [id_var], index_var, interval, gap_length, "grp_var")
        df = calc_dur(df, val_var, index_var, index_var, "grp_var", [id_var], index_var)
        return df

    return _cb


# ---------------------------------------------------------------------------
# eICU dextrose callbacks
# ---------------------------------------------------------------------------


def eicu_dex_med(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    dur_var: str | None = None,
    interval: timedelta | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Parse eICU dextrose medication doses into an ml/min rate.

    Mirrors R's ``eicu_dex_med()``.
    """
    if df is None or val_var is None or dur_var is None:
        return df
    if val_var not in df.columns or dur_var not in df.columns:
        return df

    # Split val_var by space into dose and unit parts
    df = df.with_columns(
        pl.col(val_var).str.split(" ").list.get(0, null_on_oob=True).alias("__dose_str"),
        pl.col(val_var).str.split(" ").list.get(1, null_on_oob=True).alias("unit_var"),
    )

    # Strip prefix and cast to float
    df = df.with_columns(
        pl.col("__dose_str")
        .str.replace(r"^(.+-|Manual)", "", literal=False)
        .cast(pl.Float64, strict=False)
        .alias(val_var)
    )

    # Where unit_var matches mg/mcg pattern, multiply by 2
    mg_mask = pl.col("unit_var").str.contains(r"(?i)^m?g.*m?", literal=False)
    df = df.with_columns(
        pl.when(mg_mask).then(pl.col(val_var) * 2).otherwise(pl.col(val_var)).alias(val_var)
    )

    # If dur_var <= 0, set to 1 minute
    df = df.with_columns(
        pl.when(pl.col(dur_var).dt.total_microseconds() <= 0)
        .then(pl.duration(minutes=1))
        .otherwise(pl.col(dur_var))
        .alias(dur_var)
    )

    # Filter: dur_var <= 12 hours
    df = df.filter(pl.col(dur_var) <= pl.duration(hours=12))
    if df.is_empty():
        return df

    # rate = dose / dur_minutes * 5, in ml/min: R's ``get(val_var) /
    # as.double(get(dur_var)) * 5`` with dur_var in minutes. The dex concept
    # (unt_cncpt) converts ml/min to its unit ml/hr (x 60) in align_units.
    dur_minutes = pl.col(dur_var).dt.total_microseconds() / 60_000_000.0
    df = df.with_columns(
        (pl.col(val_var) / dur_minutes * 5).alias(val_var),
        pl.lit("ml/min").alias("unit_var"),
    )
    return df.drop("__dose_str", strict=False)


def eicu_dex_inf(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    interval: timedelta | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Convert eICU dextrose infusion rate, add dur_var = interval.

    Mirrors R's ``eicu_dex_inf()``.
    """
    if df is None or val_var is None or interval is None:
        return df

    updates = [pl.col(val_var).cast(pl.Float64, strict=False).alias(val_var)]
    updates.append(pl.lit(interval).alias("dur_var"))
    updates.append(pl.lit("ml/hr").alias("unit_var"))
    return df.with_columns(updates)


# ---------------------------------------------------------------------------
# eICU admission diagnosis
# ---------------------------------------------------------------------------


def eicu_adx(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Classify eICU admission diagnosis paths into med/surg/other.

    Ports R's ``eicu_adx`` (callback-itm.R:475-490).

    Splits ``admitdxpath`` by ``|``, keeps rows where the 2nd element is
    ``"All Diagnosis"``, then maps:
    - 5th element in (Genitourinary, Transplant) → "other"
    - 3rd element == "Operative" → "surg"
    - else → "med"
    """
    if df is None or val_var is None or val_var not in df.columns:
        return df

    # Split path strings into lists
    parts = df[val_var].str.split("|")

    # Filter: keep rows where element[1] (0-indexed) == "All Diagnosis"
    keep_mask = parts.list.get(1) == "All Diagnosis"
    df = df.filter(keep_mask)
    parts = parts.filter(keep_mask)

    # Map based on element[4] and element[2] (0-indexed)
    elem5 = parts.list.get(4)
    elem3 = parts.list.get(2)

    cats = (
        pl.when(elem5.is_in(["Genitourinary", "Transplant"]))
        .then(pl.lit("other"))
        .when(elem3 == "Operative")
        .then(pl.lit("surg"))
        .otherwise(pl.lit("med"))
    )

    return df.with_columns(cats.alias(val_var))
