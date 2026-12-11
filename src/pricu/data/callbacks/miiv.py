"""MIMIC-IV item callbacks.

Ports the MIIV drug-rate expansion, ICU death determination and ICD code
version filter from R's callback-itm.R.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from pricu.data.callbacks.general import CallbackFn, _add_weight_to_df, _expand_df


def miiv_rate_no_weight(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    unit_var: str | None = None,
    stop_var: str | None = None,
    weight_var: str | None = None,
    index_var: str | None = None,
    interval: timedelta | None = None,
    id_var: str | None = None,
    dose_var: str | None = None,
    doseunit_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Reverse /kg/ weight normalisation, then expand from index to stop_var.

    Mirrors R's ``miiv_rate_no_weight()``.
    """
    if df is None or val_var is None or stop_var is None or index_var is None:
        return df
    if stop_var not in df.columns or index_var not in df.columns:
        return df
    if interval is None or id_var is None:
        return df

    # Optional: compute rate from dose if val_var is null
    if (
        dose_var
        and doseunit_var
        and dose_var in df.columns
        and doseunit_var in df.columns
        and unit_var
        and unit_var in df.columns
    ):
        # duration in minutes (at least 1)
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
        # Drop rows where doseunit_var == "dose"
        df = df.filter(pl.col(doseunit_var) != "dose")

    # Add weight (either from column or from concept)
    df = _add_weight_to_df(df, weight_var, env=kwargs.get("env"), interval=interval, id_var=id_var)
    actual_weight_col = weight_var or "weight"

    # Where unit_var contains /kg/: multiply by weight, remove /kg/
    if unit_var and unit_var in df.columns and actual_weight_col in df.columns:
        has_kg = pl.col(unit_var).cast(pl.Utf8, strict=False).str.contains("(?i)/kg/")
        remove_kg = pl.col(unit_var).str.replace("/kg/", "/", literal=True)
        df = df.with_columns(
            pl.when(has_kg)
            .then(pl.col(val_var).cast(pl.Float64, strict=False) * pl.col(actual_weight_col))
            .otherwise(pl.col(val_var))
            .alias(val_var),
            pl.when(has_kg).then(remove_kg).otherwise(pl.col(unit_var)).alias(unit_var),
        )

    # Expand from index to stop_var
    step_us = int(interval.total_seconds() * 1_000_000)
    keep_cols = [c for c in [id_var, index_var, val_var, unit_var] if c and c in df.columns]
    return _expand_df(df, [id_var], index_var, stop_var, step_us, keep_cols)


def miiv_death_icu(
    df: pl.DataFrame | None,
    val_var: str | None = None,
    env: object = None,
    id_var: str | None = None,
    **kwargs: object,
) -> pl.DataFrame | None:
    """Determine if death occurred in the ICU using MIIV transfers table.

    Mirrors R's ``miiv_death_icu()`` → ``mi_death_icu()``.

    The transfers table has ``hadm_id`` but not ``stay_id``, so we use
    ``hadm_id`` for the transfers operations and map back to ``stay_id``
    via icustays.
    """
    if df is None or val_var is None or env is None or id_var is None:
        return df

    icustays_df = env["icustays"].df  # type: ignore[index]
    icu_wards: list[str] = sorted(icustays_df["first_careunit"].drop_nulls().unique().to_list())

    transfers_df = env["transfers"].df  # type: ignore[index]
    if "careunit" not in transfers_df.columns or "eventtype" not in transfers_df.columns:
        raise ValueError(
            "miiv_death_icu: the transfers table lacks the careunit/eventtype "
            "columns; the import is incomplete or broken"
        )

    transfer_id = "hadm_id" if "hadm_id" in transfers_df.columns else id_var

    # ricu loads the transfers as a time series indexed by ``intime``, so the
    # "next row is the discharge" test runs in time order; without it the stored
    # row order would decide.
    if "intime" not in transfers_df.columns:
        raise ValueError(
            "miiv_death_icu: the transfers table lacks the intime column needed to order "
            "the transfers; the import is incomplete or broken"
        )
    transfers_sorted = transfers_df.sort([transfer_id, "intime"])

    # The row before the discharge names the last ward (R: lead(eventtype) == "discharge").
    # ricu shifts across the whole table and groups by admission afterwards. Here the
    # shift stays within each admission, so an admission never sees the next one's rows.
    last_ward = (
        transfers_sorted.with_columns(
            pl.col("eventtype").shift(-1).over(transfer_id).alias("__next_event")
        )
        .filter(pl.col("__next_event") == "discharge")
        .select([transfer_id, pl.col("careunit").alias("__last_ward")])
        .unique(subset=[transfer_id], keep="last")
    )

    # As in ricu's ``mi_death_icu``: an admission is cleared when its last ward
    # (the transfer row before the discharge) is not an ICU ward, a missing ward
    # name counting as not ICU. An admission without such a transfer row is not
    # cleared and keeps its hospital death flag.
    non_icu = last_ward.filter(
        ~pl.col("__last_ward").is_in(pl.Series(icu_wards).implode()).fill_null(False)
    ).select(transfer_id)

    # Map transfer_id → id_var if they differ (hadm_id → stay_id)
    if transfer_id != id_var:
        if transfer_id in icustays_df.columns and id_var in icustays_df.columns:
            mapping = icustays_df.select([transfer_id, id_var]).unique()
            non_icu_ids = (
                non_icu.join(mapping, on=transfer_id, how="inner").select(id_var).to_series()
            )
        else:
            raise ValueError(
                f"miiv_death_icu: the icustays table lacks {transfer_id!r} or {id_var!r}, "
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

    # Always apply is_true(dat == 1): NULL → FALSE, 0 → FALSE, 1 → TRUE.
    df = df.with_columns(
        (pl.col(val_var).is_not_null() & (pl.col(val_var).cast(pl.Int32, strict=False) == 1)).alias(
            val_var
        )
    )

    return df


def miiv_icd_code_version_filter(target_version: int = 9) -> CallbackFn:
    """Filter ICD codes by version, then drop the version column.

    Ports R's ``miiv_icd_code_version_filter``.
    """
    from pricu.core.tables import IdTable, TsTable, WinTable

    def _cb(
        df: object, val_var: str | None = None, version_var: str | None = None, **kwargs: object
    ) -> object:
        if df is None or version_var is None:
            return df
        raw: pl.DataFrame = df.df if isinstance(df, (IdTable, TsTable, WinTable)) else df  # type: ignore[assignment]
        if version_var not in raw.columns:
            return df
        raw = raw.filter(pl.col(version_var) == target_version)
        raw = raw.drop(version_var)
        return raw

    return _cb
