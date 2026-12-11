"""Synthetic parity and edge tests for the vectorized sep3 callback.

The oracle below is a frozen loop-based sep3 implementation. Keep it independent
of production when comparing callbacks or injecting it into the full pipeline.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from datetime import timedelta
from typing import Any, Literal

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pricu.core.merge import _rebuild
from pricu.core.tables import IdTable, TsTable
from pricu.data.callbacks import concept_callbacks as cc
from pricu.data.callbacks.concept_callbacks import collect_dots
from pricu.data.callbacks.concept_callbacks._common import _is_true


def sep3_loop_oracle(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    si_lwr: timedelta = timedelta(hours=48),
    si_upr: timedelta = timedelta(hours=24),
    sofa_thresh: int = 2,
) -> TsTable | IdTable:
    """Sepsis-3: SOFA increase >=2 within suspected infection window.

    Steps:
    1. Filter susp_inf to TRUE rows
    2. Define SI window: [SI_time - si_lwr, SI_time + si_upr]
    3. For each SI window, compute delta_sofa = sofa - cummin(sofa)
    4. If delta_sofa >= sofa_thresh at any point → sep3 = TRUE
    5. Take first occurrence per patient
    """
    from pricu.core.tables import TsTable

    cnc = ["sofa", "susp_inf"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    sofa_tbl = tables["sofa"]
    susp_tbl = tables["susp_inf"]

    if len(sofa_tbl) == 0 or len(susp_tbl) == 0:
        proto = sofa_tbl if isinstance(sofa_tbl, TsTable) else susp_tbl
        new_df = proto.df.head(0).select(proto.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("sep3"))
        return _rebuild(proto, new_df)

    assert isinstance(sofa_tbl, TsTable) and isinstance(susp_tbl, TsTable)

    id_vars = sofa_tbl.id_vars
    sofa_idx = sofa_tbl.index_var
    susp_idx = susp_tbl.index_var

    # Filter susp_inf to TRUE
    susp_df = susp_tbl.df.filter(_is_true(pl.col("susp_inf"))).drop("susp_inf")
    if susp_df.height == 0:
        new_df = sofa_tbl.df.head(0).select(sofa_tbl.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("sep3"))
        return _rebuild(sofa_tbl, new_df)

    # Take first SI per patient (si_window="first" is default)
    if susp_idx != sofa_idx:
        susp_df = susp_df.rename({susp_idx: sofa_idx})
    susp_df = susp_df.sort(id_vars + [sofa_idx]).group_by(id_vars, maintain_order=True).first()

    # Define SI windows
    susp_df = susp_df.with_columns(
        (pl.col(sofa_idx) - pl.duration(microseconds=int(si_lwr.total_seconds() * 1e6))).alias(
            "__si_lwr__"
        ),
        (pl.col(sofa_idx) + pl.duration(microseconds=int(si_upr.total_seconds() * 1e6))).alias(
            "__si_upr__"
        ),
    )

    # For each SI window, find SOFA values within and compute delta_cummin
    result_parts = []
    sofa_df = sofa_tbl.df.sort(id_vars + [sofa_idx])

    for si_row in susp_df.iter_rows(named=True):
        # Filter sofa to this patient + window
        id_filter = [pl.col(c) == si_row[c] for c in id_vars]
        time_filter = pl.col(sofa_idx).ge(si_row["__si_lwr__"]) & pl.col(sofa_idx).le(
            si_row["__si_upr__"]
        )
        sofa_window = sofa_df.filter(pl.all_horizontal(id_filter) & time_filter)

        if sofa_window.height == 0:
            continue

        # Compute delta_cummin: sofa - cummin(sofa)
        sofa_vals = sofa_window["sofa"].to_list()
        running_min = float("inf")
        deltas = []
        for v in sofa_vals:
            if v is not None:
                running_min = min(running_min, v)
                deltas.append(v - running_min)
            else:
                deltas.append(None)

        # Check if any delta >= threshold
        if any(d is not None and d >= sofa_thresh for d in deltas):
            # Find first time where delta >= threshold
            for idx, d in enumerate(deltas):
                if d is not None and d >= sofa_thresh:
                    row_data = {c: si_row[c] for c in id_vars}
                    row_data[sofa_idx] = sofa_window[sofa_idx][idx]
                    row_data["sep3"] = True
                    result_parts.append(row_data)
                    break

    if not result_parts:
        new_df = sofa_tbl.df.head(0).select(sofa_tbl.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("sep3"))
        return _rebuild(sofa_tbl, new_df)

    result_df = pl.DataFrame(result_parts)
    # Ensure correct types
    for col in id_vars:
        result_df = result_df.with_columns(pl.col(col).cast(sofa_tbl[col].dtype))
    result_df = result_df.with_columns(pl.col(sofa_idx).cast(sofa_tbl[sofa_idx].dtype))

    # First per patient (already first from the loop, but ensure)
    result_df = result_df.sort(id_vars + [sofa_idx]).group_by(id_vars, maintain_order=True).first()

    return TsTable(
        result_df,
        id_vars=id_vars,
        index_var=sofa_idx,
        interval=sofa_tbl.interval,
        bin_mode=sofa_tbl.bin_mode,
        validate=False,
    )


H = timedelta(hours=1)


def _table(
    ids: list[int],
    times: list[int],
    values: Sequence[object],
    value_col: str,
    *,
    index: str = "time",
    id_col: str = "stay_id",
    value_dtype: pl.DataType | type[pl.DataType] = pl.Float64,
    time_unit: Literal["ns", "us", "ms"] = "us",
    units: dict[str, str] | None = None,
) -> TsTable:
    df = pl.DataFrame(
        {id_col: ids, index: times, value_col: values},
        schema={id_col: pl.Int64, index: pl.Int64, value_col: value_dtype},
    ).with_columns(pl.col(index).cast(pl.Duration(time_unit)))
    return TsTable(
        df,
        id_vars=[id_col],
        index_var=index,
        interval=H,
        units=units,
        validate=False,
        _finalize=False,
    )


def _compare(sofa: TsTable, susp: TsTable, **kwargs: Any) -> TsTable | IdTable:
    subs: dict[str, IdTable | TsTable] = {"sofa": sofa, "susp_inf": susp}
    old = sep3_loop_oracle(subs, **kwargs)
    new = cc.sep3(subs, **kwargs)
    assert type(new) is type(old)
    assert new.id_vars == old.id_vars
    assert new.index_var == old.index_var
    assert new.interval == old.interval
    assert new.bin_mode == old.bin_mode
    assert new.units == old.units
    assert_frame_equal(new.df, old.df, check_exact=True)
    return new


def test_hand_computed_closed_window_and_first_crossing() -> None:
    # SI at hour 50 => [2, 74]. The qualifying delta at hour 74 is included.
    # Patient 2 has a second infection, but only the first window is used.
    sofa = _table(
        [1, 1, 1, 1, 1, 2, 2, 2, 2],
        [h * 3_600_000_000 for h in [-1, 2, 73, 74, 75, 1, 2, 100, 101]],
        [0, 3, 4, 6, 20, 1, 2, 0, 8],
        "sofa",
    )
    susp = _table(
        [1, 2, 2],
        [h * 3_600_000_000 for h in [50, 2, 100]],
        [True, True, True],
        "susp_inf",
        value_dtype=pl.Boolean,
        index="infection_time",
    )
    result = _compare(sofa, susp, sofa_thresh=3)
    assert result.df["stay_id"].to_list() == [1]
    assert result.df["time"].to_list() == [timedelta(hours=74)]


def test_null_nan_infinity_duplicate_times_and_flags() -> None:
    sofa = _table(
        [1] * 9 + [2] * 5,
        [0, 1, 2, 3, 4, 5, 5, 6, 7, 0, 1, 2, 3, 4],
        [
            None,
            float("nan"),
            4.0,
            float("inf"),
            1.0,
            3.0,
            5.0,
            float("-inf"),
            0.0,
            None,
            2.0,
            None,
            0.0,
            2.0,
        ],
        "sofa",
    )
    susp = _table(
        [1, 1, 1, 2],
        [3, 0, 1, 1],
        [None, True, False, True],
        "susp_inf",
        value_dtype=pl.Boolean,
    )
    _compare(sofa, susp, si_lwr=H, si_upr=H, sofa_thresh=2)
    _compare(sofa, susp, si_lwr=H, si_upr=timedelta(microseconds=10), sofa_thresh=0)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize(
    ("si_lwr", "si_upr", "sofa_thresh"),
    [(2 * H, H, 2), (timedelta(0), timedelta(0), 0), (H, 3 * H, 4), (timedelta(hours=-1), H, 1)],
)
def test_randomized_oracle_parity(
    seed: int,
    si_lwr: timedelta,
    si_upr: timedelta,
    sofa_thresh: int,
) -> None:
    rng = random.Random(seed)
    sofa_ids: list[int] = []
    sofa_times: list[int] = []
    sofa_values: list[float | None] = []
    susp_ids: list[int] = []
    susp_times: list[int] = []
    susp_values: list[bool | None] = []
    choices = [None, -2.0, 0.0, 1.0, 2.0, 4.0, 7.0, float("nan"), float("inf"), float("-inf")]
    for patient in range(1, 41):
        for _ in range(rng.randrange(0, 17)):
            sofa_ids.append(patient)
            sofa_times.append(rng.randrange(-4, 15) * 3_600_000_000)
            sofa_values.append(rng.choice(choices))
        for _ in range(rng.randrange(0, 5)):
            susp_ids.append(patient)
            susp_times.append(rng.randrange(-4, 15) * 3_600_000_000)
            susp_values.append(rng.choice([True, False, None]))
    sofa = _table(sofa_ids, sofa_times, sofa_values, "sofa")
    susp = _table(
        susp_ids,
        susp_times,
        susp_values,
        "susp_inf",
        index="infection_time",
        value_dtype=pl.Boolean,
    )
    _compare(sofa, susp, si_lwr=si_lwr, si_upr=si_upr, sofa_thresh=sofa_thresh)


@pytest.mark.parametrize("which", ["sofa", "susp", "no_true", "no_crossing"])
def test_empty_fallbacks_and_metadata(which: str) -> None:
    sofa = _table([1, 1], [0, 3_600_000_000], [1.0, 4.0], "sofa", units={"time": "hours"})
    susp = _table([1], [0], [True], "susp_inf", value_dtype=pl.Boolean)
    if which == "sofa":
        sofa = _table([], [], [], "sofa", units={"time": "hours"})
    elif which == "susp":
        susp = _table([], [], [], "susp_inf", value_dtype=pl.Boolean)
    elif which == "no_true":
        susp = _table([1], [0], [None], "susp_inf", value_dtype=pl.Boolean)
    else:
        susp = _table([1], [20 * 3_600_000_000], [True], "susp_inf", value_dtype=pl.Boolean)
    _compare(sofa, susp, si_lwr=timedelta(0), si_upr=timedelta(0))


def test_two_id_columns_and_distinct_index_names() -> None:
    sofa = _table([1, 1, 1, 2, 2], [0, 1, 2, 0, 1], [0.0, 1.0, 3.0, 1.0, 4.0], "sofa")
    susp = _table(
        [1, 2], [0, 0], [True, True], "susp_inf", value_dtype=pl.Boolean, index="infection_time"
    )
    sofa.df = sofa.df.with_columns(pl.lit("A").alias("ward")).select(
        ["ward", "stay_id", "time", "sofa"]
    )
    susp.df = susp.df.with_columns(pl.lit("A").alias("ward")).select(
        ["ward", "stay_id", "infection_time", "susp_inf"]
    )
    sofa.id_vars = ["ward", "stay_id"]
    susp.id_vars = ["ward", "stay_id"]
    _compare(sofa, susp, si_lwr=timedelta(0), si_upr=H, sofa_thresh=2)


def test_nanosecond_timestamps_use_compatibility_path() -> None:
    sofa = _table([1, 1], [1, 1001], [0.0, 3.0], "sofa", time_unit="ns")
    susp = _table([1], [1], [True], "susp_inf", value_dtype=pl.Boolean, time_unit="ns")
    _compare(sofa, susp, si_lwr=timedelta(0), si_upr=timedelta(microseconds=1))


@pytest.mark.parametrize(
    ("dtype", "values", "threshold"),
    [
        (pl.Int8, [-128, 127], 255),
        (pl.Int16, [-32768, 32767], 65535),
        (pl.Float32, [-1.0, 16_777_216.0], 16_777_217),
        (pl.Int64, [-(2**63), 2**63 - 1], 2**63),
    ],
)
def test_python_numeric_widening(
    dtype: pl.DataType | type[pl.DataType],
    values: list[int | float],
    threshold: int,
) -> None:
    sofa = _table([1, 1], [0, 1], values, "sofa", value_dtype=dtype)
    susp = _table([1], [0], [True], "susp_inf", value_dtype=pl.Boolean)
    result = _compare(
        sofa, susp, si_lwr=timedelta(0), si_upr=timedelta(microseconds=1), sofa_thresh=threshold
    )
    assert result.df["time"].to_list() == [timedelta(microseconds=1)]


def test_new_temporary_delta_name_does_not_replace_id() -> None:
    sofa = _table([1, 1], [0, 1], [0.0, 3.0], "sofa", id_col="__delta_sofa__")
    susp = _table([1], [0], [True], "susp_inf", value_dtype=pl.Boolean, id_col="__delta_sofa__")
    _compare(sofa, susp, si_lwr=timedelta(0), si_upr=timedelta(microseconds=1))


def test_mixed_time_units_and_id_dtypes() -> None:
    # Same physical times in milliseconds and microseconds; the differing ID
    # dtypes take the compatibility branch used by the original scalar filter.
    sofa = _table([1, 1, 1], [0, 3_600_000, 7_200_000], [0.0, 1.0, 3.0], "sofa", time_unit="ms")
    susp = _table([1], [3_600_000_000], [True], "susp_inf", value_dtype=pl.Boolean)
    susp.df = susp.df.with_columns(pl.col("stay_id").cast(pl.Int32))
    result = _compare(sofa, susp, si_lwr=H, si_upr=H)
    assert result.df["time"].to_list() == [timedelta(hours=2)]
    # Matching ID dtypes exercise the vectorized mixed-time-unit comparison.
    susp.df = susp.df.with_columns(pl.col("stay_id").cast(pl.Int64))
    _compare(sofa, susp, si_lwr=H, si_upr=H)


def test_null_id_matches_oracle() -> None:
    sofa = _table([1, 1, 2], [0, 1, 0], [0.0, 3.0, 4.0], "sofa")
    susp = _table([1, 2], [0, 0], [True, True], "susp_inf", value_dtype=pl.Boolean)
    sofa.df = sofa.df.with_columns(
        pl.when(pl.col("stay_id") == 2).then(None).otherwise(pl.col("stay_id")).alias("stay_id")
    )
    susp.df = susp.df.with_columns(
        pl.when(pl.col("stay_id") == 2).then(None).otherwise(pl.col("stay_id")).alias("stay_id")
    )
    with pytest.warns(UserWarning, match="Comparisons with None"):
        _compare(sofa, susp, si_lwr=timedelta(0), si_upr=timedelta(microseconds=1))


@pytest.mark.parametrize("index", ["__si_lwr__", "__si_upr__"])
def test_sofa_index_name_matching_window_bound(index: str) -> None:
    sofa = _table([1, 1, 1], [0, 1, 3], [0.0, 1.0, 3.0], "sofa", index=index)
    susp = _table([1], [0], [True], "susp_inf", value_dtype=pl.Boolean, index="infection_time")
    _compare(sofa, susp, si_lwr=timedelta(0), si_upr=timedelta(microseconds=2))


@pytest.mark.parametrize("threshold", [2**53 + 1, 2**63])
def test_large_integer_threshold_matches_python_comparison(threshold: int) -> None:
    sofa = _table([1, 1], [0, 1], [0.0, float(2**53)], "sofa")
    susp = _table([1], [0], [True], "susp_inf", value_dtype=pl.Boolean)
    result = _compare(
        sofa, susp, si_lwr=timedelta(0), si_upr=timedelta(microseconds=1), sofa_thresh=threshold
    )
    assert result.df.height == 0
