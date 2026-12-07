"""Downstream equivalence of the vectorised ``merge_ranges`` in ``vaso60``.

``vaso60`` (dobu60, dopa60, epi60, norepi60) is the only caller of
``merge_ranges``. It is run on synthetic ``*_rate`` / ``*_dur`` tables twice: with
the production ``merge_ranges`` and with it swapped for the frozen loop oracle from
``tests/core/test_ts_utils.py``. Outputs must be identical, for Float64-minute and
Duration ``dur`` columns, for the ``max_gap`` values the concept dictionary uses
(positive, zero, negative) and for non-Int64 id dtypes.
"""

from __future__ import annotations

import random
from datetime import timedelta
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pricu.core import ts_utils
from pricu.core.tables import IdTable, TsTable
from pricu.data.callbacks import concept_callbacks as cc
from tests.core.test_ts_utils import merge_ranges_loop_oracle

M = timedelta(minutes=1)
H = timedelta(hours=1)
US_PER_MIN = 60_000_000


def _tables(
    seed: int,
    kind: str,
    n_ids: int = 80,
    id_dtype: pl.DataType | type[pl.DataType] = pl.Int64,
) -> dict[str, IdTable | TsTable]:
    rng = random.Random(seed)
    rate_rows: list[tuple[int, int, float]] = []
    dur_rows: list[tuple[int, int, int]] = []
    for i in range(n_ids):
        for _ in range(rng.randint(0, 30)):
            rate_rows.append((i, rng.randint(0, 300), rng.random()))
        for _ in range(rng.randint(0, 6)):
            dur_rows.append((i, rng.randint(0, 300), rng.choice([0, 30, 60, 90, 300])))
    rate = (
        pl.DataFrame(
            rate_rows,
            schema={"icustay_id": pl.Int64, "t": pl.Int64, "norepi_rate": pl.Float64},
            orient="row",
        )
        .unique(["icustay_id", "t"], maintain_order=True)
        .with_columns(pl.col("icustay_id").cast(id_dtype), pl.col("t") * US_PER_MIN)
    )
    dur = (
        pl.DataFrame(
            dur_rows,
            schema={"icustay_id": pl.Int64, "t": pl.Int64, "norepi_dur": pl.Int64},
            orient="row",
        )
        .unique(["icustay_id", "t"], maintain_order=True)
        .with_columns(pl.col("icustay_id").cast(id_dtype), pl.col("t") * US_PER_MIN)
    )
    rate = rate.with_columns(pl.col("t").cast(pl.Duration("us")))
    if kind == "dur":
        dur = dur.with_columns(
            pl.col("t").cast(pl.Duration("us")),
            (pl.col("norepi_dur") * US_PER_MIN).cast(pl.Duration("us")),
        )
    else:  # Float64 minutes, as produced by the concept pipeline
        dur = dur.with_columns(
            pl.col("t").cast(pl.Duration("us")), pl.col("norepi_dur").cast(pl.Float64)
        )
    return {
        "norepi_rate": TsTable(rate, id_vars=["icustay_id"], index_var="t", interval=M),
        "norepi_dur": TsTable(dur, id_vars=["icustay_id"], index_var="t", interval=M),
    }


def _run_both(
    monkeypatch: pytest.MonkeyPatch, subs: dict[str, IdTable | TsTable], gap: timedelta
) -> tuple[pl.DataFrame, pl.DataFrame]:
    vec_calls: list[int] = []
    orig_vec = ts_utils._merge_ranges_vec

    def spy(*a: Any, **k: Any) -> pl.DataFrame:
        vec_calls.append(1)
        return orig_vec(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(ts_utils, "_merge_ranges_vec", spy)
        new = cc.vaso60(subs, interval=H, max_gap=gap)
    assert vec_calls, "production run did not take the vectorised merge_ranges path"
    with monkeypatch.context() as m:
        m.setattr(ts_utils, "merge_ranges", merge_ranges_loop_oracle)
        old = cc.vaso60(subs, interval=H, max_gap=gap)
    return new.df, old.df


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("kind", ["float", "dur"])
@pytest.mark.parametrize("gap_min", [5, 0, -1])
def test_vaso60_unchanged(
    monkeypatch: pytest.MonkeyPatch, seed: int, kind: str, gap_min: int
) -> None:
    new, old = _run_both(monkeypatch, _tables(seed, kind), gap_min * M)
    assert new.height > 0
    assert_frame_equal(new, old, check_exact=True)


@pytest.mark.parametrize("id_dtype", [pl.Int32, pl.UInt16])
def test_vaso60_unchanged_for_narrow_id_dtypes(
    monkeypatch: pytest.MonkeyPatch, id_dtype: pl.DataType
) -> None:
    new, old = _run_both(monkeypatch, _tables(9, "float", id_dtype=id_dtype), 5 * M)
    assert new.height > 0
    assert new.schema["icustay_id"] == id_dtype
    assert_frame_equal(new, old, check_exact=True)
