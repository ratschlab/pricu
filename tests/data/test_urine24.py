"""Unit tests for the ``urine24`` callback (vectorised grid + rolling window sum).

A straightforward loop implementation (per-patient grid, per-row window sum in
Python) is frozen below as an oracle and compared against the production callback on
seeded random synthetic inputs, plus hand-computed expectations that guard the oracle
and document the per-stay grid (first to last observation). Values are compared with ``rtol=1e-12``
(blockwise window sums vs Python ``sum`` differ in the last bits); everything else must be
equal.

Intentional difference: the id columns keep their input dtype. The loop oracle builds the
grid ids with ``pl.lit(<python scalar>)``, which silently narrows Int64 ids to Int32
(and would raise on a mix of ids that do and do not fit in Int32).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pricu.core.tables import IdTable, TsTable
from pricu.data.callbacks import concept_callbacks as cc
from pricu.data.callbacks.concept_callbacks import collect_dots

H = timedelta(hours=1)
US_PER_H = 3_600_000_000


# ---------------------------------------------------------------------------
# Frozen oracle: loop implementation of urine24
# ---------------------------------------------------------------------------


def urine24_loop_oracle(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    min_win: timedelta = timedelta(hours=12),
) -> TsTable | IdTable | pl.DataFrame:
    """Loop ``urine24`` oracle (per-patient grid + per-row Python window sum)."""
    from pricu.core.tables import TsTable

    res = collect_dots(["urine"], sub_tables, merge=True)

    if not isinstance(res, TsTable):
        # Non-time-series: just rename
        return res.rename({"urine": "urine24"})

    ival = res.interval

    def typed_empty() -> TsTable:
        return TsTable(
            res.df.head(0)
            .drop("urine")
            .with_columns(pl.lit(None, dtype=pl.Float64).alias("urine24")),
            id_vars=res.id_vars,
            index_var=res.index_var,
            interval=ival,
            bin_mode=res.bin_mode,
            validate=False,
        )

    if len(res) == 0:
        return typed_empty()

    # Parameters
    min_steps = int(-(-min_win.total_seconds() // ival.total_seconds()))  # ceiling division
    step_factor = timedelta(hours=24).total_seconds() / ival.total_seconds()

    id_vars = res.id_vars
    idx_var = res.index_var

    filled_parts = []
    for group_key, group_df in res.df.group_by(id_vars, maintain_order=True):
        group_df = group_df.sort(idx_var)

        if len(group_df) == 0:
            continue

        # Get time range
        min_t: timedelta | None = group_df[idx_var].min()  # type: ignore[assignment]
        max_t: timedelta | None = group_df[idx_var].max()  # type: ignore[assignment]

        if min_t is None or max_t is None:
            continue

        # per-stay grid: seq(min, max, step)
        n_steps = int((max_t - min_t) / ival) + 1
        time_grid = [min_t + ival * i for i in range(n_steps)]

        grid_df = pl.DataFrame({idx_var: time_grid})
        # Add id columns
        if isinstance(group_key, tuple):
            for col, val in zip(id_vars, group_key, strict=True):
                grid_df = grid_df.with_columns(pl.lit(val).alias(col))
        else:
            grid_df = grid_df.with_columns(pl.lit(group_key).alias(id_vars[0]))

        # Left join to fill gaps with nulls
        filled = grid_df.join(group_df, on=id_vars + [idx_var], how="left")

        filled_parts.append(filled)

    if not filled_parts:
        return typed_empty()

    filled_df = pl.concat(filled_parts)
    filled_df = filled_df.sort(id_vars + [idx_var])

    window_steps = int(timedelta(hours=24).total_seconds() / ival.total_seconds()) + 1

    # Apply sliding window per patient
    result_parts = []
    for _group_key, group_df in filled_df.group_by(id_vars, maintain_order=True):
        group_df = group_df.sort(idx_var)
        urine_vals = group_df["urine"].to_list()
        n = len(urine_vals)

        urine24_vals: list[float | None] = []
        for i in range(n):
            # Window: [max(0, i - window_steps + 1), i + 1] — closed interval
            start = max(0, i - window_steps + 1)
            window = urine_vals[start : i + 1]
            win_len = len(window)

            if win_len < min_steps:
                urine24_vals.append(None)
            else:
                total = sum(v for v in window if v is not None)
                urine24_vals.append(total * step_factor / win_len)

        result_df = group_df.with_columns(
            pl.Series("urine24", urine24_vals, dtype=pl.Float64)
        ).drop("urine")

        result_parts.append(result_df)

    if not result_parts:
        return typed_empty()

    result_df = pl.concat(result_parts)

    return TsTable(
        result_df,
        id_vars=id_vars,
        index_var=idx_var,
        interval=ival,
        bin_mode=res.bin_mode,
        validate=False,
    )


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------


def make_urine(
    seed: int,
    *,
    n_ids: int = 50,
    interval: timedelta = H,
    max_rows: int = 40,
    null_frac: float = 0.4,
    multi_id: bool = False,
    id_dtype: pl.DataType | type[pl.DataType] = pl.Int64,
    value_dtype: pl.DataType | type[pl.DataType] = pl.Float64,
    dup_times: bool = False,
    extra_col: bool = False,
) -> TsTable:
    """Random urine table on *interval*'s grid.

    Start offsets are drawn from 0..30 intervals, so stays start both at admission and late.
    """
    rng = random.Random(seed)
    step_us = int(interval.total_seconds() * 1_000_000)
    steps = [0, 1, 1, 2, 3, 7] if dup_times else [1, 1, 2, 3, 7]
    rows: list[tuple[Any, ...]] = []
    for i in range(n_ids):
        t = rng.choice([0, 0, rng.randint(0, 30)])
        for _ in range(rng.randint(1, max_rows)):
            t += rng.choice(steps)
            v = None if rng.random() < null_frac else rng.choice([0.0, rng.random() * 300])
            rows.append((7000 + 13 * i, rng.randint(0, 1) if multi_id else 0, t, v, len(rows)))
    rng.shuffle(rows)
    df = pl.DataFrame(
        rows,
        schema={
            "stay_id": pl.Int64,
            "stay2": pl.Int64,
            "t": pl.Int64,
            "urine": pl.Float64,
            "extra": pl.Int64,
        },
        orient="row",
    ).with_columns(
        pl.col("stay_id").cast(id_dtype),
        (pl.col("t") * step_us).cast(pl.Duration("us")),
        pl.col("urine").cast(value_dtype),
    )
    keep = ["stay_id", "t", "urine"]
    ids = ["stay_id"]
    if multi_id:
        keep.insert(1, "stay2")
        ids = ["stay_id", "stay2"]
    if extra_col:
        keep.append("extra")
    return TsTable(df.select(keep), id_vars=ids, index_var="t", interval=interval)


def _as_table(result: TsTable | IdTable | pl.DataFrame) -> TsTable | IdTable:
    """Narrow a callback result: these inputs always keep their id columns."""
    assert isinstance(result, IdTable)
    return result


def _pair(table: TsTable | IdTable, **kwargs: Any) -> tuple[TsTable | IdTable, TsTable | IdTable]:
    sub: dict[str, IdTable | TsTable] = {"urine": table}
    interval = getattr(table, "interval", None)
    return (
        _as_table(cc.urine24(sub, interval=interval, **kwargs)),
        _as_table(urine24_loop_oracle(sub, interval=interval, **kwargs)),
    )


def _assert_equivalent(
    new: TsTable | IdTable, old: TsTable | IdTable, *, id_cols: list[str] | None = None
) -> None:
    """Identical up to the intended id dtype difference and rtol=1e-12 on floats."""
    assert type(new) is type(old)
    id_cols = id_cols if id_cols is not None else new.id_vars
    # old: ids narrowed to Int32 via pl.lit; align to the new (input) dtype first
    old_df = old.df.cast({c: new.df.schema[c] for c in id_cols})
    assert_frame_equal(new.df, old_df, check_exact=False, rel_tol=1e-12, abs_tol=0.0)
    assert new.id_vars == old.id_vars
    if isinstance(new, TsTable):
        assert isinstance(old, TsTable)
        assert new.index_var == old.index_var
        assert new.interval == old.interval
        assert new.bin_mode == old.bin_mode


# ---------------------------------------------------------------------------
# Hand-computed expectations (guard the oracle; document the per-stay grid)
# ---------------------------------------------------------------------------


def _tbl(rows: Sequence[tuple[int, float, float | None]], interval: timedelta = H) -> TsTable:
    """rows = (id, time in intervals..., urine); time is in hours here (float allowed)."""
    df = pl.DataFrame(
        {
            "stay_id": [r[0] for r in rows],
            "t": [timedelta(hours=r[1]) for r in rows],
            "urine": [r[2] for r in rows],
        },
        schema={"stay_id": pl.Int64, "t": pl.Duration("us"), "urine": pl.Float64},
    )
    return TsTable(df, id_vars=["stay_id"], index_var="t", interval=interval, validate=False)


@pytest.mark.parametrize("impl", [cc.urine24, urine24_loop_oracle], ids=["new", "oracle"])
class TestHandComputed:
    def test_constant_urine_gives_24h_rate(self, impl: Callable[..., TsTable | IdTable]) -> None:
        # hours 0..40 with 10 ml every hour: window 25 steps, min_steps 12
        # row i has win_len = min(i + 1, 25); urine24 = 10 * win_len * 24 / win_len = 240
        tbl = _tbl([(1, float(h), 10.0) for h in range(41)])
        out = impl({"urine": tbl}, interval=H).df
        assert out["urine24"].to_list() == [None] * 11 + [240.0] * 30
        assert out.columns == ["stay_id", "t", "urine24"]

    def test_gaps_are_filled_with_null_and_count_in_the_window(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        # observations at 0 and 40 only: grid 0..40 (41 rows); window sum is 10 at
        # rows 0..24 of the window (hour 0 leaves the window at row 25)
        tbl = _tbl([(1, 0.0, 10.0), (1, 40.0, 50.0)])
        out = impl({"urine": tbl}, interval=H).df
        v = out["urine24"].to_list()
        assert len(v) == 41
        assert v[:11] == [None] * 11
        # rows 11..24: sum = 10, win_len = i + 1
        assert v[11] == pytest.approx(10 * 24 / 12)
        assert v[24] == pytest.approx(10 * 24 / 25)
        # rows 25..39: hour 0 has left the window (25 steps: i-24..i)
        assert v[25] == 0.0
        assert v[39] == 0.0
        # row 40: window holds only the 50 ml observation
        assert v[40] == pytest.approx(50 * 24 / 25)

    def test_grid_starts_at_zero(self, impl: Callable[..., TsTable | IdTable]) -> None:
        out = impl({"urine": _tbl([(1, 0.0, 10.0), (1, 30.0, 10.0)])}, interval=H).df
        assert out["t"].to_list() == [timedelta(hours=h) for h in range(31)]

    def test_late_first_value_keeps_the_last_observation(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        # first value at 10 h: the grid is 10..60 h, ending at max, not at max - min = 50 h
        tbl = _tbl([(1, float(h), 5.0) for h in range(10, 61)])
        out = impl({"urine": tbl}, interval=H).df
        assert out["t"].to_list() == [timedelta(hours=h) for h in range(10, 61)]
        assert out["urine24"].to_list()[-1] == pytest.approx(5.0 * 24)

    def test_stay_with_max_below_twice_min_is_kept(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        # min = 10 h, max = 15 h: a grid ending at max - min would be empty
        short = [(1, float(h), 5.0) for h in range(10, 16)]
        other = [(2, float(h), 5.0) for h in range(0, 30)]
        out = impl({"urine": _tbl(short + other)}, interval=H).df
        stay1 = out.filter(pl.col("stay_id") == 1)
        assert stay1["t"].to_list() == [timedelta(hours=h) for h in range(10, 16)]
        assert stay1["urine24"].to_list() == [None] * 6  # window shorter than min_win

    def test_data_before_admission_does_not_extend_the_grid(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        # min = -5 h: the grid ends at max, not at max - min = max + 5 h
        tbl = _tbl([(1, float(h), 10.0) for h in range(-5, 31)])
        out = impl({"urine": tbl}, interval=H).df
        assert out["t"].to_list() == [timedelta(hours=h) for h in range(-5, 31)]
        assert out["urine24"].to_list()[-1] == pytest.approx(10.0 * 24)

    def test_single_observation_gives_one_grid_row(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        out = impl({"urine": _tbl([(1, 10.0, 3.0)])}, interval=H).df
        assert out["t"].to_list() == [timedelta(hours=10)]
        assert out["urine24"].to_list() == [None]  # win_len 1 < min_steps 12

    def test_fractional_negative_start_keeps_the_unaligned_grid(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        # _tbl builds with validate=False, which keeps an index that is not aligned to the
        # interval (a validated TsTable rejects it): the grid steps from the first
        # observation, -0.25 h, so its points are -0.25, 0.75, 1.75, 2.75 h; the
        # observation at 3.5 h is off the grid and ignored.
        tbl = _tbl([(1, -0.25, 1.0), (1, 0.75, 2.0), (1, 1.75, 3.0), (1, 3.5, 4.0)])
        out = impl({"urine": tbl}, interval=H, min_win=H).df
        assert out["t"].to_list() == [timedelta(hours=h) for h in (-0.25, 0.75, 1.75, 2.75)]
        assert out["urine24"].to_list() == pytest.approx([24.0, 36.0, 48.0, 36.0])

    def test_stay_result_does_not_depend_on_other_stays(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        stays = {
            1: [(1, float(h), 4.0) for h in range(0, 40)],
            2: [(2, float(h), 3.0) for h in range(10, 16)],
            3: [(3, float(h), 6.0) for h in range(-4, 25)],
            4: [(4, float(h), 2.0) for h in range(7, 50)],
        }
        key = ["stay_id", "t"]
        together = impl({"urine": _tbl([r for rows in stays.values() for r in rows])}, interval=H)
        for sid, rows in stays.items():
            alone = impl({"urine": _tbl(rows)}, interval=H).df.sort(key)
            part = together.df.filter(pl.col("stay_id") == sid).sort(key)
            assert_frame_equal(part, alone)

    @pytest.mark.parametrize("dtype", [pl.Float64, pl.Int32, pl.Float32])
    def test_empty_time_series_gives_typed_empty(
        self, impl: Callable[..., TsTable | IdTable], dtype: pl.DataType
    ) -> None:
        # Typed-empty guarantee for TsTable input: urine24 is Float64 whatever the
        # (empty) urine column's dtype, so the raw urine column is never just renamed.
        df = _tbl([(1, 0.0, 1.0)]).df.head(0).with_columns(pl.col("urine").cast(dtype))
        empty = TsTable(df, id_vars=["stay_id"], index_var="t", interval=H)
        out = impl({"urine": empty}, interval=H)
        assert isinstance(out, TsTable)
        assert dict(out.df.schema) == {
            "stay_id": pl.Int64,
            "t": pl.Duration("us"),
            "urine24": pl.Float64,
        }
        assert out.df.height == 0
        assert out.interval == H

    def test_stays_without_timestamps_have_no_grid(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        # TsTable drops rows with a null index value (also with validate=False), so a stay
        # whose timestamps are all null has no rows and no grid; other stays are unaffected.
        df = pl.DataFrame(
            {
                "stay_id": [1, 1, 2, 2],
                "t": [timedelta(hours=0), timedelta(hours=30), None, None],
                "urine": [1.0, 1.0, 5.0, 5.0],
            },
            schema={"stay_id": pl.Int64, "t": pl.Duration("us"), "urine": pl.Float64},
        )
        tbl = TsTable(df, id_vars=["stay_id"], index_var="t", interval=H, validate=False)
        out = impl({"urine": tbl}, interval=H)
        assert out.df["stay_id"].unique().to_list() == [1]
        assert out.df["t"].null_count() == 0
        assert out.df["t"].to_list() == [timedelta(hours=h) for h in range(31)]
        only_null = TsTable(
            df.tail(2), id_vars=["stay_id"], index_var="t", interval=H, validate=False
        )
        none = impl({"urine": only_null}, interval=H)
        assert none.df.height == 0
        assert none.df.schema["urine24"] == pl.Float64

    def test_min_win_controls_first_valid_row(self, impl: Callable[..., TsTable | IdTable]) -> None:
        tbl = _tbl([(1, float(h), 1.0) for h in range(30)])
        out = impl({"urine": tbl}, interval=H, min_win=timedelta(hours=3)).df
        assert out["urine24"].to_list() == [None] * 2 + [24.0] * 28

    def test_off_grid_and_late_observations_are_dropped(
        self, impl: Callable[..., TsTable | IdTable]
    ) -> None:
        # grid is 0..40 h (hourly steps from the first observation); an observation
        # at 40.5 h is off-grid and is ignored
        tbl = _tbl([(1, 0.0, 1.0), (1, 40.0, 1.0), (1, 40.5, 99.0)])
        out = impl({"urine": tbl}, interval=H).df
        assert out.height == 41
        # last row: the 25-row window holds only the 1 ml at 40 h (the 99 ml is ignored)
        assert out["urine24"].to_list()[-1] == pytest.approx(1.0 * 24 / 25)


# ---------------------------------------------------------------------------
# Randomised comparison with the oracle
# ---------------------------------------------------------------------------


class TestUrine24MatchesOracle:
    @pytest.mark.parametrize("seed", range(10))
    def test_random_default_params(self, seed: int) -> None:
        new, old = _pair(make_urine(seed))
        assert new.df.height > 0
        _assert_equivalent(new, old)

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize(
        "min_win", [timedelta(0), timedelta(hours=1), timedelta(hours=6), timedelta(hours=24)]
    )
    def test_min_win(self, seed: int, min_win: timedelta) -> None:
        new, old = _pair(make_urine(20 + seed), min_win=min_win)
        _assert_equivalent(new, old)

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize(
        "interval", [timedelta(minutes=30), timedelta(minutes=15), timedelta(hours=2)]
    )
    def test_other_intervals(self, seed: int, interval: timedelta) -> None:
        new, old = _pair(make_urine(40 + seed, interval=interval, max_rows=120))
        assert new.df.height > 0
        _assert_equivalent(new, old)

    @pytest.mark.parametrize("seed", range(4))
    def test_duplicate_timestamps(self, seed: int) -> None:
        # duplicate (id, t) rows: both rows join onto one grid point and each counts
        # as its own row of the window (window length is in rows, not time)
        new, old = _pair(make_urine(60 + seed, dup_times=True, null_frac=0.2))
        _assert_equivalent(new, old)

    @pytest.mark.parametrize("seed", range(4))
    def test_multi_column_id(self, seed: int) -> None:
        new, old = _pair(make_urine(80 + seed, multi_id=True))
        _assert_equivalent(new, old)

    @pytest.mark.parametrize("seed", range(3))
    def test_extra_columns_are_carried(self, seed: int) -> None:
        new, old = _pair(make_urine(90 + seed, extra_col=True, dup_times=True))
        _assert_equivalent(new, old)
        assert new.df.columns == ["stay_id", "t", "extra", "urine24"]

    def test_temporary_columns_do_not_replace_input_columns(self) -> None:
        base = _tbl([(7, 0, 10.0), (7, 1, None), (7, 2, 20.0)])
        df = base.df.rename({"stay_id": "__blk__", "t": "__pos__"}).with_columns(
            pl.Series("__head__", [11, 12, 13]),
            pl.Series("__tail__", [21, 22, 23]),
            pl.Series("__total__", [31, 32, 33]),
            pl.Series("__win_len__", [41, 42, 43]),
            pl.Series("__lo__", [51, 52, 53]),
            pl.Series("__hi__", [61, 62, 63]),
            pl.Series("__n__", [71, 72, 73]),
            pl.Series("__k__", [81, 82, 83]),
        )
        table = TsTable(df, id_vars=["__blk__"], index_var="__pos__", interval=H)
        new, old = _pair(table, min_win=H)
        _assert_equivalent(new, old)
        assert isinstance(new, TsTable)
        assert new.df.columns == [*df.columns[:2], *df.columns[3:], "urine24"]
        for col in df.columns:
            if col != "urine":
                assert new.df[col].to_list() == df[col].to_list()

    @pytest.mark.parametrize("ival_min", [60, 30])
    def test_grid_size_boundaries(self, ival_min: int) -> None:
        """Stays whose span ``max - min`` sits at, just below and just above whole intervals.

        Grid points = floor((max - min) / ival) + 1: a span of a whole interval adds one point,
        a fraction of an interval adds none, and a single observation gives one point.
        """
        ival = timedelta(minutes=ival_min)
        rng = random.Random(ival_min)
        rows: list[tuple[int, float, float | None]] = []
        step_h = ival_min / 60
        pid = 0
        for min_h in (-3.0, 0.0, 3.0, 10.0):
            for d_steps in range(0, 8):
                for frac in (0.0, 0.5):  # whole and half intervals above the cut-off
                    pid += 1
                    hi = min_h + (d_steps + frac) * step_h
                    for t in sorted({min_h, hi, (min_h + hi) / 2}):
                        rows.append((pid, t, rng.choice([None, 1.0, 20.0])))
        tbl = _tbl(rows, interval=ival)
        new, old = _pair(tbl)
        assert new.df["stay_id"].n_unique() == pid  # no stay is dropped
        _assert_equivalent(new, old)

    @pytest.mark.parametrize("null_frac", [0.0, 1.0])
    def test_no_nulls_and_all_nulls(self, null_frac: float) -> None:
        new, old = _pair(make_urine(100, null_frac=null_frac))
        _assert_equivalent(new, old)

    def test_single_row_groups(self) -> None:
        tbl = _tbl([(i, 5.0 + i, 1.0) for i in range(10)] + [(99, 0.0, 2.0)])
        new, old = _pair(tbl)
        _assert_equivalent(new, old)

    def test_late_stays_only(self) -> None:
        # every stay starts late and is short (max < 2 * min): all stays have a grid
        tbl = _tbl([(i, 20.0 + h, 1.0) for i in range(5) for h in range(4)])
        new, old = _pair(tbl)
        assert new.df["stay_id"].n_unique() == 5
        assert new.df.height == 20
        _assert_equivalent(new, old)

    def test_empty_input(self) -> None:
        tbl = _tbl([(1, 0.0, 1.0)])
        empty = TsTable(tbl.df.head(0), id_vars=["stay_id"], index_var="t", interval=H)
        new, old = _pair(empty)
        _assert_equivalent(new, old)

    def test_non_time_series_input_is_renamed(self) -> None:
        tbl = IdTable(pl.DataFrame({"stay_id": [1, 2], "urine": [5.0, 6.0]}), id_vars=["stay_id"])
        new, old = _pair(tbl)
        assert new.df.columns == ["stay_id", "urine24"]
        _assert_equivalent(new, old)

    @pytest.mark.parametrize("dtype", [pl.Int64, pl.Int32, pl.Float32])
    def test_non_float64_urine_column(self, dtype: pl.DataType) -> None:
        tbl = make_urine(110, value_dtype=dtype, null_frac=0.3)
        tbl = TsTable(
            tbl.df.with_columns(pl.col("urine").round(0).cast(dtype)),
            id_vars=["stay_id"],
            index_var="t",
            interval=H,
            validate=False,
        )
        new, old = _pair(tbl)
        assert new.df.schema["urine24"] == pl.Float64
        _assert_equivalent(new, old)

    def test_nan_and_inf_values(self) -> None:
        nan, inf = float("nan"), float("inf")
        vals: list[float | None] = [1.0, nan, 2.0, None, inf, 3.0] + [4.0] * 40
        tbl = _tbl([(1, float(h), v) for h, v in enumerate(vals)])
        new, old = _pair(tbl)
        # NaN windows must agree (and recover once the NaN/inf has left the window)
        _assert_equivalent(new, old)

    def test_large_dynamic_range_stays_within_rtol(self) -> None:
        rng = random.Random(5)
        vals = [rng.choice([0.0, 1e-3, 5.0, 3000.0, 123456.789]) for _ in range(400)]
        tbl = _tbl([(1, float(h), v) for h, v in enumerate(vals)])
        new, old = _pair(tbl)
        _assert_equivalent(new, old)

    def test_long_stay(self) -> None:
        # one patient, 3000 hourly rows: running-sum drift must stay below rtol
        rng = random.Random(6)
        rows = [(1, float(h), rng.choice([None, 0.0, rng.random() * 400])) for h in range(3000)]
        new, old = _pair(_tbl(rows))
        _assert_equivalent(new, old)


class TestUrine24IdDtype:
    """The one intended change: id dtype is the input dtype (old: pl.lit -> Int32)."""

    @pytest.mark.parametrize("dtype", [pl.Int64, pl.Int32, pl.Int16, pl.UInt32])
    def test_id_dtype_preserved(self, dtype: pl.DataType) -> None:
        tbl = make_urine(120, id_dtype=dtype)
        new, old = _pair(tbl)
        assert new.df.schema["stay_id"] == dtype
        _assert_equivalent(new, old)

    def test_old_behaviour_documented(self) -> None:
        new, old = _pair(make_urine(121, id_dtype=pl.Int64))
        assert new.df.schema["stay_id"] == pl.Int64
        assert old.df.schema["stay_id"] == pl.Int32  # accidental narrowing, not preserved

    def test_string_ids_identical(self) -> None:
        tbl = make_urine(122)
        tbl = TsTable(
            tbl.df.with_columns(
                pl.concat_str(pl.lit("p"), pl.col("stay_id").cast(pl.String)).alias("stay_id")
            ),
            id_vars=["stay_id"],
            index_var="t",
            interval=H,
            validate=False,
        )
        new, old = _pair(tbl)
        assert new.df.schema["stay_id"] == pl.String
        assert_frame_equal(new.df, old.df, check_exact=False, rel_tol=1e-12, abs_tol=0.0)

    def test_ids_above_int32_work(self) -> None:
        # the loop oracle mixes Int32 (small ids) and Int64 (large ids) frames in pl.concat
        base = make_urine(123, n_ids=10)
        df = base.df.with_columns(
            pl.when(pl.col("stay_id") % 2 == 0)
            .then(pl.col("stay_id") + 5_000_000_000)
            .otherwise(pl.col("stay_id"))
            .alias("stay_id")
        )
        tbl = TsTable(df, id_vars=["stay_id"], index_var="t", interval=H, validate=False)
        out = _as_table(cc.urine24({"urine": tbl}, interval=H))
        assert out.df.schema["stay_id"] == pl.Int64
        assert out.df.height > 0


class TestDownstreamSofaRenal:
    """``sofa_renal`` (the consumer of urine24) is unchanged whether urine24 comes from the
    vectorised callback or from the frozen loop, including the id-dtype difference."""

    @pytest.mark.parametrize("seed", range(5))
    def test_sofa_renal_unchanged(self, seed: int) -> None:
        urine = make_urine(200 + seed, n_ids=80, max_rows=60, null_frac=0.5)
        new_u24, old_u24 = _pair(urine)
        assert new_u24.df.schema["stay_id"] == pl.Int64
        assert old_u24.df.schema["stay_id"] == pl.Int32  # the dtype the merge has to reconcile

        rng = random.Random(seed)
        ids = urine.df["stay_id"].unique().to_list()
        crea_rows = [
            (i, rng.randint(0, 60), rng.choice([0.6, 1.0, 1.5, 2.5, 4.0, 6.0]))
            for i in ids
            for _ in range(rng.randint(0, 6))
        ]
        crea_df = (
            pl.DataFrame(
                crea_rows,
                schema={"stay_id": pl.Int64, "t": pl.Int64, "crea": pl.Float64},
                orient="row",
            )
            .unique(["stay_id", "t"], maintain_order=True)
            .with_columns((pl.col("t") * US_PER_H).cast(pl.Duration("us")))
        )
        crea = TsTable(crea_df, id_vars=["stay_id"], index_var="t", interval=H)

        out_new = cc.sofa_renal({"crea": crea, "urine24": new_u24}, interval=H)
        out_old = cc.sofa_renal({"crea": crea, "urine24": old_u24}, interval=H)
        assert out_new.df.height > 0
        assert out_new.df["sofa_renal"].n_unique() > 2  # all score bands are exercised
        # a full outer join gives no row-order guarantee: compare in key order
        keys = ["stay_id", "t"]
        assert_frame_equal(out_new.df.sort(keys), out_old.df.sort(keys), check_exact=True)
