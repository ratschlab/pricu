"""Unit tests for ``pricu.core.ts_utils`` fast paths.

``slide`` with a pure ``locf`` map and ``merge_ranges`` have vectorised
implementations. To check that they behave exactly like straightforward
per-row / per-group Python loops, those loops are kept below as *oracles* and
compared against the production code on seeded random synthetic inputs
(duplicate timestamps, nulls, int/float/string columns, ...). A few
hand-computed expectations guard the oracles themselves.
"""

from __future__ import annotations

import bisect
import random
from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import Any, Literal

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pricu.core import ts_utils
from pricu.core.tables import TsTable
from pricu.core.ts_utils import locf, max_or_na, merge_ranges, slide

H = timedelta(hours=1)
US_PER_H = 3_600_000_000


# ---------------------------------------------------------------------------
# Oracle: slide() per-row loop (the general slow path)
# ---------------------------------------------------------------------------


def slide_loop_oracle(
    x: TsTable,
    agg_map: Mapping[str, Callable[[pl.Series], Any]],
    before: timedelta,
    after: timedelta = timedelta(0),
    *,
    full_window: bool = False,
    left_closed: bool = True,
    right_closed: bool = True,
) -> TsTable:
    """Per-row Python loop with bisect, matching ``slide``'s general slow path."""
    if len(x) == 0:
        return x

    id_vars = x.id_vars
    idx_var = x.index_var
    df = x.df.sort(id_vars + [idx_var])

    before_us = int(before.total_seconds() * 1_000_000)
    after_us = int(after.total_seconds() * 1_000_000)

    result_cols: dict[str, list[Any]] = {col: [] for col in agg_map}
    other_cols: dict[str, list[Any]] = {col: [] for col in df.columns if col not in agg_map}

    for _group_key, group_df in df.group_by(id_vars, maintain_order=True):
        group_df = group_df.sort(idx_var)
        n = len(group_df)

        times_us = group_df[idx_var].dt.total_microseconds().to_list()

        if full_window:
            grp_min = times_us[0]
            grp_max = times_us[-1]

        col_series: dict[str, pl.Series] = {}
        for col in agg_map:
            if col in group_df.columns:
                col_series[col] = group_df[col]
            else:
                col_series[col] = pl.Series(col, [None] * n)

        for col in other_cols:
            other_cols[col].extend(group_df[col].to_list())

        for i in range(n):
            t = times_us[i]
            lo = t - before_us
            hi = t + after_us

            if full_window and (lo < grp_min or hi > grp_max):
                for col in agg_map:
                    result_cols[col].append(None)
                continue

            if left_closed:
                start_idx = bisect.bisect_left(times_us, lo)
            else:
                start_idx = bisect.bisect_right(times_us, lo)

            if right_closed:
                end_idx = bisect.bisect_right(times_us, hi)
            else:
                end_idx = bisect.bisect_left(times_us, hi)

            for col, agg_fn in agg_map.items():
                window_s = col_series[col].slice(start_idx, end_idx - start_idx)
                result_cols[col].append(agg_fn(window_s))

    new_series = []
    for col in df.columns:
        if col in agg_map:
            orig_dtype = df[col].dtype
            new_series.append(pl.Series(col, result_cols[col], dtype=orig_dtype))
        else:
            new_series.append(pl.Series(col, other_cols[col], dtype=df[col].dtype))

    return TsTable(
        pl.DataFrame(new_series),
        id_vars=x.id_vars,
        index_var=x.index_var,
        interval=x.interval,
        bin_mode=x.bin_mode,
        validate=False,
    )


def slide_ts(
    x: TsTable,
    agg_map: Mapping[str, Callable[[pl.Series], Any]],
    before: timedelta,
    **kwargs: Any,
) -> TsTable:
    """Production ``slide`` with the return narrowed to ``TsTable`` (for typing)."""
    out = slide(x, agg_map, before=before, **kwargs)
    assert isinstance(out, TsTable)
    return out


# ---------------------------------------------------------------------------
# Oracle: merge_ranges() per-group loop
# ---------------------------------------------------------------------------


def merge_ranges_loop_oracle(
    df: pl.DataFrame,
    id_vars: list[str],
    lwr_var: str,
    upr_var: str,
    max_gap: timedelta = timedelta(0),
) -> pl.DataFrame:
    """Per-group loop version of ``merge_ranges`` (id dtypes inferred from Python values)."""
    if df.height == 0:
        return df

    max_gap_us = int(max_gap.total_seconds() * 1_000_000)

    result_parts = []

    for _group_key, group_df in df.group_by(id_vars, maintain_order=True):
        group_df = group_df.sort([lwr_var, upr_var])

        lwrs = group_df[lwr_var].dt.total_microseconds().to_list()
        uprs = group_df[upr_var].dt.total_microseconds().to_list()

        id_row = {col: group_df[col][0] for col in id_vars}

        merged_lwrs: list[int] = []
        merged_uprs: list[int] = []

        n = len(lwrs)
        if n == 0:
            continue

        cur_lwr = lwrs[0]
        cur_upr = uprs[0]

        for j in range(1, n):
            if lwrs[j] <= cur_upr + max_gap_us:
                cur_upr = max(cur_upr, uprs[j])
            else:
                merged_lwrs.append(cur_lwr)
                merged_uprs.append(cur_upr)
                cur_lwr = lwrs[j]
                cur_upr = uprs[j]

        merged_lwrs.append(cur_lwr)
        merged_uprs.append(cur_upr)

        m = len(merged_lwrs)
        part_data: dict[str, Any] = {}
        for col in id_vars:
            part_data[col] = [id_row[col]] * m
        part_data[lwr_var] = [timedelta(microseconds=v) for v in merged_lwrs]
        part_data[upr_var] = [timedelta(microseconds=v) for v in merged_uprs]

        part_df = pl.DataFrame(part_data)
        part_df = part_df.with_columns(
            pl.col(lwr_var).cast(pl.Duration("us")),
            pl.col(upr_var).cast(pl.Duration("us")),
        )
        result_parts.append(part_df)

    if not result_parts:
        return df.head(0).select(id_vars + [lwr_var, upr_var])

    return pl.concat(result_parts)


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------


def make_ts(
    seed: int,
    *,
    n_ids: int = 40,
    max_rows: int = 30,
    multi_id: bool = False,
    dup_times: bool = True,
    cols: tuple[str, ...] = ("a", "b", "c", "d"),
) -> TsTable:
    """Random irregular hourly TsTable.

    Columns: ``a`` Float64, ``b`` Int64, ``c`` String, ``d`` Boolean (all with
    nulls), plus ``p`` (running row counter, never aggregated; it exposes any
    row-order change among rows that share a timestamp).
    """
    rng = random.Random(seed)
    steps = [0, 1, 1, 2, 4, 8, 25] if dup_times else [1, 2, 4, 8, 25]
    rows: list[dict[str, Any]] = []
    p = 0
    for i in range(n_ids):
        t = rng.randint(-3, 5)
        for _ in range(rng.randint(1, max_rows)):
            t += rng.choice(steps)
            rows.append(
                {
                    "id": i * 7 + 3,
                    "stay": rng.randint(0, 1) if multi_id else 0,
                    "t": t,
                    "a": rng.choice([None, None, 1.0, 2.5, -3.25, 100.0]),
                    "b": rng.choice([None, None, 1, 4, 6, -2]),
                    "c": rng.choice([None, None, "x", "yy", "z"]),
                    "d": rng.choice([None, True, False]),
                    "p": p,
                }
            )
            p += 1
    rng.shuffle(rows)  # TsTable sorts (stably) by id + time
    df = pl.DataFrame(
        rows,
        schema={
            "id": pl.Int64,
            "stay": pl.Int64,
            "t": pl.Int64,
            "a": pl.Float64,
            "b": pl.Int64,
            "c": pl.String,
            "d": pl.Boolean,
            "p": pl.Int64,
        },
    ).with_columns((pl.col("t") * US_PER_H).cast(pl.Duration("us")))
    keep = ["id", "stay", "t", *cols, "p"] if multi_id else ["id", "t", *cols, "p"]
    id_vars = ["id", "stay"] if multi_id else ["id"]
    return TsTable(df.select(keep), id_vars=id_vars, index_var="t", interval=H)


def _locf_map(cols: tuple[str, ...]) -> dict[str, Callable[[pl.Series], Any]]:
    return dict.fromkeys(cols, locf)


def _assert_same(new: TsTable, old: TsTable) -> None:
    assert_frame_equal(new.df, old.df, check_exact=True)
    assert type(new) is type(old)
    assert new.id_vars == old.id_vars
    assert new.index_var == old.index_var
    assert new.interval == old.interval
    assert new.bin_mode == old.bin_mode


# ---------------------------------------------------------------------------
# slide(locf) -- hand-computed expectations (guards the oracle itself)
# ---------------------------------------------------------------------------


def _tiny(times_h: list[int], vals: list[float | None], ids: list[int] | None = None) -> TsTable:
    df = pl.DataFrame(
        {
            "id": ids if ids is not None else [1] * len(times_h),
            "t": [timedelta(hours=h) for h in times_h],
            "v": vals,
        },
        schema={"id": pl.Int64, "t": pl.Duration("us"), "v": pl.Float64},
    )
    return TsTable(df, id_vars=["id"], index_var="t", interval=H)


class TestSlideLocfHandComputed:
    @pytest.mark.parametrize("impl", [slide_ts, slide_loop_oracle], ids=["new", "oracle"])
    def test_basic_window(self, impl: Callable[..., TsTable]) -> None:
        # value 1.0 at t=0 is visible through t=2 (inclusive), gone at t=3
        x = _tiny([0, 1, 2, 3, 4], [1.0, None, None, None, 5.0])
        out = impl(x, {"v": locf}, before=2 * H)
        assert out.df["v"].to_list() == [1.0, 1.0, 1.0, None, 5.0]

    @pytest.mark.parametrize("impl", [slide_ts, slide_loop_oracle], ids=["new", "oracle"])
    def test_left_open_window(self, impl: Callable[..., TsTable]) -> None:
        # (t - 2h, t]: the observation exactly 2h old is excluded
        x = _tiny([0, 1, 2, 3], [1.0, None, None, None])
        out = impl(x, {"v": locf}, before=2 * H, left_closed=False)
        assert out.df["v"].to_list() == [1.0, 1.0, None, None]

    @pytest.mark.parametrize("impl", [slide_ts, slide_loop_oracle], ids=["new", "oracle"])
    def test_before_zero_keeps_only_same_timestamp(self, impl: Callable[..., TsTable]) -> None:
        x = _tiny([0, 1, 2], [1.0, None, 3.0])
        out = impl(x, {"v": locf}, before=timedelta(0))
        assert out.df["v"].to_list() == [1.0, None, 3.0]

    @pytest.mark.parametrize("impl", [slide_ts, slide_loop_oracle], ids=["new", "oracle"])
    def test_duplicate_timestamps_share_window_end(self, impl: Callable[..., TsTable]) -> None:
        # Both rows at t=1 see the window ending at the *last* row of the tie
        # group (bisect_right), so the first one already sees 7.0.
        x = _tiny([0, 1, 1, 2], [1.0, 2.0, 7.0, None])
        out = impl(x, {"v": locf}, before=H)
        assert out.df["v"].to_list() == [1.0, 7.0, 7.0, 7.0]

    @pytest.mark.parametrize("impl", [slide_ts, slide_loop_oracle], ids=["new", "oracle"])
    def test_null_at_end_of_tie_group_falls_back_to_earlier_tie_row(
        self, impl: Callable[..., TsTable]
    ) -> None:
        x = _tiny([0, 0, 0], [3.0, 4.0, None])
        out = impl(x, {"v": locf}, before=H)
        assert out.df["v"].to_list() == [4.0, 4.0, 4.0]

    @pytest.mark.parametrize("impl", [slide_ts, slide_loop_oracle], ids=["new", "oracle"])
    def test_ids_are_independent(self, impl: Callable[..., TsTable]) -> None:
        x = _tiny([0, 1, 0, 1], [1.0, None, None, None], ids=[1, 1, 2, 2])
        out = impl(x, {"v": locf}, before=5 * H)
        assert out.df["v"].to_list() == [1.0, 1.0, None, None]

    @pytest.mark.parametrize("impl", [slide_ts, slide_loop_oracle], ids=["new", "oracle"])
    def test_nan_is_a_value_not_a_null(self, impl: Callable[..., TsTable]) -> None:
        nan = float("nan")
        x = _tiny([0, 1], [nan, None])
        out = impl(x, {"v": locf}, before=H)
        got = out.df["v"].to_list()
        assert all(v != v for v in got)  # both NaN


def test_slide_locf_preserves_colliding_extra_columns() -> None:
    x = _tiny([0, 1, 2], [1.0, None, 3.0]).df.with_columns(
        pl.Series("__lt_v", [81, 82, 83]),
        pl.Series("__lv_v", [91, 92, 93]),
        pl.Series("__lt_v_1", [71, 72, 73]),
        pl.Series("__lv_v_1", [61, 62, 63]),
    )
    table = TsTable(x, id_vars=["id"], index_var="t", interval=H)
    new = slide_ts(table, {"v": locf}, before=H)
    old = slide_loop_oracle(table, {"v": locf}, before=H)
    _assert_same(new, old)
    assert new.df["v"].to_list() == [1.0, 1.0, 3.0]
    for col in ("__lt_v", "__lv_v", "__lt_v_1", "__lv_v_1"):
        assert new.df[col].to_list() == x[col].to_list()


def test_slide_locf_aggregates_column_named_like_another_helper() -> None:
    x = _tiny([0, 1, 2], [1.0, None, 3.0]).df.with_columns(
        pl.Series("__lv_v", [10.0, None, 20.0]),
        pl.Series("__lt___lv_v", [100, 101, 102]),
    )
    table = TsTable(x, id_vars=["id"], index_var="t", interval=H)
    agg_map = {"v": locf, "__lv_v": locf}
    new = slide_ts(table, agg_map, before=H)
    old = slide_loop_oracle(table, agg_map, before=H)
    _assert_same(new, old)
    assert new.df["__lv_v"].to_list() == [10.0, 10.0, 20.0]
    assert new.df["__lt___lv_v"].to_list() == [100, 101, 102]


def test_slide_locf_handles_aggregated_helper_column_and_metadata() -> None:
    x = (
        _tiny([0, 1, 2], [1.0, None, None])
        .df.rename({"id": "__lt_v", "t": "__lv_v"})
        .with_columns(pl.Series("__lv___lv_v", [10.0, None, None]))
    )
    table = TsTable(x, id_vars=["__lt_v"], index_var="__lv_v", interval=H)
    agg_map = {"v": locf, "__lv___lv_v": locf}
    _assert_same(
        slide_ts(table, agg_map, before=H),
        slide_loop_oracle(table, agg_map, before=H),
    )


# ---------------------------------------------------------------------------
# slide(locf) -- vectorised vs oracle
# ---------------------------------------------------------------------------


class TestSlideLocfMatchesOracle:
    @pytest.mark.parametrize("seed", range(8))
    @pytest.mark.parametrize("left_closed", [True, False])
    @pytest.mark.parametrize(
        "before",
        [
            timedelta(0),
            timedelta(minutes=30),  # shorter than the grid interval
            H,
            timedelta(hours=2),
            timedelta(minutes=90),  # window edge between grid points
            timedelta(hours=6),
            timedelta(hours=1000),  # covers everything
        ],
        ids=lambda b: f"before={int(b.total_seconds() // 60)}min",
    )
    def test_random_single_id(self, seed: int, left_closed: bool, before: timedelta) -> None:
        x = make_ts(seed)
        agg = _locf_map(("a", "b", "c", "d"))
        new = slide_ts(x, agg, before=before, left_closed=left_closed)
        old = slide_loop_oracle(x, agg, before=before, left_closed=left_closed)
        _assert_same(new, old)

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("left_closed", [True, False])
    def test_random_multi_column_id(self, seed: int, left_closed: bool) -> None:
        x = make_ts(100 + seed, multi_id=True)
        agg = _locf_map(("a", "b"))
        for before in (H, 3 * H):
            new = slide_ts(x, agg, before=before, left_closed=left_closed)
            old = slide_loop_oracle(x, agg, before=before, left_closed=left_closed)
            _assert_same(new, old)

    @pytest.mark.parametrize("seed", range(4))
    def test_no_duplicate_timestamps(self, seed: int) -> None:
        x = make_ts(200 + seed, dup_times=False)
        agg = _locf_map(("a", "b", "c", "d"))
        for lc in (True, False):
            new = slide_ts(x, agg, before=2 * H, left_closed=lc)
            old = slide_loop_oracle(x, agg, before=2 * H, left_closed=lc)
            _assert_same(new, old)

    @pytest.mark.parametrize("seed", range(3))
    def test_subset_of_columns_leaves_others_untouched(self, seed: int) -> None:
        x = make_ts(300 + seed)
        agg = _locf_map(("b",))  # a, c, d pass through unchanged
        new = slide_ts(x, agg, before=3 * H)
        old = slide_loop_oracle(x, agg, before=3 * H)
        _assert_same(new, old)
        assert new.df["a"].to_list() == x.df["a"].to_list()

    def test_missing_agg_column_is_ignored(self) -> None:
        x = make_ts(1)
        agg = _locf_map(("a", "nope"))
        new = slide_ts(x, agg, before=2 * H)
        old = slide_loop_oracle(x, agg, before=2 * H)
        _assert_same(new, old)
        assert "nope" not in new.df.columns

    def test_all_agg_columns_missing(self) -> None:
        x = make_ts(2)
        agg = _locf_map(("nope",))
        new = slide_ts(x, agg, before=2 * H)
        old = slide_loop_oracle(x, agg, before=2 * H)
        _assert_same(new, old)

    def test_empty_input_returned_unchanged(self) -> None:
        x = make_ts(3)
        empty = TsTable(x.df.head(0), id_vars=["id"], index_var="t", interval=H, validate=False)
        assert slide_ts(empty, _locf_map(("a",)), before=H) is empty

    def test_single_row_groups(self) -> None:
        # n_ids groups of exactly one row; half of them null
        df = pl.DataFrame(
            {
                "id": list(range(10)),
                "t": [timedelta(hours=i) for i in range(10)],
                "a": [None if i % 2 else float(i) for i in range(10)],
                "b": [i if i % 3 else None for i in range(10)],
            },
            schema={
                "id": pl.Int64,
                "t": pl.Duration("us"),
                "a": pl.Float64,
                "b": pl.Int64,
            },
        )
        x = TsTable(df, id_vars=["id"], index_var="t", interval=H)
        agg = _locf_map(("a", "b"))
        for lc in (True, False):
            _assert_same(
                slide_ts(x, agg, before=2 * H, left_closed=lc),
                slide_loop_oracle(x, agg, before=2 * H, left_closed=lc),
            )

    def test_all_null_column(self) -> None:
        x = make_ts(4, cols=("a",))
        x = TsTable(
            x.df.with_columns(pl.lit(None, dtype=pl.Float64).alias("a")),
            id_vars=["id"],
            index_var="t",
            interval=H,
            validate=False,
        )
        agg = _locf_map(("a",))
        _assert_same(
            slide_ts(x, agg, before=4 * H),
            slide_loop_oracle(x, agg, before=4 * H),
        )

    def test_nan_and_inf_values(self) -> None:
        nan, inf = float("nan"), float("inf")
        x = _tiny(
            [0, 1, 1, 2, 5, 6, 6],
            [nan, None, inf, None, -inf, None, nan],
        )
        agg = _locf_map(("v",))
        for lc in (True, False):
            new = slide_ts(x, agg, before=2 * H, left_closed=lc)
            old = slide_loop_oracle(x, agg, before=2 * H, left_closed=lc)
            # NaN != NaN, so compare structurally (assert_frame_equal treats NaN == NaN)
            _assert_same(new, old)

    @pytest.mark.parametrize("dtype", [pl.Int32, pl.Int8, pl.Float32, pl.UInt16])
    def test_dtype_preserved(self, dtype: pl.DataType) -> None:
        x = make_ts(5, cols=("b",))
        x = TsTable(
            x.df.with_columns(pl.col("b").abs().cast(dtype)),
            id_vars=["id"],
            index_var="t",
            interval=H,
            validate=False,
        )
        agg = _locf_map(("b",))
        new = slide_ts(x, agg, before=3 * H)
        old = slide_loop_oracle(x, agg, before=3 * H)
        assert new.df.schema["b"] == dtype
        _assert_same(new, old)

    def test_categorical_column(self) -> None:
        x = make_ts(6, cols=("c",))
        x = TsTable(
            x.df.with_columns(pl.col("c").cast(pl.Categorical)),
            id_vars=["id"],
            index_var="t",
            interval=H,
            validate=False,
        )
        agg = _locf_map(("c",))
        new = slide_ts(x, agg, before=3 * H)
        old = slide_loop_oracle(x, agg, before=3 * H)
        assert new.df.schema["c"] == pl.Categorical
        assert new.df["c"].cast(pl.String).to_list() == old.df["c"].cast(pl.String).to_list()

    def test_input_not_mutated_and_unsorted_input_ok(self) -> None:
        x = make_ts(7)
        # hand a deliberately shuffled frame (validate=False + no finalize keeps it unsorted)
        shuffled = TsTable(
            x.df.sample(fraction=1.0, shuffle=True, seed=1),
            id_vars=["id"],
            index_var="t",
            interval=H,
            validate=False,
            _finalize=False,
        )
        before_df = shuffled.df.clone()
        agg = _locf_map(("a", "b"))
        new = slide_ts(shuffled, agg, before=2 * H)
        old = slide_loop_oracle(shuffled, agg, before=2 * H)
        # Ties are ordered arbitrarily by the unstable sort in *both* paths, so only
        # compare the aggregated columns + keys, which are tie-order independent.
        cols = ["id", "t", "a", "b"]
        assert_frame_equal(new.df.select(cols), old.df.select(cols), check_exact=True)
        assert_frame_equal(shuffled.df, before_df)


# ---------------------------------------------------------------------------
# slide(locf) -- routing: only the exact pattern takes the fast path; every
# other call takes the general paths and must still equal the loop
# ---------------------------------------------------------------------------


class TestSlideLocfRouting:
    @pytest.fixture
    def x(self) -> TsTable:
        return make_ts(11)

    def test_fast_path_is_used_for_pure_locf(self, x: TsTable, monkeypatch: Any) -> None:
        calls: list[int] = []
        orig = ts_utils._slide_locf

        def spy(*a: Any, **k: Any) -> pl.DataFrame:
            calls.append(1)
            return orig(*a, **k)

        monkeypatch.setattr(ts_utils, "_slide_locf", spy)
        slide_ts(x, _locf_map(("a", "b")), before=2 * H)
        assert calls == [1]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"after": timedelta(hours=1)},
            {"right_closed": False},
            {"full_window": True},
        ],
        ids=["after", "right_open", "full_window"],
    )
    def test_other_window_shapes_use_slow_path_and_match(
        self, x: TsTable, monkeypatch: Any, kwargs: dict[str, Any]
    ) -> None:
        def boom(*_a: Any, **_k: Any) -> pl.DataFrame:
            raise AssertionError("fast path must not be taken")

        monkeypatch.setattr(ts_utils, "_slide_locf", boom)
        agg = _locf_map(("a", "b"))
        new = slide_ts(x, agg, before=3 * H, **kwargs)
        old = slide_loop_oracle(x, agg, before=3 * H, **kwargs)
        assert_frame_equal(new.df, old.df, check_exact=True)

    def test_mixed_aggregators_use_other_paths_and_match(
        self, x: TsTable, monkeypatch: Any
    ) -> None:
        def boom(*_a: Any, **_k: Any) -> pl.DataFrame:
            raise AssertionError("fast path must not be taken")

        monkeypatch.setattr(ts_utils, "_slide_locf", boom)
        agg: dict[str, Callable[[pl.Series], Any]] = {"a": locf, "b": max_or_na}
        new = slide_ts(x, agg, before=3 * H)
        old = slide_loop_oracle(x, agg, before=3 * H)
        assert_frame_equal(new.df, old.df, check_exact=True)

    def test_lookalike_named_locf_is_not_routed(self, x: TsTable, monkeypatch: Any) -> None:
        """A different function that is merely *named* ``locf`` keeps its own semantics."""

        def locf(s: pl.Series) -> Any:  # noqa: F811 - deliberate shadowing
            return s[0] if len(s) else None  # first value, not last

        def boom(*_a: Any, **_k: Any) -> pl.DataFrame:
            raise AssertionError("fast path must not be taken")

        monkeypatch.setattr(ts_utils, "_slide_locf", boom)
        agg: dict[str, Callable[[pl.Series], Any]] = {"a": locf}
        new = slide_ts(x, agg, before=3 * H)
        old = slide_loop_oracle(x, agg, before=3 * H)
        assert_frame_equal(new.df, old.df, check_exact=True)


# ---------------------------------------------------------------------------
# merge_ranges
# ---------------------------------------------------------------------------

MIN = timedelta(minutes=1)


def make_ranges(
    seed: int,
    *,
    n_ids: int = 60,
    max_rows: int = 14,
    span: int = 400,
    max_len: int = 90,
    inverted_frac: float = 0.0,
    multi_id: bool = False,
    id_dtype: pl.DataType | type[pl.DataType] = pl.Int64,
) -> pl.DataFrame:
    """Random intervals in minutes; ids are drawn in shuffled (non-sorted) order."""
    rng = random.Random(seed)
    rows: list[tuple[Any, ...]] = []
    for i in range(n_ids):
        for _ in range(rng.randint(1, max_rows)):
            start = rng.randint(0, span)
            length = rng.randint(0, max_len)  # 0 => point interval
            end = start + length
            if rng.random() < inverted_frac:
                start, end = end, start
            rows.append((i * 5 + 1, rng.randint(0, 1) if multi_id else 0, start, end))
    # exact duplicates, to exercise ties in (lwr, upr)
    rows += rng.sample(rows, k=min(len(rows), 10))
    rng.shuffle(rows)
    df = pl.DataFrame(rows, schema=["id", "stay", "s", "e"], orient="row")
    df = df.with_columns(
        pl.col("id").cast(id_dtype),
        (pl.col("s") * 60_000_000).cast(pl.Duration("us")),
        (pl.col("e") * 60_000_000).cast(pl.Duration("us")),
    )
    return df if multi_id else df.drop("stay")


def _merge_pair(
    df: pl.DataFrame, id_vars: list[str], gap: timedelta
) -> tuple[pl.DataFrame, pl.DataFrame]:
    new = merge_ranges(df, id_vars, "s", "e", gap)
    old = merge_ranges_loop_oracle(df, id_vars, "s", "e", gap)
    # The loop infers id dtypes from Python scalars (Int32 -> Int64); merge_ranges keeps
    # the caller's dtypes (see TestMergeRangesIdDtypes). Align before comparing.
    old = old.cast({c: new.schema[c] for c in id_vars})
    return new, old


def _frame(rows: list[tuple[int, int, int]]) -> pl.DataFrame:
    """(id, start_min, end_min) rows -> frame."""
    return pl.DataFrame(
        {
            "id": [r[0] for r in rows],
            "s": [timedelta(minutes=r[1]) for r in rows],
            "e": [timedelta(minutes=r[2]) for r in rows],
        },
        schema={"id": pl.Int64, "s": pl.Duration("us"), "e": pl.Duration("us")},
    )


def _as_tuples(df: pl.DataFrame) -> list[tuple[int, int, int]]:
    return [
        (i, int(s.total_seconds() // 60), int(e.total_seconds() // 60))
        for i, s, e in df.iter_rows()
    ]


@pytest.mark.parametrize("id_col", ["__row__", "__grp__", "__run__"])
def test_merge_ranges_preserves_colliding_id_column(id_col: str) -> None:
    df = _frame([(5, 0, 10), (3, 0, 2), (5, 8, 12), (3, 20, 21)]).rename({"id": id_col})
    new, old = _merge_pair(df, [id_col], timedelta(0))
    assert_frame_equal(new, old, check_exact=True)
    assert new.columns == [id_col, "s", "e"]
    assert new[id_col].to_list() == [5, 3, 3]


class TestMergeRangesHandComputed:
    @pytest.mark.parametrize(
        "impl", [merge_ranges, merge_ranges_loop_oracle], ids=["new", "oracle"]
    )
    @pytest.mark.parametrize(
        ("gap_min", "expected"),
        [
            (
                0,
                [(1, 0, 20), (1, 30, 40), (2, 5, 6)],
            ),  # touching (10 == 10) merges, 20 -> 30 does not
            (10, [(1, 0, 40), (2, 5, 6)]),  # gap of exactly 10 min merges
            (9, [(1, 0, 20), (1, 30, 40), (2, 5, 6)]),
            (-1, [(1, 0, 10), (1, 10, 20), (1, 30, 40), (2, 5, 6)]),  # touching no longer merges
        ],
    )
    def test_gap_boundaries(
        self,
        impl: Callable[..., pl.DataFrame],
        gap_min: int,
        expected: list[tuple[int, int, int]],
    ) -> None:
        df = _frame([(1, 10, 20), (2, 5, 6), (1, 0, 10), (1, 30, 40)])
        out = impl(df, ["id"], "s", "e", timedelta(minutes=gap_min))
        assert _as_tuples(out) == expected

    @pytest.mark.parametrize(
        "impl", [merge_ranges, merge_ranges_loop_oracle], ids=["new", "oracle"]
    )
    def test_contained_interval_does_not_shrink_run(
        self, impl: Callable[..., pl.DataFrame]
    ) -> None:
        # [0,100] contains [10,20]; the later [90,95] must still merge into the run
        df = _frame([(1, 0, 100), (1, 10, 20), (1, 90, 95), (1, 200, 210)])
        assert _as_tuples(impl(df, ["id"], "s", "e")) == [(1, 0, 100), (1, 200, 210)]

    @pytest.mark.parametrize(
        "impl", [merge_ranges, merge_ranges_loop_oracle], ids=["new", "oracle"]
    )
    def test_groups_in_first_appearance_order(self, impl: Callable[..., pl.DataFrame]) -> None:
        df = _frame([(5, 0, 1), (3, 0, 1), (5, 10, 11), (3, 50, 60)])
        assert [r[0] for r in _as_tuples(impl(df, ["id"], "s", "e"))] == [5, 5, 3, 3]

    @pytest.mark.parametrize(
        "impl", [merge_ranges, merge_ranges_loop_oracle], ids=["new", "oracle"]
    )
    def test_output_columns(self, impl: Callable[..., pl.DataFrame]) -> None:
        df = _frame([(1, 0, 1)]).with_columns(pl.lit("extra").alias("x"))
        out = impl(df, ["id"], "s", "e")
        assert out.columns == ["id", "s", "e"]
        assert out.schema["s"] == pl.Duration("us")
        assert out.schema["e"] == pl.Duration("us")


class TestMergeRangesMatchesOracle:
    GAPS = [
        timedelta(0),
        timedelta(minutes=5),
        timedelta(minutes=30),
        timedelta(hours=3),
        timedelta(minutes=-1),
        timedelta(minutes=-30),
    ]

    @pytest.mark.parametrize("seed", range(8))
    @pytest.mark.parametrize("gap", GAPS, ids=lambda g: f"gap={int(g.total_seconds() // 60)}min")
    def test_random_single_id(self, seed: int, gap: timedelta) -> None:
        new, old = _merge_pair(make_ranges(seed), ["id"], gap)
        assert new.height > 0
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("gap", GAPS, ids=lambda g: f"gap={int(g.total_seconds() // 60)}min")
    def test_random_multi_column_id(self, seed: int, gap: timedelta) -> None:
        df = make_ranges(100 + seed, multi_id=True)
        new, old = _merge_pair(df, ["id", "stay"], gap)
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("seed", range(4))
    def test_dense_overlaps(self, seed: int) -> None:
        # many long, heavily overlapping intervals: mostly one run per id
        df = make_ranges(300 + seed, span=50, max_len=200)
        for gap in (timedelta(0), timedelta(minutes=-10)):
            new, old = _merge_pair(df, ["id"], gap)
            assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("seed", range(4))
    def test_sparse_no_overlaps(self, seed: int) -> None:
        df = make_ranges(400 + seed, span=100_000, max_len=5, max_rows=6)
        new, old = _merge_pair(df, ["id"], timedelta(0))
        assert_frame_equal(new, old, check_exact=True)

    def test_empty_input_returned_unchanged(self) -> None:
        df = make_ranges(1).head(0)
        assert merge_ranges(df, ["id"], "s", "e") is df

    def test_single_row_groups(self) -> None:
        df = _frame([(i, i, i + 3) for i in range(20)])
        new, old = _merge_pair(df, ["id"], timedelta(minutes=2))
        assert_frame_equal(new, old, check_exact=True)
        assert new.height == 20

    def test_single_row(self) -> None:
        new, old = _merge_pair(_frame([(7, 1, 2)]), ["id"], timedelta(0))
        assert_frame_equal(new, old, check_exact=True)

    def test_identical_rows(self) -> None:
        new, old = _merge_pair(_frame([(1, 0, 5)] * 6), ["id"], timedelta(0))
        assert_frame_equal(new, old, check_exact=True)
        assert new.height == 1

    def test_point_intervals(self) -> None:
        df = _frame([(1, 5, 5), (1, 5, 5), (1, 6, 6), (1, 20, 20)])
        for gap in (timedelta(0), timedelta(minutes=1), timedelta(minutes=-1)):
            new, old = _merge_pair(df, ["id"], gap)
            assert_frame_equal(new, old, check_exact=True)

    def test_null_id_forms_its_own_group(self) -> None:
        df = _frame([(1, 0, 5), (1, 3, 9), (2, 0, 1)]).with_columns(
            pl.Series("id", [1, None, None], dtype=pl.Int64)
        )
        new, old = _merge_pair(df, ["id"], timedelta(0))
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("unit", ["ms", "us", "ns"])
    def test_duration_time_units(self, unit: Literal["ms", "us", "ns"]) -> None:
        df = make_ranges(9).with_columns(
            pl.col("s").cast(pl.Duration(unit)), pl.col("e").cast(pl.Duration(unit))
        )
        new, old = _merge_pair(df, ["id"], timedelta(minutes=5))
        assert new.schema["s"] == pl.Duration("us")
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("unit", ["ms", "us", "ns"])
    @pytest.mark.parametrize("gap_us", [-500, -1, 0, 500])
    def test_sub_unit_gap_on_coarse_durations(
        self, unit: Literal["ms", "us", "ns"], gap_us: int
    ) -> None:
        # Regression: Polars does Duration arithmetic in the coarser unit, which can
        # truncate a negative sub-ms gap on ms columns and merge touching rows.
        df = pl.DataFrame(
            {"id": [1, 1, 2, 2], "s": [0, 10, 0, 0], "e": [10, 20, 0, 0]}
        ).with_columns(pl.col("s", "e").cast(pl.Duration("ms")).cast(pl.Duration(unit)))
        new, old = _merge_pair(df, ["id"], timedelta(microseconds=gap_us))
        assert_frame_equal(new, old, check_exact=True)

    def test_sub_millisecond_gap_truncates_like_before(self) -> None:
        # int(timedelta(microseconds=249).total_seconds() * 1e6) is 248, so a 249 us
        # hole is *not* bridged by a 249 us gap. Both implementations must agree.
        assert int(timedelta(microseconds=249).total_seconds() * 1_000_000) == 248
        df = pl.DataFrame(
            {
                "id": [1, 1, 1],
                "s": [timedelta(0), timedelta(microseconds=349), timedelta(microseconds=1000)],
                "e": [
                    timedelta(microseconds=100),
                    timedelta(microseconds=400),
                    timedelta(microseconds=1100),
                ],
            },
            schema={"id": pl.Int64, "s": pl.Duration("us"), "e": pl.Duration("us")},
        )
        for gap_us in (248, 249, 250):
            new, old = _merge_pair(df, ["id"], timedelta(microseconds=gap_us))
            assert_frame_equal(new, old, check_exact=True)

    def test_input_not_mutated(self) -> None:
        df = make_ranges(10)
        snapshot = df.clone()
        merge_ranges(df, ["id"], "s", "e", timedelta(minutes=5))
        assert_frame_equal(df, snapshot)


class TestMergeRangesFallback:
    """Inputs outside the vectorised preconditions use the loop (and stay identical)."""

    @pytest.fixture
    def spy(self, monkeypatch: pytest.MonkeyPatch) -> list[int]:
        calls: list[int] = []
        orig = ts_utils._merge_ranges_vec

        def counting(*a: Any, **k: Any) -> pl.DataFrame:
            calls.append(1)
            return orig(*a, **k)

        monkeypatch.setattr(ts_utils, "_merge_ranges_vec", counting)
        return calls

    def test_vectorised_path_is_used_normally(self, spy: list[int]) -> None:
        merge_ranges(make_ranges(0), ["id"], "s", "e")
        assert spy == [1]

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("gap", [timedelta(0), timedelta(minutes=10), timedelta(minutes=-5)])
    def test_inverted_intervals_use_loop_and_match(
        self, spy: list[int], seed: int, gap: timedelta
    ) -> None:
        df = make_ranges(500 + seed, inverted_frac=0.15)
        assert df.select((pl.col("e") < pl.col("s")).any()).item()  # fixture really has upr < lwr
        new, old = _merge_pair(df, ["id"], gap)
        assert spy == []
        assert_frame_equal(new, old, check_exact=True)

    def test_single_inverted_interval(self, spy: list[int]) -> None:
        # upr < lwr here makes the running max over *all* rows differ from the run's max
        df = _frame([(1, 0, 100), (1, 50, 40), (1, 60, 70)])
        new, old = _merge_pair(df, ["id"], timedelta(0))
        assert spy == []
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("col", ["s", "e"])
    def test_nulls_raise_like_before(self, spy: list[int], col: str) -> None:
        df = _frame([(1, 0, 5), (1, 3, 9)]).with_columns(
            pl.Series(col, [timedelta(minutes=1), None], dtype=pl.Duration("us"))
        )
        with pytest.raises(TypeError):
            merge_ranges_loop_oracle(df, ["id"], "s", "e")
        with pytest.raises(TypeError):
            merge_ranges(df, ["id"], "s", "e")
        assert spy == []

    def test_non_duration_columns_raise_like_before(self, spy: list[int]) -> None:
        df = pl.DataFrame({"id": [1, 1], "s": [0, 5], "e": [3, 9]})
        with pytest.raises(pl.exceptions.PolarsError):
            merge_ranges_loop_oracle(df, ["id"], "s", "e")
        with pytest.raises(pl.exceptions.PolarsError):
            merge_ranges(df, ["id"], "s", "e")
        assert spy == []


class TestMergeRangesIdDtypes:
    """Id dtypes are preserved (the reference loop widens ints to Int64)."""

    @pytest.mark.parametrize("dtype", [pl.Int32, pl.Int16, pl.UInt8, pl.UInt32, pl.Int64])
    @pytest.mark.parametrize("inverted", [0.0, 0.2], ids=["vectorised", "loop-fallback"])
    def test_integer_id_dtype_preserved(self, dtype: pl.DataType, inverted: float) -> None:
        df = make_ranges(21, id_dtype=dtype, n_ids=20, inverted_frac=inverted)
        out = merge_ranges(df, ["id"], "s", "e", timedelta(minutes=5))
        assert out.schema["id"] == dtype
        old = merge_ranges_loop_oracle(df, ["id"], "s", "e", timedelta(minutes=5))
        assert old.schema["id"] == pl.Int64  # the loop widens to Int64
        assert_frame_equal(out, old.cast({"id": dtype}), check_exact=True)

    @pytest.mark.parametrize("inverted", [0.0, 0.2], ids=["vectorised", "loop-fallback"])
    @pytest.mark.parametrize("dtype", [pl.Float64, pl.String], ids=["float", "string"])
    def test_float_and_string_ids_identical_to_old(
        self, dtype: pl.DataType, inverted: float
    ) -> None:
        base = make_ranges(22, n_ids=20, inverted_frac=inverted)
        id_expr = pl.col("id").cast(dtype)
        if dtype == pl.String:
            id_expr = pl.concat_str(pl.lit("p"), id_expr)
        df = base.with_columns(id_expr.alias("id"))
        assert df.schema["id"] == dtype
        new = merge_ranges(df, ["id"], "s", "e", timedelta(minutes=5))
        old = merge_ranges_loop_oracle(df, ["id"], "s", "e", timedelta(minutes=5))
        assert_frame_equal(new, old, check_exact=True)  # dtypes included

    def test_categorical_id_roundtrips(self) -> None:
        df = make_ranges(23, n_ids=15).with_columns(
            pl.col("id").cast(pl.String).cast(pl.Categorical)
        )
        new = merge_ranges(df, ["id"], "s", "e", timedelta(minutes=5))
        old = merge_ranges_loop_oracle(df, ["id"], "s", "e", timedelta(minutes=5))
        assert new.schema["id"] == pl.Categorical
        assert new["id"].cast(pl.String).to_list() == old["id"].cast(pl.String).to_list()
        assert new.drop("id").equals(old.drop("id"))
