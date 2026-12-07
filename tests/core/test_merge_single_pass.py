"""Single-pass wide merge (``_merge_non_empty``) == pairwise full-join chain.

``_merge_tables`` merges a leading run of compatible ``TsTable`` s with one key
union plus one left join per table, and joins a trailing run of static
``IdTable`` s onto the time series once. These tests check that the result is
identical to the left fold ``reduce(_merge_two, tables)`` (rows compared
after sorting; columns, column order, dtypes, units and metadata compared
exactly), and that inputs outside the proven-equivalent envelope are routed to
the chain.
"""

from __future__ import annotations

import functools
import random
from collections.abc import Sequence
from datetime import timedelta

import polars as pl
import pytest
from polars._typing import PolarsDataType

import pricu.core.merge as merge_mod
from pricu.core.merge import _merge_non_empty, _merge_tables, _merge_two
from pricu.core.tables import BinMode, IdTable, TsTable, WinTable

H = timedelta(hours=1)
US = pl.Duration("us")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _chain(tables: Sequence[IdTable | TsTable]) -> IdTable | TsTable:
    """The reference: a pairwise left fold."""
    result: IdTable | TsTable = functools.reduce(_merge_two, tables)
    return result


def _assert_same(got: IdTable | TsTable, ref: IdTable | TsTable) -> None:
    assert type(got) is type(ref)
    assert got.columns == ref.columns  # same order
    assert got.schema == ref.schema
    assert got.id_vars == ref.id_vars
    assert got.units == ref.units
    assert got.bin_mode == ref.bin_mode
    if isinstance(ref, TsTable):
        assert isinstance(got, TsTable)
        assert got.index_var == ref.index_var
        assert got.interval == ref.interval
    cols = ref.columns
    a = got.df.sort(cols, nulls_last=True)
    b = ref.df.sort(cols, nulls_last=True)
    assert a.equals(b), "row multiset differs from the pairwise chain"


def _ts(
    rng: random.Random,
    name: str,
    *,
    n_ids: int = 6,
    n_times: int = 8,
    index: str = "t",
    id_dtype: PolarsDataType = pl.Int64,
    val_dtype: PolarsDataType = pl.Float64,
    density: float = 0.5,
    unit: str | None = None,
    bin_mode: BinMode = BinMode.LEFT,
) -> TsTable:
    rows = [
        (i, timedelta(hours=h))
        for i in range(1, n_ids + 1)
        for h in range(n_times)
        if rng.random() < density
    ]
    if not rows:
        rows = [(1, timedelta(0))]

    def val() -> object:
        if rng.random() < 0.1:
            return None  # null values (not keys) are fine on the fast path
        if val_dtype == pl.String:
            return rng.choice(["a", "b", "c"])
        if val_dtype == pl.Boolean:
            return rng.random() < 0.5
        if val_dtype.is_integer():
            return rng.randint(0, 9)
        return rng.choice([rng.random(), float("nan")]) if rng.random() < 0.05 else rng.random()

    df = pl.DataFrame(
        {"sid": [r[0] for r in rows], index: [r[1] for r in rows], name: [val() for _ in rows]},
        schema={"sid": id_dtype, index: US, name: val_dtype},
    ).sample(fraction=1.0, shuffle=True, seed=rng.randint(0, 10**6))  # unsorted input
    return TsTable(
        df,
        id_vars=["sid"],
        index_var=index,
        interval=H,
        bin_mode=bin_mode,
        units={name: unit} if unit else None,
        validate=False,
        _finalize=False,
    )


def _id(
    rng: random.Random,
    name: str,
    *,
    n_ids: int = 8,
    id_dtype: PolarsDataType = pl.Int64,
    unit: str | None = None,
) -> IdTable:
    ids = [i for i in range(1, n_ids + 1) if rng.random() < 0.7] or [1]
    df = pl.DataFrame(
        {"sid": ids, name: [rng.random() for _ in ids]}, schema={"sid": id_dtype, name: pl.Float64}
    )
    return IdTable(df, id_vars=["sid"], units={name: unit} if unit else None, validate=False)


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the size of every run actually merged by the single-pass path."""
    calls: list[int] = []
    real = merge_mod._wrap_run

    def wrapped(run: list, merged_df: pl.DataFrame) -> IdTable | TsTable:
        calls.append(len(run))
        return real(run, merged_df)

    monkeypatch.setattr(merge_mod, "_wrap_run", wrapped)
    return calls


# ---------------------------------------------------------------------------
# equivalence on randomized inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(60))
def test_random_ts_runs_match_chain(seed: int, spy: list[int]) -> None:
    rng = random.Random(seed)
    k = rng.randint(3, 9)
    dtypes = [pl.Float64, pl.Int32, pl.Int64, pl.String, pl.Boolean, pl.Float32]
    tables = [
        _ts(
            rng,
            f"c{i}",
            # differing index names exercise the positional index alignment
            index=rng.choice(["t", "t", "charttime", "labresultoffset"]),
            val_dtype=rng.choice(dtypes),
            density=rng.choice([0.05, 0.3, 0.9, 1.0]),
            unit=rng.choice([None, "mmHg", "bpm"]),
            id_dtype=pl.Int32 if seed % 7 == 0 else pl.Int64,
        )
        for i in range(k)
    ]
    got = _merge_non_empty(tables)
    _assert_same(got, _chain(tables))
    assert spy == [k]
    # the single-pass result is sorted by its keys
    assert got.df.equals(got.df.sort(got.meta_vars()))


@pytest.mark.parametrize("seed", range(40))
def test_random_ts_then_static_match_chain(seed: int, spy: list[int]) -> None:
    rng = random.Random(1000 + seed)
    k_ts, k_id = rng.randint(1, 6), rng.randint(1, 4)
    ts = [
        _ts(rng, f"v{i}", density=rng.random(), unit=rng.choice([None, "u"])) for i in range(k_ts)
    ]
    # static tables cover ids missing from the time series and vice versa
    ids = [
        _id(rng, f"s{i}", n_ids=rng.choice([3, 6, 10]), unit=rng.choice([None, "y"]))
        for i in range(k_id)
    ]
    tables = ts + ids
    _assert_same(_merge_non_empty(tables), _chain(tables))
    expected = ([k_ts] if k_ts >= merge_mod._MIN_TS_RUN else []) + ([k_id] if k_id >= 2 else [])
    assert spy == expected


@pytest.mark.parametrize("seed", range(40))
def test_units_naming_foreign_columns_match_chain(seed: int, spy: list[int]) -> None:
    """Units dicts that also describe other tables' (or absent) columns.

    The chain resolves collisions left-wins and drops units for columns not yet
    merged at each step; the single pass must reproduce that exactly.
    """
    rng = random.Random(3000 + seed)
    k = rng.randint(3, 7)
    tables = [_ts(rng, f"c{i}") for i in range(k)]
    names = [f"c{i}" for i in range(k)] + ["absent"]
    for i, t in enumerate(tables):
        t.units = dict.fromkeys(rng.sample(names, rng.randint(0, len(names))), f"u{i}") or None
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == [k]


@pytest.mark.parametrize("seed", range(20))
def test_merge_tables_with_empty_members_matches_chain(seed: int) -> None:
    rng = random.Random(2000 + seed)
    tables: list = [_ts(rng, f"c{i}") for i in range(5)]
    empty = _ts(rng, "gone")
    empty.df = empty.df.head(0)
    tables.insert(rng.randint(0, 5), empty)
    got = _merge_tables(tables)
    ref = _chain([t for t in tables if len(t)])
    ref = merge_mod._rebuild(ref, ref.df.with_columns(pl.lit(None).cast(pl.Float64).alias("gone")))
    _assert_same(got, ref)


# ---------------------------------------------------------------------------
# routing: inputs outside the envelope use the chain (and still match it)
# ---------------------------------------------------------------------------


def test_two_ts_tables_use_chain(spy: list[int]) -> None:
    rng = random.Random(1)
    tables = [_ts(rng, "a"), _ts(rng, "b")]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []


def test_duplicate_keys_fall_back(spy: list[int]) -> None:
    rng = random.Random(2)
    a, b, c = _ts(rng, "a"), _ts(rng, "b"), _ts(rng, "c")
    b.df = pl.concat([b.df, b.df.head(2)])  # duplicated (sid, t) rows
    tables = [a, b, c]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []  # run stops at b -> length 1


def test_duplicate_keys_late_in_run_shorten_it(spy: list[int]) -> None:
    rng = random.Random(3)
    tables = [_ts(rng, f"c{i}") for i in range(5)]
    tables[3].df = pl.concat([tables[3].df, tables[3].df.head(1)])
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == [3]


def test_null_keys_fall_back(spy: list[int]) -> None:
    rng = random.Random(4)
    tables = [_ts(rng, f"c{i}") for i in range(4)]
    tables[0].df = tables[0].df.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("t")).alias("t")
    )
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []


def test_clashing_value_column_falls_back(spy: list[int]) -> None:
    rng = random.Random(5)
    tables = [_ts(rng, "a"), _ts(rng, "b"), _ts(rng, "c"), _ts(rng, "a")]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == [3]  # the 4th table clashes; the chain drops its column


def test_value_column_named_like_first_index_stops_run(spy: list[int]) -> None:
    rng = random.Random(6)
    a, b = _ts(rng, "a"), _ts(rng, "b", index="charttime")
    c = _ts(rng, "c", index="charttime")
    c.df = c.df.with_columns(pl.col("c").alias("t"))  # data column named like a's index
    tables = [a, b, c]
    # the chain itself cannot rename c's index onto an existing column; the
    # single-pass path must not mask that (same error, fast path not taken)
    with pytest.raises(pl.exceptions.DuplicateError):
        _chain(tables)
    with pytest.raises(pl.exceptions.DuplicateError):
        _merge_non_empty(tables)
    assert spy == []


def test_key_dtype_mismatch_falls_back(spy: list[int]) -> None:
    rng = random.Random(7)
    tables = [_ts(rng, "a"), _ts(rng, "b"), _ts(rng, "c", id_dtype=pl.Int32)]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []


def test_float_ids_use_chain(spy: list[int]) -> None:
    rng = random.Random(8)
    tables = [_ts(rng, f"c{i}", id_dtype=pl.Float64) for i in range(4)]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []


def test_wintable_uses_chain(spy: list[int]) -> None:
    rng = random.Random(9)
    base = _ts(rng, "w")
    win = WinTable(
        base.df.with_columns(pl.lit(timedelta(hours=1)).cast(US).alias("dur")),
        id_vars=["sid"],
        index_var="t",
        interval=H,
        dur_var="dur",
        validate=False,
        _finalize=False,
    )
    tables = [win, _ts(rng, "a"), _ts(rng, "b"), _ts(rng, "c")]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []


def test_bin_mode_mismatch_still_raises() -> None:
    rng = random.Random(10)
    tables = [_ts(rng, "a"), _ts(rng, "b"), _ts(rng, "c"), _ts(rng, "d", bin_mode=BinMode.RIGHT)]
    with pytest.raises(ValueError, match="different bin_mode"):
        _chain(tables)
    with pytest.raises(ValueError, match="different bin_mode"):
        _merge_non_empty(tables)


def test_static_with_other_id_dtype_not_regrouped(spy: list[int]) -> None:
    rng = random.Random(11)
    tables = [_ts(rng, "a"), _id(rng, "s1", id_dtype=pl.Int32), _id(rng, "s2", id_dtype=pl.Int32)]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []


def test_static_units_for_foreign_columns_not_regrouped(spy: list[int]) -> None:
    rng = random.Random(12)
    s1, s2 = _id(rng, "s1"), _id(rng, "s2", unit="kg")
    s1.units = {"s2": "lb"}  # a unit for a column s1 does not have
    tables = [_ts(rng, "a"), s1, s2]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []


def test_mixed_tail_uses_chain(spy: list[int]) -> None:
    rng = random.Random(13)
    tables = [_ts(rng, "a"), _ts(rng, "b"), _ts(rng, "c"), _id(rng, "s"), _ts(rng, "d")]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == [3]


def test_string_ids(spy: list[int]) -> None:
    rng = random.Random(14)
    tables = [_ts(rng, f"c{i}") for i in range(4)]
    for t in tables:
        t.df = t.df.with_columns(pl.col("sid").cast(pl.String))
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == [4]


def test_input_tables_not_mutated() -> None:
    rng = random.Random(15)
    tables = [_ts(rng, f"c{i}", index=("t" if i % 2 else "charttime")) for i in range(4)]
    before = [(t.df.clone(), t.index_var, dict(t.units or {})) for t in tables]
    _merge_non_empty(tables)
    for t, (df, idx, units) in zip(tables, before, strict=True):
        assert t.df.equals(df) and t.index_var == idx and (t.units or {}) == units


@pytest.mark.parametrize("seed", range(60))
def test_static_regroup_with_foreign_units_matches_chain(seed: int) -> None:
    """Units on any table may name columns of later tables (or absent ones)."""
    rng = random.Random(4000 + seed)
    ts = [_ts(rng, f"v{i}") for i in range(rng.randint(1, 5))]
    ids = [_id(rng, f"s{i}") for i in range(rng.randint(2, 4))]
    tables = ts + ids
    names = [c for t in tables for c in t.columns if c not in t.meta_vars()] + ["absent"]
    for i, t in enumerate(tables):
        if rng.random() < 0.6:
            t.units = dict.fromkeys(rng.sample(names, rng.randint(1, 3)), f"u{i}")
    _assert_same(_merge_non_empty(tables), _chain(tables))


def test_wintable_then_static_matches_chain(spy: list[int]) -> None:
    rng = random.Random(16)
    base = _ts(rng, "w")
    win = WinTable(
        base.df.with_columns(pl.lit(timedelta(hours=1)).cast(US).alias("dur")),
        id_vars=["sid"],
        index_var="t",
        interval=H,
        dur_var="dur",
        validate=False,
        _finalize=False,
    )
    tables = [win, _id(rng, "s1"), _id(rng, "s2")]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []


# ---------------------------------------------------------------------------
# single-pass internals: value placement, input order, duplicate detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_sorted_and_shuffled_members_match_chain(seed: int, spy: list[int]) -> None:
    """Members already in key order take the no-gather path; others are permuted."""
    rng = random.Random(5000 + seed)
    tables = [_ts(rng, f"c{i}", density=rng.choice([0.2, 0.8])) for i in range(rng.randint(3, 7))]
    for t in tables:
        if rng.random() < 0.5:
            t.df = t.df.sort(t.meta_vars())
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == [len(tables)]


def test_exotic_value_dtypes_match_chain(spy: list[int]) -> None:
    """Scatter-able (categorical, enum, date, duration, binary) and gather-only
    (list, struct, null) value columns are placed identically to the chain."""
    rng = random.Random(17)
    base = [_ts(rng, f"b{i}", density=0.6) for i in range(3)]

    def with_col(t: TsTable, name: str, expr: pl.Expr) -> TsTable:
        df = t.df.with_columns(expr.alias(name)).drop(t.columns[-1])
        return TsTable(
            df, id_vars=["sid"], index_var="t", interval=H, validate=False, _finalize=False
        )

    n = pl.int_range(pl.len())
    extra = [
        with_col(_ts(rng, "x"), "cat", pl.format("c{}", n % 3).cast(pl.Categorical)),
        with_col(_ts(rng, "x"), "enm", pl.format("e{}", n % 2).cast(pl.Enum(["e0", "e1"]))),
        with_col(_ts(rng, "x"), "day", pl.date(2020, 1, 1) + pl.duration(days=n)),
        with_col(_ts(rng, "x"), "dur", pl.duration(minutes=n)),
        with_col(_ts(rng, "x"), "bin", pl.format("b{}", n).cast(pl.Binary)),
        with_col(_ts(rng, "x"), "lst", pl.concat_list(n, n + 1)),
        with_col(_ts(rng, "x"), "stc", pl.struct(n.alias("a"))),
        with_col(_ts(rng, "x"), "nul", pl.lit(None)),
    ]
    tables = base + extra
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == [len(tables)]


@pytest.mark.parametrize("seed", range(30))
def test_duplicates_interleaved_with_other_members_detected(seed: int, spy: list[int]) -> None:
    """A member's duplicate key also present in other members must still be
    caught (equal keys are grouped in member order by the stable sort)."""
    rng = random.Random(6000 + seed)
    tables = [_ts(rng, f"c{i}", density=1.0, n_ids=3, n_times=4) for i in range(5)]
    victim = rng.randint(0, 4)
    t = tables[victim]
    t.df = pl.concat([t.df, t.df.sample(1, seed=seed)])  # one duplicated full key
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == ([victim] if victim >= merge_mod._MIN_TS_RUN else [])


def test_static_run_with_duplicate_ids_uses_chain(spy: list[int]) -> None:
    rng = random.Random(18)
    s1, s2 = _id(rng, "s1"), _id(rng, "s2")
    s2.df = pl.concat([s2.df, s2.df.head(1)])
    tables = [_ts(rng, "a"), s1, s2]
    _assert_same(_merge_non_empty(tables), _chain(tables))
    assert spy == []
