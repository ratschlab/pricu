"""``IdTable._post_init`` skips drop_nulls / sort only when they are the identity.

The finalized frame must be exactly what the unconditional
``drop_nulls(meta) -> sort(meta, maintain_order=True) -> select(meta + data)``
produces, for every key dtype, with ties, nulls and already-sorted or shuffled
input. ``_is_sorted_by`` may say "not sorted" spuriously (that only costs a
sort) but must never say "sorted" for a frame the stable sort would reorder.
"""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta

import polars as pl
import pytest
from polars._typing import PolarsDataType

from pricu.core.tables import IdTable, TsTable, WinTable, _is_sorted_by

H = timedelta(hours=1)
M = timedelta(minutes=1)  # random test durations are whole minutes


def _old_finalize(df: pl.DataFrame, meta: list[str]) -> pl.DataFrame:
    df = df.drop_nulls(subset=meta).sort(by=meta, maintain_order=True)
    return df.select(meta + [c for c in df.columns if c not in meta])


def _assert_identical(got: pl.DataFrame, ref: pl.DataFrame) -> None:
    """Same values, and the same metadata Polars kernels key their algorithm on.

    Polars picks e.g. group-by / aggregation strategies (and with them float
    summation order) from the sorted flags and the chunk layout, so a frame that
    is merely ``equals`` can still yield last-bit different results downstream.
    """
    assert got.equals(ref)
    assert {c: got[c].flags for c in got.columns} == {c: ref[c].flags for c in ref.columns}
    # The chunk layout is not pinned: Polars may return a frame whose key is
    # already flagged sorted unchanged (chunks kept) instead of rechunking it.


def _perturb(rng: random.Random, df: pl.DataFrame) -> pl.DataFrame:
    """Multi-chunk layout and/or a (truthful) sorted flag on a data column."""
    if df.height > 2 and rng.random() < 0.5:
        cut = rng.randint(1, df.height - 1)
        df = pl.concat([df.slice(0, cut), df.slice(cut)], rechunk=False)
    if df.height > 1 and rng.random() < 0.3 and df["v"].is_sorted():
        df = df.with_columns(pl.col("v").set_sorted())
    return df


def _rand_val(rng: random.Random, dtype: PolarsDataType) -> object:
    if dtype == pl.String:
        return rng.choice(["a", "b", "ab", "B", "é", "ß", "z", "", "aa", "Ω"])
    if dtype == pl.Duration("us"):
        return timedelta(minutes=rng.randint(-5, 5))
    if dtype == pl.Datetime("us"):
        return datetime(2020, 1, 1) + timedelta(hours=rng.randint(0, 4))
    if dtype == pl.Date:
        return date(2020, 1, rng.randint(1, 4))
    if dtype.is_float():
        return rng.choice([0.0, -0.0, 1.5, -2.0, float("nan"), float("inf")])
    if dtype == pl.UInt32:
        return rng.randint(0, 4)
    return rng.randint(-3, 3)


KEY_DTYPES: list[PolarsDataType] = [
    pl.Int64,
    pl.Int32,
    pl.UInt32,
    pl.String,
    pl.Duration("us"),
    pl.Datetime("us"),
    pl.Date,
    pl.Float64,  # never shortcut (NaN ordering) -> always sorted
]


def _frame(
    rng: random.Random, key_dtypes: list[PolarsDataType], n: int, null_p: float
) -> pl.DataFrame:
    keys = [f"k{i}" for i in range(len(key_dtypes))]
    data: dict[str, list] = {
        k: [None if rng.random() < null_p else _rand_val(rng, dt) for _ in range(n)]
        for k, dt in zip(keys, key_dtypes, strict=True)
    }
    data["v"] = list(range(n))  # distinguishes rows, so tie order is observable
    schema = dict(zip(keys, key_dtypes, strict=True)) | {"v": pl.Int64}
    return pl.DataFrame(data, schema=schema)


@pytest.mark.parametrize("seed", range(300))
def test_is_sorted_by_never_lies(seed: int) -> None:
    rng = random.Random(seed)
    dts = [rng.choice(KEY_DTYPES) for _ in range(rng.randint(1, 3))]
    df = _frame(rng, dts, rng.randint(0, 40), null_p=0.0)
    keys = [c for c in df.columns if c != "v"]
    if rng.random() < 0.5:
        df = df.sort(keys, maintain_order=True)  # half the cases already sorted
    reference = df.equals(df.sort(keys, maintain_order=True))
    got = _is_sorted_by(df, keys)
    if got:
        assert reference, "claimed sorted but the stable sort reorders rows"
    shortcut_dtypes = all(not dt.is_float() for dt in dts)
    if shortcut_dtypes:
        assert got == reference  # and it is exact for the supported dtypes


@pytest.mark.parametrize("seed", range(200))
def test_finalized_frame_identical_to_unconditional(seed: int) -> None:
    rng = random.Random(10_000 + seed)
    id_dt = rng.choice([pl.Int64, pl.Int32, pl.String, pl.Float64])
    df = _frame(rng, [id_dt, pl.Duration("us")], rng.randint(0, 60), null_p=rng.choice([0, 0.1]))
    df = df.rename({"k0": "sid", "k1": "t"}).select("v", "t", "sid")  # meta not first
    if rng.random() < 0.5:
        df = df.drop_nulls().sort(["sid", "t"], maintain_order=True)
    df = _perturb(rng, df)
    tbl = TsTable(df, id_vars=["sid"], index_var="t", interval=M)
    _assert_identical(tbl.df, _old_finalize(df, ["sid", "t"]))
    assert tbl.df.columns == ["sid", "t", "v"]


@pytest.mark.parametrize("seed", range(60))
def test_idtable_and_wintable_identical_to_unconditional(seed: int) -> None:
    rng = random.Random(20_000 + seed)
    df = _frame(rng, [pl.Int64, pl.Duration("us"), pl.Duration("us")], 30, null_p=0.1)
    df = df.rename({"k0": "sid", "k1": "t", "k2": "dur"})
    if rng.random() < 0.5:
        df = df.drop_nulls().sort(["sid", "t", "dur"], maintain_order=True)
    df = _perturb(rng, df)
    idt = IdTable(df.drop("t", "dur"), id_vars=["sid"])
    _assert_identical(idt.df, _old_finalize(df.drop("t", "dur"), ["sid"]))
    win = WinTable(df, id_vars=["sid"], index_var="t", interval=M, dur_var="dur")
    _assert_identical(win.df, _old_finalize(df, ["sid", "t", "dur"]))


@pytest.mark.parametrize("seed", range(100))
def test_string_and_single_key_tables_identical_incl_metadata(seed: int) -> None:
    """A static table keyed by a String id, already sorted."""
    rng = random.Random(40_000 + seed)
    n = rng.randint(0, 50)
    ids = sorted(rng.choice(["a", "b", "c", "d", "e", "é"]) for _ in range(n))
    df = pl.DataFrame({"vid": ids, "v": [rng.random() for _ in range(n)]})
    if rng.random() < 0.3:
        df = df.sample(fraction=1.0, shuffle=True, seed=seed)
    df = _perturb(rng, df)
    _assert_identical(IdTable(df, id_vars=["vid"]).df, _old_finalize(df, ["vid"]))


def test_first_key_flagged_descending_is_reset_like_sort() -> None:
    df = pl.DataFrame({"sid": [1, 1, 1], "v": [3.0, 1.0, 2.0]}).with_columns(
        pl.col("sid").set_sorted(descending=True)  # constant column: truthful either way
    )
    _assert_identical(IdTable(df, id_vars=["sid"]).df, _old_finalize(df, ["sid"]))


def test_flagged_data_column_forces_real_sort() -> None:
    df = pl.DataFrame({"sid": [1, 2, 3], "v": [1.0, 2.0, 3.0]}).with_columns(
        pl.col("v").set_sorted()
    )
    out = IdTable(df, id_vars=["sid"]).df
    _assert_identical(out, _old_finalize(df, ["sid"]))
    assert not out["v"].flags["SORTED_ASC"]  # cleared, as the real sort does


def test_sorted_input_with_ties_keeps_tie_order() -> None:
    df = pl.DataFrame(
        {"sid": [1, 1, 1, 2], "t": [H, H, 2 * H, H], "v": [3, 1, 2, 0]},
        schema={"sid": pl.Int64, "t": pl.Duration("us"), "v": pl.Int64},
    )
    assert _is_sorted_by(df, ["sid", "t"])
    assert TsTable(df, id_vars=["sid"], index_var="t", interval=H)["v"].to_list() == [3, 1, 2, 0]


def test_unsorted_second_key_detected() -> None:
    df = pl.DataFrame({"sid": [1, 1, 2], "t": [2 * H, H, H]})
    assert not _is_sorted_by(df, ["sid", "t"])
    assert TsTable(df, id_vars=["sid"], index_var="t", interval=H)["t"].to_list() == [H, 2 * H, H]


def test_unsupported_dtypes_always_sort() -> None:
    cat = pl.DataFrame({"sid": ["b", "a"]}, schema={"sid": pl.Categorical})
    assert not _is_sorted_by(cat.sort("sid"), ["sid"])
    flt = pl.DataFrame({"sid": [1.0, 2.0]})
    assert not _is_sorted_by(flt, ["sid"])
    boolean = pl.DataFrame({"sid": [False, True]})
    assert not _is_sorted_by(boolean, ["sid"])


def test_missing_meta_column_still_raises() -> None:
    df = pl.DataFrame({"sid": [1], "v": [1.0]})
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        TsTable(df, id_vars=["sid"], index_var="t", interval=H, validate=False)


@pytest.mark.parametrize("seed", range(100))
def test_is_sorted_by_with_null_keys_never_lies(seed: int) -> None:
    """Direct callers may pass null keys; a null must never be mistaken for sorted."""
    rng = random.Random(30_000 + seed)
    dts = [rng.choice(KEY_DTYPES[:-1]) for _ in range(rng.randint(1, 2))]
    df = _frame(rng, dts, rng.randint(2, 20), null_p=0.3)
    keys = [c for c in df.columns if c != "v"]
    if _is_sorted_by(df, keys):
        assert df.equals(df.sort(keys, maintain_order=True))
