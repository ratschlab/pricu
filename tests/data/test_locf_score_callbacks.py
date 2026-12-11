"""Downstream equivalence of the ``slide(locf)`` fast path in the score callbacks.

``gcs``, ``sirs_score``, ``qsofa_score(4)``, ``news_score`` and ``mews_score`` are the
only callbacks that call ``slide`` with a pure ``locf`` map. Each is run on synthetic
sub-concept tables shaped like typical inputs (sparse, irregular, hourly, different row
sets per sub-concept so the outer merge leaves gaps) twice: once with the production
vectorised ``slide`` and once with ``slide`` swapped for the frozen loop oracle from
``tests/core/test_ts_utils.py``. The callback outputs must be identical.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pricu.core import ts_utils
from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data.callbacks import concept_callbacks as cc
from tests.core.test_ts_utils import slide_loop_oracle

H = timedelta(hours=1)
US_PER_H = 3_600_000_000
AVPU = ["A", "V", "P", "U"]

SubTables = dict[str, IdTable | TsTable]

# name -> value generator (ranges chosen so every scoring bin is hit)
_GEN: dict[str, Callable[[random.Random], Any]] = {
    "egcs": lambda r: float(r.randint(1, 4)),
    "vgcs": lambda r: float(r.randint(1, 5)),
    "mgcs": lambda r: float(r.randint(1, 6)),
    "tgcs": lambda r: float(r.randint(3, 15)),
    "gcs": lambda r: float(r.randint(3, 15)),
    "hr": lambda r: float(r.randint(30, 150)),
    "temp": lambda r: round(r.uniform(33.0, 41.0), 1),
    "resp": lambda r: float(r.randint(5, 35)),
    "wbc": lambda r: round(r.uniform(1.0, 20.0), 1),
    "pco2": lambda r: float(r.randint(20, 60)),
    "bnd": lambda r: float(r.randint(0, 15)),
    "sbp": lambda r: float(r.randint(60, 230)),
    "o2sat": lambda r: float(r.randint(85, 100)),
    "avpu": lambda r: r.choice(AVPU),
    "supp_o2": lambda r: r.choice([True, False]),
    "ett_gcs": lambda r: True,
}
_DTYPE: dict[str, pl.DataType | type[pl.DataType]] = {
    "avpu": pl.String,
    "supp_o2": pl.Boolean,
    "ett_gcs": pl.Boolean,
}


def _sub_table(rng: random.Random, name: str, n_ids: int, density: float) -> TsTable:
    """Sparse hourly observations of one sub-concept (unique (id, time) rows)."""
    ids: list[int] = []
    times: list[timedelta] = []
    vals: list[Any] = []
    for i in range(n_ids):
        horizon = rng.randint(1, 60)
        for h in range(-2, horizon):
            if rng.random() < density:
                ids.append(1000 + i)
                times.append(timedelta(hours=h))
                vals.append(_GEN[name](rng))
    df = pl.DataFrame(
        {"stay_id": ids, "charttime": times, name: vals},
        schema={
            "stay_id": pl.Int64,
            "charttime": pl.Duration("us"),
            name: _DTYPE.get(name, pl.Float64),
        },
    )
    return TsTable(df, id_vars=["stay_id"], index_var="charttime", interval=H)


def _sub_tables(seed: int, names: list[str], n_ids: int = 40) -> SubTables:
    rng = random.Random(seed)
    # different density per sub-concept: vitals dense-ish, labs / gcs sparse
    return {n: _sub_table(rng, n, n_ids, rng.choice([0.08, 0.2, 0.5])) for n in names}


def _patched_slide(monkeypatch: pytest.MonkeyPatch) -> None:
    def old_slide(
        x: TsTable,
        agg_map: Any,
        before: timedelta,
        after: timedelta = timedelta(0),
        **kwargs: Any,
    ) -> TsTable:
        return slide_loop_oracle(x, agg_map, before, after, **kwargs)

    monkeypatch.setattr(ts_utils, "slide", old_slide)


def _run_both(
    monkeypatch: pytest.MonkeyPatch,
    callback: Callable[..., TsTable | IdTable],
    sub_tables: SubTables,
    **kwargs: Any,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    fast_calls: list[int] = []
    orig_fast = ts_utils._slide_locf

    def spy(*a: Any, **k: Any) -> pl.DataFrame:
        fast_calls.append(1)
        return orig_fast(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(ts_utils, "_slide_locf", spy)
        new = callback(sub_tables, interval=H, **kwargs)
    assert isinstance(new, TsTable)
    assert fast_calls, "production run did not take the vectorised locf path"
    with monkeypatch.context() as m:
        _patched_slide(m)
        old = callback(sub_tables, interval=H, **kwargs)
    assert isinstance(old, TsTable)
    return new.df, old.df


@pytest.mark.parametrize("seed", range(4))
class TestScoreCallbacksUnchanged:
    @pytest.mark.parametrize("win", [timedelta(hours=24), timedelta(hours=6), timedelta(hours=1)])
    def test_sirs(self, monkeypatch: pytest.MonkeyPatch, seed: int, win: timedelta) -> None:
        subs = _sub_tables(seed, ["temp", "hr", "resp", "wbc", "pco2", "bnd"])
        new, old = _run_both(monkeypatch, cc.sirs_score, subs, win_length=win)
        assert new.height > 0
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("callback", [cc.qsofa_score, cc.qsofa_score4], ids=["qsofa", "qsofa4"])
    def test_qsofa(
        self,
        monkeypatch: pytest.MonkeyPatch,
        seed: int,
        callback: Callable[..., TsTable | IdTable],
    ) -> None:
        subs = _sub_tables(seed, ["gcs", "sbp", "resp"])
        new, old = _run_both(monkeypatch, callback, subs)
        assert new.height > 0
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("win", [timedelta(hours=24), timedelta(hours=4)])
    def test_news(self, monkeypatch: pytest.MonkeyPatch, seed: int, win: timedelta) -> None:
        subs = _sub_tables(seed, ["hr", "avpu", "supp_o2", "o2sat", "temp", "sbp", "resp"])
        new, old = _run_both(monkeypatch, cc.news_score, subs, win_length=win)
        assert new.height > 0
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("win", [timedelta(hours=24), timedelta(hours=4)])
    def test_mews(self, monkeypatch: pytest.MonkeyPatch, seed: int, win: timedelta) -> None:
        subs = _sub_tables(seed, ["hr", "avpu", "temp", "sbp", "resp"])
        new, old = _run_both(monkeypatch, cc.mews_score, subs, win_length=win)
        assert new.height > 0
        assert_frame_equal(new, old, check_exact=True)

    @pytest.mark.parametrize("sed_impute", ["max", "verb", "none"])
    @pytest.mark.parametrize("set_na_max", [True, False])
    def test_gcs_ts_sedation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        seed: int,
        sed_impute: str,
        set_na_max: bool,
    ) -> None:
        subs = _sub_tables(seed, ["egcs", "vgcs", "mgcs", "tgcs", "ett_gcs"])
        new, old = _run_both(
            monkeypatch, cc.gcs, subs, sed_impute=sed_impute, set_na_max=set_na_max
        )
        assert new.height > 0
        assert_frame_equal(new, old, check_exact=True)

    def test_gcs_win_tbl_sedation(self, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
        """ett_gcs as a window table (derived from mech_vent), as the concept produces it."""
        subs = _sub_tables(seed, ["egcs", "vgcs", "mgcs", "tgcs"])
        rng = random.Random(seed + 1)
        rows = [
            (1000 + i, timedelta(hours=rng.randint(0, 20)), timedelta(hours=rng.randint(1, 15)))
            for i in range(0, 40, 3)
        ]
        win = pl.DataFrame(
            {
                "stay_id": [r[0] for r in rows],
                "charttime": [r[1] for r in rows],
                "mv_dur": [r[2] for r in rows],
                "ett_gcs": [True] * len(rows),
            },
            schema={
                "stay_id": pl.Int64,
                "charttime": pl.Duration("us"),
                "mv_dur": pl.Duration("us"),
                "ett_gcs": pl.Boolean,
            },
        )
        subs["ett_gcs"] = WinTable(
            win, id_vars=["stay_id"], index_var="charttime", dur_var="mv_dur", interval=H
        )
        new, old = _run_both(monkeypatch, cc.gcs, subs)
        assert new.height > 0
        assert_frame_equal(new, old, check_exact=True)


def test_score_callbacks_with_missing_component_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """A concept table that is entirely empty must still flow through (cols in agg_map absent)."""
    subs = _sub_tables(0, ["gcs", "sbp", "resp"])
    subs["sbp"] = TsTable(
        subs["sbp"].df.head(0), id_vars=["stay_id"], index_var="charttime", interval=H
    )
    new, old = _run_both(monkeypatch, cc.qsofa_score, subs)
    assert_frame_equal(new, old, check_exact=True)
