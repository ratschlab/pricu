"""Deterministic tie-breaks in ``_change_id`` and ``id_map``.

R's ``upgrade_id.ts_tbl()`` runs
``map[x, on = c(id, time), roll = -Inf, rollends = TRUE]`` with ``map`` from
``id_map()``, an ``id_tbl`` keyed by the source id whose rows sharing a source
id follow ``id_windows()`` (keyed by the innermost id).  When several target
windows of one source id share an end (e.g. several operations within one ICU
stay), data.table (checked with 1.15.0) resolves the tie as follows:

- a row rolled forward onto the shared end takes the *first* window in key
  order (smallest target id);
- a row exactly *at* the shared end is a ``mult = "all"`` match and is
  repeated once per window, in key order;
- a row after the last end (``rollends``) takes the *last* window;
- output rows follow the input (``i``) row order.

Building the map with an unordered ``unique()`` would make the window a tied
row goes to depend on the run and on the thread count.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from pricu.config.models import IdLevelConfig, SourceConfig
from pricu.data import concepts as concepts_mod
from pricu.data import id_windows as id_windows_mod
from pricu.data.env import SourceEnv, cache_token

_SRC_CFG = SourceConfig(
    name="synthetic_ties",
    id_cfg={
        "patient": IdLevelConfig(id="pid", position=1, start="dob", table="pat"),
        "hadm": IdLevelConfig(id="hid", position=2, start="admit", end="disch", table="adm"),
        "icustay": IdLevelConfig(id="sid", position=3, start="intime", end="outtime", table="icu"),
    },
    tables={},
)


def _mins(values: list[int | None]) -> pl.Series:
    return pl.Series(
        [None if v is None else timedelta(minutes=v) for v in values],
        dtype=pl.Duration("us"),
    )


def _id_map(hid: list[int], sid: list[int], shift: list[int], end: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {"hid": hid, "sid": sid, "__shift__": _mins(list(shift)), "__end__": _mins(list(end))}
    )


def _upgrade(
    monkeypatch: pytest.MonkeyPatch,
    id_map: pl.DataFrame,
    data: pl.DataFrame,
    index_var: str | None = "t",
) -> pl.DataFrame:
    monkeypatch.setattr(concepts_mod, "_build_id_map", lambda *a, **k: id_map)
    return concepts_mod._change_id(
        data,
        source_id_var="hid",
        target_id_var="sid",
        time_vars=["t"],
        env=None,  # type: ignore[arg-type]
        adapter=None,  # type: ignore[arg-type]
        src_cfg=_SRC_CFG,
        index_var=index_var,
    )


def _data(hid: list[int], times: list[int]) -> pl.DataFrame:
    return pl.DataFrame({"hid": hid, "t": _mins(list(times)), "val": list(range(len(times)))})


# Admission 1: windows 11 and 12 share the end 100 (shifts 0 and 30), window 13
# ends at 200.  Rows in input order, deliberately not sorted by time.
_TIED = ([1, 1, 1], [11, 12, 13], [0, 30, 120], [100, 100, 200])
_DATA = _data([1, 1, 1, 1, 1], [150, 100, 50, 300, 200])


@pytest.mark.parametrize("perm", [[0, 1, 2], [1, 0, 2], [2, 1, 0], [1, 2, 0]])
def test_tied_ends_follow_data_table(monkeypatch: pytest.MonkeyPatch, perm: list[int]) -> None:
    """Same result for every row order of the map (checked against data.table)."""
    id_map = _id_map(*_TIED)[perm]
    out = _upgrade(monkeypatch, id_map, _DATA)

    # val 0 (t=150) -> 13; val 1 (t=100, exact hit on the tied end) -> 11 and 12;
    # val 2 (t=50, rolled onto the tied end) -> 11 only; val 3 (t=300, after
    # the last end) -> 13 by rollends; val 4 (t=200, exact, untied) -> 13.
    assert out["val"].to_list() == [0, 1, 1, 2, 3, 4]
    assert out["sid"].to_list() == [13, 11, 12, 11, 13, 13]
    assert out["t"].to_list() == [
        timedelta(minutes=m) for m in (150 - 120, 100 - 0, 100 - 30, 50 - 0, 300 - 120, 200 - 120)
    ]
    assert out.columns == ["t", "val", "sid"]


def test_rollends_on_tied_last_end_takes_last_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """data.table case: ends (100, 200, 200) -> after 200 the last window (by id)."""
    id_map = _id_map([1, 1, 1], [13, 11, 12], [0, 5, 7], [200, 100, 200])
    out = _upgrade(monkeypatch, id_map, _data([1, 1, 1], [150, 200, 300]))
    assert out["sid"].to_list() == [12, 12, 13, 13]
    assert out["val"].to_list() == [0, 1, 1, 2]


def test_input_row_order_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows come back in input order (data.table keeps the ``i`` order)."""
    id_map = _id_map([1, 2], [10, 20], [0, 0], [1000, 1000])
    times = [70, 10, 50, 10, 30, 90]
    data = _data([2, 1, 2, 1, 1, 2], times)
    out = _upgrade(monkeypatch, id_map, data)
    assert out["val"].to_list() == list(range(len(times)))
    assert out["sid"].to_list() == [20, 10, 20, 10, 10, 20]


@pytest.mark.parametrize("perm", [[0, 1, 2], [2, 1, 0], [1, 2, 0]])
def test_plain_join_order(monkeypatch: pytest.MonkeyPatch, perm: list[int]) -> None:
    """Without an index: source id, then input order, then target id (``merge()``)."""
    id_map = _id_map([2, 1, 1], [20, 12, 11], [0, 0, 0], [5, 5, 5])[perm]
    data = _data([2, 1, 2, 1], [0, 0, 0, 0])
    out = _upgrade(monkeypatch, id_map, data, index_var=None)
    assert out["val"].to_list() == [1, 1, 3, 3, 0, 2]
    assert out["sid"].to_list() == [11, 12, 11, 12, 20, 20]


def _windows() -> pl.DataFrame:
    # Two stays of admission 1 share the start and end; rows deliberately
    # unordered and with a duplicate.
    return pl.DataFrame(
        {
            "sid": [12, 11, 21, 12],
            "sid_start": _mins([0, 0, 0, 0]),
            "sid_end": _mins([60, 60, 90, 60]),
            "hid": [1, 1, 2, 1],
            "hid_start": _mins([-30, -30, -10, -30]),
            "hid_end": _mins([500, 500, 400, 500]),
        }
    )


def test_id_map_helper_is_keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    """``id_map`` rows: unique, ordered by source id, then target id."""
    env = SourceEnv(_SRC_CFG)
    monkeypatch.setitem(id_windows_mod._id_win_cache, _SRC_CFG.name, (cache_token(env), _windows()))
    out = id_windows_mod._id_map_helper(env, "hid", "sid")
    assert out["hid"].to_list() == [1, 1, 2]
    assert out["sid"].to_list() == [11, 12, 21]
    # Rebased onto the admission start.
    assert out["sid_start"].to_list() == [timedelta(minutes=m) for m in (30, 30, 10)]


_THREAD_SCRIPT = r"""
import hashlib, sys
from datetime import timedelta
from types import SimpleNamespace
import polars as pl
from pricu.config.models import IdLevelConfig, SourceConfig
from pricu.data import concepts as C
from pricu.data import id_windows as W
from pricu.data.env import cache_token

cfg = SourceConfig(
    name="synthetic_ties_threads",
    id_cfg={
        "hadm": IdLevelConfig(id="hid", position=1, start="admit", end="disch", table="adm"),
        "icustay": IdLevelConfig(id="sid", position=2, start="intime", end="outtime", table="icu"),
    },
    tables={},
)
n = 20_000
# Each admission has three stays; the first two share start and end.
hid = [h for h in range(n) for _ in range(3)]
sid = [3 * h + k for h in range(n) for k in (2, 1, 0)]
end = [m for _ in range(n) for m in (600, 300, 300)]
start = [m for _ in range(n) for m in (400, 0, 0)]
mins = lambda xs: pl.Series([timedelta(minutes=x) for x in xs], dtype=pl.Duration("us"))
win = pl.DataFrame({
    "sid": sid, "sid_start": mins([0] * len(sid)), "sid_end": mins([e - s for e, s in zip(end, start)]),
    "hid": hid, "hid_start": mins([-s for s in start]), "hid_end": mins([900] * len(sid)),
})
env = SimpleNamespace(config=cfg)
W._id_win_cache[cfg.name] = (cache_token(env), win)
adapter = SimpleNamespace(uses_id_windows_for_id_map=True)
times = [100, 300, 450, 700]
data = pl.DataFrame({
    "hid": [h for h in range(n) for _ in times],
    "t": mins([t for _ in range(n) for t in times]),
    "val": list(range(n * len(times))),
})
out = C._change_id(data, "hid", "sid", ["t"], env, adapter, cfg, index_var="t")
h = out.hash_rows(seed=7).to_list()
print(out.height, hashlib.sha256(str(h).encode()).hexdigest())
"""


def test_change_id_independent_of_thread_count(tmp_path: Path) -> None:
    """Same rows, values and order with 1 and 8 Polars threads, and across runs."""
    src = Path(concepts_mod.__file__).parents[2]
    script = tmp_path / "ties.py"
    script.write_text(_THREAD_SCRIPT)

    def run(threads: int) -> str:
        env = {**os.environ, "POLARS_MAX_THREADS": str(threads), "PYTHONPATH": str(src)}
        out = subprocess.run(
            [sys.executable, str(script)], env=env, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()

    results = {run(1), run(8), run(8)}
    assert len(results) == 1, results
    # Per admission: t=100 goes to the first tied stay, t=300 (exact hit on
    # the tied end) to both, t=450 and t=700 (rollends) to the third stay.
    assert results.pop().split()[0] == str(20_000 * 5)
