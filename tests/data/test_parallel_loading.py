"""Test concept-level parallel loading (``n_workers``) and the Polars thread-pool cap.

Unit tests need no data. With ``PRICU_TEST_DATA`` set, the integration tests compare
parallel and serial loads on ``mimic_demo``. They compare frames only and never print
values.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import pricu._threads as threads_mod
import pricu.data.concepts as concepts_mod
from pricu._threads import (
    POLARS_THREAD_CAP,
    KeyedLocks,
    available_cpus,
    configure_polars_threads,
    default_polars_threads,
    resolve_n_workers,
)
from pricu.config.loader import list_available_sources, load_concept_cfg
from pricu.config.models import ConceptConfig
from pricu.core.tables import BinMode, IdTable, TsTable
from pricu.data._parallel import _chain_lengths, plan_concepts, prefetch_concepts
from pricu.data.concepts import (
    ConceptUnavailableError,
    _ConceptMemo,
    _sub_concept_calls,
    load_concept,
    load_concepts,
)

H = timedelta(hours=1)


# ---------------------------------------------------------------------------
# Polars thread cap and worker-count validation
# ---------------------------------------------------------------------------


class TestPolarsThreadCap:
    def test_default_is_cap_bounded_by_cpus(self) -> None:
        assert default_polars_threads() == min(POLARS_THREAD_CAP, available_cpus())
        assert POLARS_THREAD_CAP == 8

    def test_available_cpus_positive(self) -> None:
        assert available_cpus() >= 1

    def test_sets_variable_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("POLARS_MAX_THREADS", raising=False)
        assert configure_polars_threads() == default_polars_threads()
        assert os.environ["POLARS_MAX_THREADS"] == str(default_polars_threads())

    def test_blank_variable_counts_as_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("POLARS_MAX_THREADS", "  ")
        assert configure_polars_threads() == default_polars_threads()

    @pytest.mark.parametrize("user_value", ["1", "3", "32"])
    def test_user_setting_wins(self, monkeypatch: pytest.MonkeyPatch, user_value: str) -> None:
        monkeypatch.setenv("POLARS_MAX_THREADS", user_value)
        assert configure_polars_threads() is None
        assert os.environ["POLARS_MAX_THREADS"] == user_value

    @pytest.mark.parametrize("cpus", [1, 2, 7, 8, 9, 64])
    def test_small_machines_get_fewer_threads(
        self, monkeypatch: pytest.MonkeyPatch, cpus: int
    ) -> None:
        monkeypatch.setattr(threads_mod, "available_cpus", lambda: cpus)
        assert threads_mod.default_polars_threads() == min(8, cpus)

    def test_import_applies_cap_in_fresh_interpreter(self, tmp_path: Path) -> None:
        """End to end: importing pricu sizes the pool, a user value overrides it."""
        import subprocess
        import sys

        src = Path(concepts_mod.__file__).parents[2]
        # Polars sizes its pool on import, so pricu must be imported first.
        code = "import pricu, polars as pl; print(pl.thread_pool_size())"
        env = {k: v for k, v in os.environ.items() if k != "POLARS_MAX_THREADS"}
        env["PYTHONPATH"] = str(src)
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        assert int(out.stdout.strip()) == default_polars_threads()
        env["POLARS_MAX_THREADS"] = "3"
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        assert int(out.stdout.strip()) == 3


class TestResolveNWorkers:
    @pytest.mark.parametrize(("value", "expected"), [(None, 1), (1, 1), (4, 4), (64, 64)])
    def test_valid(self, value: int | None, expected: int) -> None:
        assert resolve_n_workers(value) == expected

    @pytest.mark.parametrize("value", [0, -1, -4, True, False, 1.5, "2"])
    def test_invalid(self, value: object) -> None:
        with pytest.raises(ValueError, match="n_workers"):
            resolve_n_workers(value)  # type: ignore[arg-type]

    def test_public_functions_validate(self) -> None:
        with pytest.raises(ValueError, match="n_workers"):
            load_concepts(["hr"], None, n_workers=0)  # type: ignore[call-overload]
        with pytest.raises(ValueError, match="n_workers"):
            load_concept("hr", None, n_workers=-1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# KeyedLocks (single-flight cache fills)
# ---------------------------------------------------------------------------


class TestKeyedLocks:
    def test_same_key_same_lock(self) -> None:
        locks = KeyedLocks()
        assert locks("a") is locks("a")
        assert locks("a") is not locks("b")

    def test_single_flight_fill(self) -> None:
        """Concurrent misses on one key compute once; other keys are not blocked."""
        locks = KeyedLocks()
        cache: dict[str, int] = {}
        calls: list[str] = []
        start = threading.Barrier(8)

        def fill(key: str) -> int:
            start.wait()
            if key in cache:
                return cache[key]
            with locks(key):
                if key not in cache:
                    calls.append(key)
                    time.sleep(0.02)
                    cache[key] = len(key)
                return cache[key]

        ts = [threading.Thread(target=fill, args=("k" * (i % 2 + 1),)) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert sorted(calls) == ["k", "kk"]

    def test_id_caches_are_single_flight(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``id_windows`` computes a source's windows once under concurrent misses."""
        import pricu.data.id_windows as idw

        calls: list[int] = []

        def slow_helper(env: object) -> pl.DataFrame:
            calls.append(1)
            time.sleep(0.05)
            return pl.DataFrame({"x": [1]})

        class _Cfg:
            name = "__single_flight_test__"

        class _Env:
            config = _Cfg()

        monkeypatch.setattr(idw, "_resolve_helper", lambda env: slow_helper)
        idw._id_win_cache.pop("__single_flight_test__", None)
        try:
            ts = [threading.Thread(target=idw.id_windows, args=(_Env(),)) for _ in range(6)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            assert len(calls) == 1
        finally:
            idw._id_win_cache.pop("__single_flight_test__", None)


# ---------------------------------------------------------------------------
# Memo: thread safety and recorded errors
# ---------------------------------------------------------------------------


def _key(name: str, **kw: object) -> tuple:
    args: dict = {
        "interval": H,
        "bin_mode": BinMode.LEFT,
        "aggregate": None,
        "id_type": None,
        "patid_token": None,
        "max_grid_span": None,
    }
    args.update(kw)
    return _ConceptMemo.make_key(name, **args)


def _ts(name: str = "hr") -> TsTable:
    return TsTable(
        pl.DataFrame(
            {"sid": [1, 1], "t": [timedelta(0), H], name: [60.0, 70.0]},
            schema={"sid": pl.Int64, "t": pl.Duration("us"), name: pl.Float64},
        ),
        id_vars=["sid"],
        index_var="t",
        interval=H,
    )


class TestMemoErrors:
    def test_recorded_error_is_reraised(self) -> None:
        memo = _ConceptMemo()
        err = ConceptUnavailableError("nope")
        memo.put_error(_key("x"), err)
        assert _key("x") in memo
        with pytest.raises(ConceptUnavailableError, match="nope"):
            memo.get(_key("x"))
        with pytest.raises(ConceptUnavailableError):
            memo.get(_key("x"))

    def test_value_takes_precedence_over_error(self) -> None:
        memo = _ConceptMemo()
        memo.put(_key("hr"), _ts())
        memo.put_error(_key("hr"), ValueError("late"))
        got = memo.get(_key("hr"))
        assert got is not None and got.df.equals(_ts().df)

    def test_contains_and_len(self) -> None:
        memo = _ConceptMemo()
        assert _key("hr") not in memo and len(memo) == 0
        memo.put(_key("hr"), _ts())
        assert _key("hr") in memo and len(memo) == 1

    def test_concurrent_put_get(self) -> None:
        memo = _ConceptMemo()
        keys = [_key(f"c{i}") for i in range(200)]

        def worker(offset: int) -> None:
            for i, k in enumerate(keys):
                if (i + offset) % 2:
                    memo.put(k, _ts())
                else:
                    memo.get(k)

        ts = [threading.Thread(target=worker, args=(o,)) for o in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert len(memo) == len(keys)
        assert memo.hits + memo.misses == 4 * len(keys)


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


def _plan(names: list[str], interval: timedelta = H, aggregate: bool | str | None = None) -> dict:
    return plan_concepts(
        names,
        interval=interval,
        aggregate=aggregate,
        key_for=lambda n, iv, agg: (n, iv, agg),
    )


def _expected_tree(name: str, iv: timedelta, agg: bool | str | None, out: set) -> None:
    """Reference expansion, written independently of the planner."""
    if (name, iv, agg) in out:
        return
    out.add((name, iv, agg))
    cfg = load_concept_cfg(name)
    if cfg.is_recursive:
        for sub, sub_iv, sub_agg in _sub_concept_calls(cfg, iv, agg):
            _expected_tree(sub, sub_iv, sub_agg, out)


class TestPlanner:
    @pytest.mark.parametrize("name", ["sofa", "sirs", "qsofa", "sep3", "news", "hr", "gcs"])
    def test_nodes_match_reference_expansion(self, name: str) -> None:
        expected: set = set()
        _expected_tree(name, H, None, expected)
        assert set(_plan([name])) == expected

    def test_edges_follow_sub_concepts(self) -> None:
        nodes = _plan(["sofa"])
        cfg = load_concept_cfg("sofa")
        root = nodes[("sofa", H, None)]
        assert root.deps == set(_sub_concept_calls(cfg, H, None))
        assert not root.parents
        for dep in root.deps:
            assert ("sofa", H, None) in nodes[dep].parents

    def test_leaves_have_no_deps(self) -> None:
        for key, node in _plan(["sofa", "hr", "glu", "age"]).items():
            cfg = load_concept_cfg(node.name)
            assert bool(node.deps) == bool(cfg.is_recursive and cfg.concepts), key

    def test_shared_sub_concepts_planned_once(self) -> None:
        nodes = _plan(["qsofa", "sirs"])
        names = [n.name for n in nodes.values()]
        assert names.count("resp") == 1
        resp = next(n for n in nodes.values() if n.name == "resp")
        assert {p[0] for p in resp.parents} == {"qsofa", "sirs"}

    @pytest.mark.parametrize(
        ("own", "longest", "rate", "dur"),
        [  # minutes when the caller asks for steps of 30 minutes and of 6 hours
            (None, None, (30, 360), (30, 360)),
            (None, "01:00:00", (30, 60), (30, 60)),
            ("00:01:00", None, (1, 1), (1, 1)),
            ("00:01:00", "01:00:00", (1, 1), (1, 1)),
            ({"x_dur": "00:01:00"}, None, (30, 360), (1, 1)),
            ({"x_dur": "00:01:00"}, "01:00:00", (30, 60), (1, 1)),
        ],
    )
    def test_interval_of_the_sub_concepts(
        self,
        monkeypatch: pytest.MonkeyPatch,
        own: str | dict[str, str] | None,
        longest: str | None,
        rate: tuple[int, int],
        dur: tuple[int, int],
    ) -> None:
        """``interval`` holds for all sub-concepts, or for those that it names."""
        import pricu.data._parallel as par

        both = {"concepts": ["x_rate", "x_dur"], "interval": own, "max_interval": longest}
        cfgs = {
            name: ConceptConfig.model_validate({"name": name, "description": "", **fields})
            for name, fields in {
                "x60": {"class": "rec_cncpt", **both},
                "x_rate": {},
                "x_dur": {},
            }.items()
        }
        monkeypatch.setattr(par, "load_concept_cfg", lambda n: cfgs[n])
        for minutes, *expected in zip((30, 360), rate, dur, strict=True):
            step = timedelta(minutes=minutes)
            assert _plan(["x60"], step)[("x60", step, None)].deps == {
                (name, timedelta(minutes=m), None)
                for name, m in zip(("x_rate", "x_dur"), expected, strict=True)
            }

    def test_aggregate_override_reaches_subs(self) -> None:
        nodes = _plan(["sofa"], aggregate="max")
        root = nodes[("sofa", H, "max")]
        assert all(dep[2] == "max" for dep in root.deps)

    def test_unknown_concept_is_a_leaf(self) -> None:
        nodes = _plan(["__no_such_concept__"])
        assert list(nodes) == [("__no_such_concept__", H, None)]

    def test_cycle_is_not_expanded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Cfg:
            def __init__(self, subs: list[str]) -> None:
                self.concepts = subs
                self.is_recursive = True
                self.interval = self.max_interval = None
                self.aggregate = None

        cfgs = {"a": _Cfg(["b"]), "b": _Cfg(["a"])}
        import pricu.data._parallel as par

        monkeypatch.setattr(par, "load_concept_cfg", lambda n: cfgs[n])
        nodes = _plan(["a"])
        assert set(nodes) == {("a", H, None), ("b", H, None)}
        assert nodes[("a", H, None)].deps == {("b", H, None)}
        assert nodes[("b", H, None)].deps == set()  # back-edge dropped

    def test_chain_lengths_prioritise_deep_components(self) -> None:
        nodes = _plan(["sofa", "hr"])
        chain = _chain_lengths(nodes)
        assert chain[("sofa", H, None)] == 0
        assert chain[("hr", H, None)] == 0
        deepest = max(chain.values())
        assert deepest >= 2  # sofa -> component -> input
        for key, node in nodes.items():
            for dep in node.deps:
                assert chain[dep] >= chain[key] + 1


# ---------------------------------------------------------------------------
# Scheduler (prefetch) with a fake loader: ordering, concurrency, errors
# ---------------------------------------------------------------------------


class _FakeLoader:
    """Stand in for ``load_concept`` to record call timing and fill the memo."""

    def __init__(self, fail: dict[str, Exception] | None = None, delay: float = 0.02) -> None:
        self.fail = fail or {}
        self.delay = delay
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        # keyed like the planner test keys: (name, interval, aggregate)
        self.started: dict[tuple, float] = {}
        self.finished: dict[tuple, float] = {}
        self.calls: list[str] = []

    def __call__(self, name: str, env: object, **kw: object) -> None:
        key = (name, kw["interval"], kw["aggregate"])
        with self.lock:
            self.calls.append(name)
            self.started[key] = time.perf_counter()
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            if name in self.fail:
                raise self.fail[name]
            memo = kw["_memo"]
            assert isinstance(memo, _ConceptMemo)
            memo.put(
                _ConceptMemo.make_key(
                    name,
                    interval=kw["interval"],  # type: ignore[arg-type]
                    bin_mode=kw["bin_mode"],  # type: ignore[arg-type]
                    aggregate=kw["aggregate"],  # type: ignore[arg-type]
                    id_type=kw["id_type"],  # type: ignore[arg-type]
                    patid_token=None,
                    max_grid_span=kw["max_grid_span"],  # type: ignore[arg-type]
                ),
                _ts(),
            )
        finally:
            with self.lock:
                self.active -= 1
                self.finished[key] = time.perf_counter()


@pytest.fixture
def fake_loader(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeLoader]:
    loader = _FakeLoader()
    monkeypatch.setattr(concepts_mod, "_load_concept", loader)
    yield loader


def _prefetch(names: list[str], memo: _ConceptMemo, n: int) -> None:
    prefetch_concepts(
        names,
        None,  # type: ignore[arg-type]
        memo=memo,
        n_workers=n,
        interval=H,
        bin_mode=BinMode.LEFT,
        aggregate=None,
        id_type=None,
        patient_ids=None,
        max_grid_span=None,
    )


class TestScheduler:
    @pytest.mark.parametrize("n", [1, 2, 4, 8])
    def test_every_concept_once_and_deps_first(self, fake_loader: _FakeLoader, n: int) -> None:
        names = ["sofa", "sep3", "hr", "map", "age"]
        memo = _ConceptMemo()
        _prefetch(names, memo, n)
        plan = _plan(names)
        assert sorted(fake_loader.calls) == sorted(node.name for node in plan.values())
        assert set(fake_loader.started) == set(plan)
        for key, node in plan.items():
            for dep in node.deps:
                assert fake_loader.finished[dep] <= fake_loader.started[key]
        assert fake_loader.max_active <= n
        if n > 1:
            assert fake_loader.max_active > 1

    def test_already_memoised_are_skipped(self, fake_loader: _FakeLoader) -> None:
        memo = _ConceptMemo()
        memo.put(_key("hr"), _ts())
        _prefetch(["hr", "glu"], memo, 4)
        assert fake_loader.calls == ["glu"]

    def test_nothing_to_do(self, fake_loader: _FakeLoader) -> None:
        memo = _ConceptMemo()
        memo.put(_key("hr"), _ts())
        _prefetch(["hr"], memo, 4)
        assert fake_loader.calls == []

    def test_failures_recorded_and_parents_still_run(self, fake_loader: _FakeLoader) -> None:
        fake_loader.fail = {"sofa_resp": ConceptUnavailableError("absent"), "glu": KeyError("x")}
        memo = _ConceptMemo()
        _prefetch(["sofa", "glu"], memo, 4)
        assert "sofa" in fake_loader.calls  # parent of the failed component ran
        resp_key = next(k for k in memo._errors if k[0] == "sofa_resp")
        with pytest.raises(ConceptUnavailableError):
            memo.get(resp_key)
        with pytest.raises(KeyError):
            memo.get(_key("glu"))

    def test_keyboard_interrupt_propagates(self, fake_loader: _FakeLoader) -> None:
        fake_loader.fail = {"hr": KeyboardInterrupt()}  # type: ignore[dict-item]
        with pytest.raises(KeyboardInterrupt):
            _prefetch(["hr", "glu"], _ConceptMemo(), 2)

    def test_critical_path_starts_first(self, fake_loader: _FakeLoader) -> None:
        """With one worker, the deepest sofa input starts before a plain vital."""
        _prefetch(["hr", "sofa"], _ConceptMemo(), 1)
        plan = _plan(["hr", "sofa"])
        chain = _chain_lengths(plan)
        first = fake_loader.calls[0]
        first_key = next(k for k, v in plan.items() if v.name == first)
        assert chain[first_key] == max(chain.values())
        assert fake_loader.calls.index("hr") > 0


# ---------------------------------------------------------------------------
# Integration: parallel == serial on mimic_demo
# ---------------------------------------------------------------------------

_TEST_DATA_DIR = os.environ.get("PRICU_TEST_DATA")
_SRC = "mimic_demo"
_RAW_SUFFIXES = (".csv", ".gz", ".txt")


@pytest.fixture(scope="module")
def demo_env(tmp_path_factory: pytest.TempPathFactory) -> object:
    data_dir = _TEST_DATA_DIR or ""
    if not data_dir or _SRC not in list_available_sources():
        pytest.skip("PRICU_TEST_DATA with mimic_demo not available")
    real = Path(data_dir).resolve() / _SRC
    if not real.is_dir():
        pytest.skip("mimic_demo not in PRICU_TEST_DATA")
    from pricu.data.env import attach_src
    from pricu.data.importer import import_src

    tmp = tmp_path_factory.mktemp("parallel_demo")
    target = tmp / _SRC
    target.mkdir()
    # Link only raw inputs so import writes stay in the temporary directory.
    for item in real.iterdir():
        if item.is_file() and item.name.lower().endswith(_RAW_SUFFIXES):
            (target / item.name).symlink_to(item)
    import_src(_SRC, data_dir=tmp, verbose=False)
    return attach_src(_SRC, data_dir=tmp)


_SET = ["hr", "map", "glu", "crea", "urine", "gcs", "sofa", "sirs", "qsofa", "age", "sex"]


def _frames_equal(a: IdTable | TsTable, b: IdTable | TsTable, *, any_order: bool = False) -> None:
    assert type(a) is type(b)
    assert a.meta_vars() == b.meta_vars()
    assert a.units == b.units
    if any_order:
        keys = a.meta_vars()
        assert_frame_equal(a.df.sort(keys), b.df.sort(keys))
    else:
        assert_frame_equal(a.df, b.df)


@pytest.mark.parametrize("n", [2, 4])
def test_load_concepts_parallel_equals_serial(demo_env: object, n: int) -> None:
    serial = load_concepts(_SET, demo_env, interval=H)  # type: ignore[call-overload]
    par = load_concepts(_SET, demo_env, interval=H, n_workers=n)  # type: ignore[call-overload]
    assert isinstance(serial, (IdTable, TsTable)) and isinstance(par, (IdTable, TsTable))
    _frames_equal(serial, par)


def test_load_concepts_dict_parallel_equals_serial(demo_env: object) -> None:
    serial = load_concepts(_SET, demo_env, merge=False)  # type: ignore[call-overload]
    par = load_concepts(_SET, demo_env, merge=False, n_workers=4)  # type: ignore[call-overload]
    assert isinstance(serial, dict) and isinstance(par, dict)
    assert list(serial) == list(par)
    for name in serial:
        # Per-concept tables have no row-order guarantee. The merged result is
        # sorted and supports exact comparison.
        _frames_equal(serial[name], par[name], any_order=True)


def test_cache_false_parallel_equals_serial(demo_env: object) -> None:
    serial = load_concepts(["sofa", "hr"], demo_env, cache=False)  # type: ignore[call-overload]
    par = load_concepts(["sofa", "hr"], demo_env, cache=False, n_workers=3)  # type: ignore[call-overload]
    _frames_equal(serial, par)


@pytest.mark.parametrize("name", ["sofa", "qsofa", "hr", "age"])
def test_load_concept_parallel_equals_serial(demo_env: object, name: str) -> None:
    _frames_equal(
        load_concept(name, demo_env),  # type: ignore[arg-type]
        load_concept(name, demo_env, n_workers=4),  # type: ignore[arg-type]
    )


def test_errors_match_serial(demo_env: object) -> None:
    """An unknown concept raises in a parallel load exactly as in a serial one."""
    names = ["hr", "__no_such_concept__", "sofa"]
    for workers in (1, 4):
        with pytest.raises(KeyError, match="__no_such_concept__"):
            load_concepts(names, demo_env, merge=False, n_workers=workers)  # type: ignore[call-overload]
    with pytest.raises(KeyError):
        load_concept("__no_such_concept__", demo_env, n_workers=4)  # type: ignore[arg-type]


def test_extract_ts_parallel_equals_serial(demo_env: object) -> None:
    from pricu.data.cohort import extract_ts

    kw = {"interval": H, "clip": True, "static": ["age", "sex"]}
    dyn1, sta1 = extract_ts(["hr", "map", "sofa"], demo_env, **kw)  # type: ignore[arg-type]
    dyn4, sta4 = extract_ts(["hr", "map", "sofa"], demo_env, n_workers=4, **kw)  # type: ignore[arg-type]
    _frames_equal(dyn1, dyn4)
    _frames_equal(sta1, sta4)
