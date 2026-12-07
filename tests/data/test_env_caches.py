"""Process-wide caches derived from an environment's tables.

The caches are keyed by source name, so a second environment with the same
source name but another data directory must not reuse them: a change of
directory warns and discards the old entries, and attaching, detaching or
re-importing a source drops them. The weight lookup cache must also key on the
interval and return the caller's own output column name.
"""

from __future__ import annotations

import warnings
from collections.abc import Generator
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from pricu.config.models import (
    ColSpec,
    ColumnConfig,
    IdLevelConfig,
    SourceConfig,
    TableConfig,
)
from pricu.data import concepts as concepts_mod
from pricu.data import env as env_mod
from pricu.data import id_windows as idw
from pricu.data import importer as importer_mod
from pricu.data.callbacks import general as general_mod
from pricu.data.env import (
    CacheToken,
    SourceEnv,
    _registry,
    attach_src,
    cache_get,
    cache_put,
    cache_token,
    detach_src,
    invalidate_src,
)
from pricu.data.importer import import_table

SRC = "p4_cache_src"
_DIR_CHANGED = "now read from"


def _tbl(name: str, **cols: ColSpec) -> TableConfig:
    return TableConfig(
        table_name=name,
        files=[f"{name}.csv"],
        cols={c: ColumnConfig(name=c, spec=s) for c, s in cols.items()},
    )


def _cfg() -> SourceConfig:
    return SourceConfig(
        name=SRC,
        id_cfg={
            "hadm": IdLevelConfig(id="hid", position=1, start="admit", table="adm"),
            "icustay": IdLevelConfig(
                id="sid", position=2, start="intime", end="outtime", table="icu"
            ),
        },
        tables={
            "adm": _tbl("adm", hid=ColSpec.INTEGER, admit=ColSpec.DATETIME),
            "icu": _tbl(
                "icu",
                sid=ColSpec.INTEGER,
                hid=ColSpec.INTEGER,
                intime=ColSpec.DATETIME,
                outtime=ColSpec.DATETIME,
            ),
            "pat": _tbl("pat", sid=ColSpec.INTEGER, wt=ColSpec.DOUBLE),
        },
    )


def _write(base: Path, table: str, df: pl.DataFrame) -> None:
    path = base / SRC / f"{table}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


@pytest.fixture(autouse=True)
def _fresh_caches() -> Generator[None, None, None]:
    idw.clear_id_caches()
    yield
    idw.clear_id_caches()


@pytest.fixture()
def two_envs(tmp_path: Path) -> tuple[SourceEnv, SourceEnv]:
    """Two environments: same source name, different data directories and contents."""
    t0 = datetime(2020, 1, 1)
    envs = []
    for tag, offset_h, weight in (("a", 0, 70.0), ("b", 5, 90.0)):
        base = tmp_path / tag
        admit = t0
        intime = t0 + timedelta(hours=offset_h)
        _write(base, "adm", pl.DataFrame({"hid": [1], "admit": [admit]}))
        _write(
            base,
            "icu",
            pl.DataFrame(
                {
                    "sid": [10],
                    "hid": [1],
                    "intime": [intime],
                    "outtime": [intime + timedelta(hours=24)],
                }
            ),
        )
        _write(base, "pat", pl.DataFrame({"sid": [10], "wt": [weight]}))
        envs.append(SourceEnv(_cfg(), base))
    return envs[0], envs[1]


def _icu_helper(env: SourceEnv) -> pl.DataFrame:
    """Stand-in id_win_helper: window start comes from the env's own icu table."""
    icu = env["icu"].df
    return icu.select(
        "sid",
        pl.col("intime")
        .dt.hour()
        .cast(pl.Int64)
        .mul(3_600_000_000)
        .cast(pl.Duration("us"))
        .alias("sid_start"),
    )


@pytest.fixture()
def stub_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(idw._ID_WIN_REGISTRY, SRC, _icu_helper)


class TestIdWindowsCache:
    def test_id_windows_not_reused_across_data_dirs(
        self, two_envs: tuple[SourceEnv, SourceEnv], stub_helper: None
    ) -> None:
        env_a, env_b = two_envs
        win_a = idw.id_windows(env_a)
        with pytest.warns(UserWarning, match=_DIR_CHANGED):
            win_b = idw.id_windows(env_b)
        # Environment b starts its stay 5 h later than environment a.
        assert win_a["sid_start"].to_list() == [timedelta(hours=0)]
        assert win_b["sid_start"].to_list() == [timedelta(hours=5)]

    def test_id_map_not_reused_across_data_dirs(
        self,
        two_envs: tuple[SourceEnv, SourceEnv],
        stub_helper: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env_a, env_b = two_envs
        # Isolate the id_map cache: the id_windows cache is bypassed so only
        # the id_map entry can be stale.
        monkeypatch.setattr(idw, "id_windows", _icu_helper)
        a = idw.id_map(env_a, "sid", "sid", in_time="s")
        with pytest.warns(UserWarning, match=_DIR_CHANGED):
            b = idw.id_map(env_b, "sid", "sid", in_time="s")
        assert a["s"].to_list() == [timedelta(hours=0)]
        assert b["s"].to_list() == [timedelta(hours=5)]


class _OriginAdapter:
    """Adapter stub: origin of ``hid`` is the env's own admission time."""

    uses_id_windows_for_id_map = False

    def compute_origin(self, env: SourceEnv, id_var: str) -> pl.DataFrame:
        return env["adm"].df.select("hid", pl.col("admit").alias("__origin__"))


class TestConceptsIdMapCache:
    def test_build_id_map_not_reused_across_data_dirs(
        self, two_envs: tuple[SourceEnv, SourceEnv]
    ) -> None:
        env_a, env_b = two_envs
        adapter = _OriginAdapter()
        src_cfg = env_a.config
        a = concepts_mod._build_id_map(env_a, adapter, src_cfg, "hid", "sid")  # type: ignore[arg-type]
        with pytest.warns(UserWarning, match=_DIR_CHANGED):
            b = concepts_mod._build_id_map(env_b, adapter, src_cfg, "hid", "sid")  # type: ignore[arg-type]
        # shift = icu start relative to admission: 0 h in env a, 5 h in env b.
        assert a["__shift__"].to_list() == [timedelta(hours=0)]
        assert b["__shift__"].to_list() == [timedelta(hours=5)]


def _fake_load_concept(
    concept_name: str, env: SourceEnv, interval: timedelta, id_type: str | None = None
) -> object:
    pat = env["pat"].df.select("sid", "wt")
    return SimpleNamespace(df=pat, id_vars=["sid"])


@pytest.fixture()
def fake_concept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(concepts_mod, "_load_concept", _fake_load_concept)


class TestConceptAggCache:
    def test_weight_lookup_not_reused_across_data_dirs(
        self, two_envs: tuple[SourceEnv, SourceEnv], fake_concept: None
    ) -> None:
        env_a, env_b = two_envs
        base = pl.DataFrame({"sid": [10], "x": [1.0]})
        a = general_mod._add_concept_to_df(base, "weight", env_a, timedelta(hours=1), "sid", "w")
        with pytest.warns(UserWarning, match=_DIR_CHANGED):
            b = general_mod._add_concept_to_df(
                base, "weight", env_b, timedelta(hours=1), "sid", "w"
            )
        assert a["w"].to_list() == [70.0]
        assert b["w"].to_list() == [90.0]

    def test_weight_lookup_honours_output_column_name(
        self, two_envs: tuple[SourceEnv, SourceEnv], fake_concept: None
    ) -> None:
        """A later caller asking for another column name gets that name."""
        env_a, _ = two_envs
        base = pl.DataFrame({"sid": [10], "x": [1.0]})
        first = general_mod._add_concept_to_df(
            base, "weight", env_a, timedelta(hours=1), "sid", "weight"
        )
        second = general_mod._add_concept_to_df(
            base, "weight", env_a, timedelta(hours=1), "sid", "patientweight"
        )
        assert "weight" in first.columns
        assert "patientweight" in second.columns
        assert second["patientweight"].to_list() == [70.0]

    def test_add_weight_to_df_second_weight_var(
        self, two_envs: tuple[SourceEnv, SourceEnv], fake_concept: None
    ) -> None:
        """Same through the public helper: weight_var differs between two callbacks."""
        env_a, _ = two_envs
        base = pl.DataFrame({"sid": [10], "x": [1.0]})
        general_mod._add_weight_to_df(base, None, env_a, timedelta(hours=1), "sid")
        out = general_mod._add_weight_to_df(
            base, "admissionweight", env_a, timedelta(hours=1), "sid"
        )
        assert out["admissionweight"].to_list() == [70.0]

    def test_cached_aggregate_is_not_renamed_in_place(
        self, two_envs: tuple[SourceEnv, SourceEnv], fake_concept: None
    ) -> None:
        """The cached frame keeps its canonical column; the alias is per call."""
        env_a, _ = two_envs
        base = pl.DataFrame({"sid": [10], "x": [1.0]})
        general_mod._add_concept_to_df(base, "weight", env_a, timedelta(hours=1), "sid", "w1")
        general_mod._add_concept_to_df(base, "weight", env_a, timedelta(hours=1), "sid", "w2")
        ((_, cached),) = general_mod._concept_agg_cache.values()
        assert cached.columns == ["sid", general_mod._AGG_COL]

    def test_weight_lookup_keyed_by_interval(
        self, two_envs: tuple[SourceEnv, SourceEnv], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The aggregate depends on the loaded concept's interval."""
        env_a, _ = two_envs

        def load(
            concept_name: str, env: SourceEnv, interval: timedelta, id_type: str | None = None
        ) -> object:
            wt = 70.0 if interval == timedelta(hours=1) else 71.0
            return SimpleNamespace(df=pl.DataFrame({"sid": [10], "wt": [wt]}), id_vars=["sid"])

        monkeypatch.setattr(concepts_mod, "_load_concept", load)
        base = pl.DataFrame({"sid": [10]})
        hourly = general_mod._add_concept_to_df(
            base, "weight", env_a, timedelta(hours=1), "sid", "w"
        )
        two_hourly = general_mod._add_concept_to_df(
            base, "weight", env_a, timedelta(hours=2), "sid", "w"
        )
        assert hourly["w"].to_list() == [70.0]
        assert two_hourly["w"].to_list() == [71.0]


class TestWeightLookupLoading:
    """Error handling and id level of the weight lookup."""

    def test_unexpected_load_error_propagates(
        self, two_envs: tuple[SourceEnv, SourceEnv], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*args: object, **kwargs: object) -> object:
            raise RuntimeError("broken weight load")

        monkeypatch.setattr(concepts_mod, "_load_concept", broken)
        base = pl.DataFrame({"sid": [10]})
        with pytest.raises(RuntimeError, match="broken weight load"):
            general_mod._add_concept_to_df(
                base, "weight", two_envs[0], timedelta(hours=1), "sid", "w"
            )

    def test_unavailable_concept_warns_and_returns_frame(
        self,
        two_envs: tuple[SourceEnv, SourceEnv],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def unavailable(*args: object, **kwargs: object) -> object:
            raise concepts_mod.ConceptUnavailableError("no weight items")

        monkeypatch.setattr(concepts_mod, "_load_concept", unavailable)
        base = pl.DataFrame({"sid": [10]})
        with caplog.at_level("WARNING"):
            out = general_mod._add_concept_to_df(
                base, "weight", two_envs[0], timedelta(hours=1), "sid", "w"
            )
        assert out.equals(base)
        assert any(
            r.levelname == "WARNING" and "no weight items" in r.message for r in caplog.records
        )

    def test_value_less_concept_warns_and_returns_frame(
        self,
        two_envs: tuple[SourceEnv, SourceEnv],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def load(*args: object, **kwargs: object) -> object:
            return SimpleNamespace(df=pl.DataFrame({"sid": [10]}), id_vars=["sid"])

        monkeypatch.setattr(concepts_mod, "_load_concept", load)
        base = pl.DataFrame({"sid": [10]})
        with caplog.at_level("WARNING"):
            out = general_mod._add_concept_to_df(
                base, "weight", two_envs[0], timedelta(hours=1), "sid", "w"
            )
        assert out.equals(base)
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_unknown_id_var_raises(
        self, two_envs: tuple[SourceEnv, SourceEnv], fake_concept: None
    ) -> None:
        base = pl.DataFrame({"nope": [10]})
        with pytest.raises(ValueError, match="nope"):
            general_mod._add_concept_to_df(
                base, "weight", two_envs[0], timedelta(hours=1), "nope", "w"
            )

    @pytest.mark.parametrize(("id_var", "level"), [("sid", "icustay"), ("hid", "hadm")])
    def test_concept_loaded_at_callers_id_level(
        self,
        two_envs: tuple[SourceEnv, SourceEnv],
        monkeypatch: pytest.MonkeyPatch,
        id_var: str,
        level: str,
    ) -> None:
        seen: list[str | None] = []

        def load(
            concept_name: str, env: SourceEnv, interval: timedelta, id_type: str | None = None
        ) -> object:
            seen.append(id_type)
            return SimpleNamespace(df=pl.DataFrame({id_var: [1], "wt": [70.0]}), id_vars=[id_var])

        monkeypatch.setattr(concepts_mod, "_load_concept", load)
        base = pl.DataFrame({id_var: [1]})
        general_mod._add_concept_to_df(base, "weight", two_envs[0], timedelta(hours=1), id_var, "w")
        assert seen == [level]


_ALL_CACHES = (
    idw._id_win_cache,
    idw._id_map_cache,
    concepts_mod._id_map_cache,
    general_mod._concept_agg_cache,
)
_NO_TOKEN: CacheToken = (Path("/nowhere"), 0, 0)


def _fill_all_caches(name: str = SRC) -> None:
    """Put one entry for source *name* into each of the four caches."""
    frame = pl.DataFrame()
    idw._id_win_cache[name] = (_NO_TOKEN, frame)
    idw._id_map_cache[(name, "sid", "sid")] = (_NO_TOKEN, frame)
    concepts_mod._id_map_cache[(name, "hid", "sid")] = (_NO_TOKEN, frame)
    general_mod._concept_agg_cache[(name, "weight", "sid", timedelta(hours=1))] = (
        _NO_TOKEN,
        frame,
    )


def _n_entries(name: str | None = None) -> int:
    """Number of entries in the four caches, optionally only of source *name*."""
    return sum(
        1
        for c in _ALL_CACHES
        for k in c
        if name is None or name == (k if isinstance(k, str) else k[0])
    )


class TestInvalidation:
    def test_same_data_dir_reuses_cache_without_warning(
        self, two_envs: tuple[SourceEnv, SourceEnv], stub_helper: None, tmp_path: Path
    ) -> None:
        env_a, _ = two_envs
        twin = SourceEnv(_cfg(), tmp_path / "a" / ".." / "a")  # same directory, spelled anew
        first = idw.id_windows(env_a)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            second = idw.id_windows(twin)
        assert second is first

    def test_directory_change_names_both_directories(
        self, two_envs: tuple[SourceEnv, SourceEnv], stub_helper: None, tmp_path: Path
    ) -> None:
        env_a, env_b = two_envs
        idw.id_windows(env_a)
        with pytest.warns(UserWarning, match=SRC) as rec:
            idw.id_windows(env_b)
        msg = str(rec[0].message)
        assert str((tmp_path / "a" / SRC).resolve()) in msg
        assert str((tmp_path / "b" / SRC).resolve()) in msg

    def test_directory_change_clears_every_cache_of_the_source(
        self, two_envs: tuple[SourceEnv, SourceEnv], stub_helper: None
    ) -> None:
        env_a, env_b = two_envs
        idw.id_windows(env_a)
        _fill_all_caches("p4_other_src")
        _fill_all_caches()
        with pytest.warns(UserWarning, match=_DIR_CHANGED):
            idw.id_windows(env_b)
        # The other source is untouched; the source keeps only the new directory's entry.
        assert _n_entries("p4_other_src") == 4
        assert set(idw._id_win_cache) == {SRC, "p4_other_src"}
        assert _n_entries(SRC) == 1

    def test_no_warning_when_nothing_is_cached(
        self, two_envs: tuple[SourceEnv, SourceEnv], stub_helper: None
    ) -> None:
        """A directory switch with no entries left to reuse needs no warning."""
        env_a, env_b = two_envs
        idw.id_windows(env_a)
        for cache in _ALL_CACHES:
            cache.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            win = idw.id_windows(env_b)
        assert win["sid_start"].to_list() == [timedelta(hours=5)]

    def test_clear_id_caches_clears_all_four(self) -> None:
        _fill_all_caches()
        assert _n_entries() == 4
        idw.clear_id_caches(SRC)
        assert _n_entries() == 0

    def test_clear_id_caches_by_source(self) -> None:
        _fill_all_caches()
        _fill_all_caches("p4_other_src")
        idw.clear_id_caches("p4_other_src")
        assert _n_entries(SRC) == 4
        assert _n_entries("p4_other_src") == 0
        idw.clear_id_caches()
        assert _n_entries() == 0

    def test_attach_and_detach_drop_entries(self, tmp_path: Path) -> None:
        _fill_all_caches()
        _fill_all_caches("p4_other_src")
        attach_src(_cfg(), tmp_path)
        try:
            assert _n_entries(SRC) == 0
            _fill_all_caches()
            detach_src(SRC)
            assert _n_entries(SRC) == 0
            assert _n_entries("p4_other_src") == 4
        finally:
            _registry.pop(SRC, None)


def _write_pat(base: Path, weight: float) -> None:
    _write(base, "pat", pl.DataFrame({"sid": [10], "wt": [weight]}))


class TestReimport:
    @pytest.fixture()
    def warmed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Generator[SourceEnv, None, None]:
        """An attached environment with its ``pat`` table loaded and id_windows derived from it."""
        monkeypatch.setitem(
            idw._ID_WIN_REGISTRY, SRC, lambda env: env["pat"].df.select("sid", "wt")
        )
        _write_pat(tmp_path, 70.0)
        env = attach_src(_cfg(), tmp_path)
        assert idw.id_windows(env)["wt"].to_list() == [70.0]
        yield env
        _registry.pop(SRC, None)

    def test_forced_reimport_refreshes_tables_and_derived_results(
        self, tmp_path: Path, warmed: SourceEnv
    ) -> None:
        """A live environment and the results derived from it see the rewritten files."""
        _write_pat(tmp_path, 80.0)
        import_table(SRC, warmed.config.tables["pat"], data_dir=tmp_path, force=True, verbose=False)
        assert warmed["pat"].df["wt"].to_list() == [80.0]
        assert idw.id_windows(warmed)["wt"].to_list() == [80.0]
        # A fresh environment on the same directory gets the new data as well.
        assert idw.id_windows(SourceEnv(_cfg(), tmp_path))["wt"].to_list() == [80.0]

    def test_replaced_environment_is_refreshed_too(self, tmp_path: Path, warmed: SourceEnv) -> None:
        """An older environment that is still referenced must not republish stale tables."""
        newer = attach_src(_cfg(), tmp_path)
        _write_pat(tmp_path, 80.0)
        import_table(SRC, warmed.config.tables["pat"], data_dir=tmp_path, force=True, verbose=False)
        assert idw.id_windows(warmed)["wt"].to_list() == [80.0]
        assert idw.id_windows(newer)["wt"].to_list() == [80.0]

    def test_invalidation_clears_derived_caches_even_if_an_environment_fails(
        self, warmed: SourceEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(self: SourceEnv) -> None:
            raise RuntimeError("clear failed")

        monkeypatch.setattr(SourceEnv, "clear_cache", broken)
        with pytest.raises(RuntimeError, match="clear failed"):
            invalidate_src(SRC, warmed._data_dir)
        assert _n_entries(SRC) == 0

    def test_clear_cache_tolerates_tables_added_meanwhile(
        self, warmed: SourceEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pat = warmed["pat"]
        original = pat.clear_cache

        def clear_and_touch_another_table() -> None:
            warmed["icu"]  # a concurrent reader adds a table
            original()

        monkeypatch.setattr(pat, "clear_cache", clear_and_touch_another_table)
        warmed.clear_cache()

    def test_failed_import_still_drops_entries(
        self, tmp_path: Path, warmed: SourceEnv, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*args: object, **kwargs: object) -> None:
            _fill_all_caches()  # something derived from the half-written tables
            raise RuntimeError("write failed")

        monkeypatch.setattr(importer_mod, "_write_imported_table", broken)
        with pytest.raises(RuntimeError, match="write failed"):
            import_table(
                SRC, warmed.config.tables["pat"], data_dir=tmp_path, force=True, verbose=False
            )
        assert _n_entries(SRC) == 0


class TestInterleavings:
    """Fills that overlap a directory change or a clear, simulated without threads."""

    @pytest.fixture()
    def cache(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple[CacheToken, str]]:
        """A registered cache, so that source-wide eviction reaches it."""
        local: dict[str, tuple[CacheToken, str]] = {}
        monkeypatch.setattr(env_mod, "_env_caches", [*env_mod._env_caches, local])
        return local

    def test_entry_of_another_directory_is_not_served(
        self, two_envs: tuple[SourceEnv, SourceEnv], cache: dict[str, tuple[CacheToken, str]]
    ) -> None:
        env_a, env_b = two_envs
        # Environment a finishes its fill after environment b already looked.
        assert cache_get(cache, SRC, env_b) is None
        cache_put(cache, SRC, cache_token(env_a), "from a")
        with pytest.warns(UserWarning, match=_DIR_CHANGED):
            assert cache_get(cache, SRC, env_b) is None
        assert cache == {}

    def test_other_key_of_another_directory_is_detected_on_a_miss(
        self, two_envs: tuple[SourceEnv, SourceEnv], fake_concept: None
    ) -> None:
        """A 2 h lookup from directory b must not leave the 1 h entry of directory a."""
        env_a, env_b = two_envs
        base = pl.DataFrame({"sid": [10]})
        general_mod._add_concept_to_df(base, "weight", env_a, timedelta(hours=1), "sid", "w")
        with pytest.warns(UserWarning, match=_DIR_CHANGED):
            out = general_mod._add_concept_to_df(
                base, "weight", env_b, timedelta(hours=2), "sid", "w"
            )
        assert out["w"].to_list() == [90.0]
        assert [k[3] for k in general_mod._concept_agg_cache] == [timedelta(hours=2)]

    def test_concurrent_first_fills_of_two_directories_do_not_coexist(
        self, two_envs: tuple[SourceEnv, SourceEnv], cache: dict[str, tuple[CacheToken, str]]
    ) -> None:
        env_a, env_b = two_envs
        token_a, token_b = cache_token(env_a), cache_token(env_b)  # same epoch
        cache_put(cache, SRC, token_a, "from a")
        with pytest.warns(UserWarning, match=_DIR_CHANGED):
            cache_put(cache, SRC, token_b, "from b")
        assert cache == {}

    def test_outdated_fill_does_not_evict_newer_entries(
        self, two_envs: tuple[SourceEnv, SourceEnv], cache: dict[str, tuple[CacheToken, str]]
    ) -> None:
        env_a, env_b = two_envs
        stale = cache_token(env_a)
        idw.clear_id_caches(SRC)  # the fill of a is outdated from here on
        cache_put(cache, SRC, cache_token(env_b), "from b")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cache_put(cache, SRC, stale, "from a")
        assert [v for _, v in cache.values()] == ["from b"]

    def test_fill_overlapping_a_clear_is_not_stored(
        self, two_envs: tuple[SourceEnv, SourceEnv], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_a, _ = two_envs
        calls: list[int] = []

        def helper(env: SourceEnv) -> pl.DataFrame:
            calls.append(1)
            idw.clear_id_caches(SRC)  # e.g. a re-import finishing while this fill runs
            return pl.DataFrame({"sid": [10]})

        monkeypatch.setitem(idw._ID_WIN_REGISTRY, SRC, helper)
        idw.id_windows(env_a)
        assert _n_entries(SRC) == 0
        idw.id_windows(env_a)
        assert len(calls) == 2

    def test_fill_overlapping_a_clear_of_everything_is_not_stored(
        self, two_envs: tuple[SourceEnv, SourceEnv], cache: dict[str, tuple[CacheToken, str]]
    ) -> None:
        env_a, _ = two_envs
        token = cache_token(env_a)
        idw.clear_id_caches()
        cache_put(cache, SRC, token, "stale")
        assert cache == {}
