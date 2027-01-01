"""Unit tests for the MEDS export on synthetic tables.

``load_concepts``, ``id_windows`` and the adapter origin are replaced by
synthetic stand-ins, so every conversion rule runs without a data source.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pricu.config.loader import load_concept_dict
from pricu.config.models import ConceptConfig, OmopMatch
from pricu.core.tables import IdTable, TsTable, WinTable
from pricu.data import meds as mx

H = timedelta(hours=1)
T0 = datetime(2150, 3, 1, 8, 30, 15)  # stay 1 admission (absolute source)
T1 = datetime(2151, 7, 2, 0, 0, 0)  # stay 2
T2 = datetime(2160, 1, 1, 12, 0, 0)  # stay 3 (subject 20)
ANCHOR = datetime(2000, 1, 1)

_OMOP_EXACT = {
    "concept_id": 3027018,
    "vocabulary_id": "LOINC",
    "concept_code": "8867-4",
    "concept_name": "Heart rate",
    "domain_id": "Measurement",
    "match": "exact",
    "source": "pricu-remap",
}
_OMOP_RELATED = {
    "concept_id": 1321341,
    "vocabulary_id": "RxNorm",
    "concept_code": "7512",
    "concept_name": "norepinephrine",
    "domain_id": "Drug",
    "match": "related",
    "source": "pricu",
}


def _cfg(name: str, **kw: Any) -> ConceptConfig:
    return ConceptConfig.model_validate({"name": name, "description": f"{name} desc", **kw})


DICT = {
    "hr": _cfg("hr", unit=["bpm", "/min"], omop=_OMOP_EXACT, category="vitals"),
    "norepi_dur": _cfg("norepi_dur", omop=_OMOP_RELATED),
    "flag": _cfg("flag", **{"class": "lgl_cncpt"}),
    "death": _cfg("death", **{"class": "lgl_cncpt"}),
    "avpu": _cfg("avpu", **{"class": "fct_cncpt"}),
    "dex": _cfg("dex", unit="ml/hr"),
    "vent": _cfg("vent", **{"class": "lgl_cncpt"}),
    "mode": _cfg("mode", **{"class": "fct_cncpt"}),
    "age": _cfg("age", unit="years"),
    "sex": _cfg("sex", **{"class": "fct_cncpt"}),
    "admission_id": _cfg("admission_id", **{"class": "integer_cncpt"}),
    "los_icu": _cfg("los_icu", unit="days"),
    "los_hosp": _cfg("los_hosp", unit="days"),
}


# --- synthetic tables: stay id column "stay". Subject 10 has stays 1 and 2, subject 20 stay 3.


def _ts(name: str, rows: list[tuple[int, float, Any]], index: str = "charttime") -> TsTable:
    df = pl.DataFrame(
        {
            "stay": [r[0] for r in rows],
            index: [timedelta(hours=r[1]) for r in rows],
            name: [r[2] for r in rows],
        },
        schema_overrides={index: pl.Duration("us")},
    )
    return TsTable(df, id_vars=["stay"], index_var=index, interval=H)


def _win(name: str, rows: list[tuple[int, float, float | None, Any]]) -> WinTable:
    df = pl.DataFrame(
        {
            "stay": [r[0] for r in rows],
            "starttime": [timedelta(hours=r[1]) for r in rows],
            "dur_var": [None if r[2] is None else timedelta(hours=r[2]) for r in rows],
            name: [r[3] for r in rows],
        },
        schema_overrides={"starttime": pl.Duration("us"), "dur_var": pl.Duration("us")},
    )
    return WinTable(df, id_vars=["stay"], index_var="starttime", interval=H, dur_var="dur_var")


def _id(name: str, rows: list[tuple[int, Any]]) -> IdTable:
    return IdTable(
        pl.DataFrame({"stay": [r[0] for r in rows], name: [r[1] for r in rows]}), id_vars=["stay"]
    )


TABLES: dict[str, IdTable] = {
    "hr": _ts("hr", [(1, 0, 80.0), (1, 1, None), (2, 2, 90.5), (3, -1, 70.0)]),
    "norepi_dur": _ts("norepi_dur", [(1, 3, 2.0)]),
    "flag": _ts("flag", [(1, 0, True), (1, 1, False), (3, 0, True)]),
    "death": _ts("death", [(2, 5, True), (3, 0, False)]),
    "avpu": _ts("avpu", [(1, 0, "A"), (1, 1, "V"), (3, 2, "A")]),
    # WinTable drops rows with null durations because duration is a metadata column.
    "dex": _win("dex", [(1, 0, 2, 10.0), (1, 1, 3, 20.0), (3, 1, 0, 6.0)]),
    "vent": _win("vent", [(1, 0, 4, True), (3, 0, 1, False)]),
    "mode": _win("mode", [(2, 0, 1, "invasive")]),
    "age": _id("age", [(1, 60.0), (2, 61.0), (3, 50.0)]),
    "sex": _id("sex", [(1, "Male"), (2, "Female"), (3, "Male")]),
    # Whole numbers that float32 cannot hold.
    "admission_id": _id("admission_id", [(1, 2**24 + 1), (2, 2**24 + 3), (3, 2**62 + 1)]),
    "los_icu": _id("los_icu", [(1, 1.5), (2, 2.0), (3, 0.5)]),
    "los_hosp": _id("los_hosp", [(1, 2.5), (2, 3.0), (3, 1.0)]),
}


def _env(name: str = "toy", hadm: bool = False, version: str | None = None) -> Any:
    levels = {
        "patient": SimpleNamespace(id="subj", position=1),
        "icustay": SimpleNamespace(id="stay", position=3),
    }
    if hadm:
        levels["hadm"] = SimpleNamespace(id="adm", position=2)
    key = name if version is None else f"{name}@{version}"
    return SimpleNamespace(
        config=SimpleNamespace(name=name, version=version, key=key, id_cfg=levels)
    )


class _Adapter:
    def __init__(self, origin: pl.DataFrame) -> None:
        self.origin = origin

    def compute_origin(self, env: Any, id_var: str) -> pl.DataFrame:
        return self.origin


def _windows(subject_start_h: list[float] | None = None) -> pl.DataFrame:
    s0 = subject_start_h or [0.0, -24.0, 0.0]
    return pl.DataFrame(
        {
            "subj": [10, 10, 20],
            "subj_start": [timedelta(hours=h) for h in s0],
            "subj_end": [timedelta(hours=100)] * 3,
            "stay": [1, 2, 3],
            "stay_start": [timedelta(0)] * 3,
            "stay_end": [timedelta(hours=36), timedelta(hours=48), None],
        }
    )


def _windows_hadm() -> pl.DataFrame:
    """Provide a hospital admission per ICU stay and omit one discharge."""
    return _windows().with_columns(
        pl.Series("adm", [100, 101, 200]),
        pl.Series("adm_end", [timedelta(hours=60), timedelta(hours=72), None]),
    )


@pytest.fixture
def toy(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Absolute-time toy source; ``state`` lets a test swap tables / origins."""
    state: dict[str, Any] = {
        "tables": dict(TABLES),
        "windows": _windows(),
        "origin": pl.DataFrame({"stay": [1, 2, 3], "__origin__": [T0, T1, T2]}),
        "calls": [],
    }

    def fake_load(names: list[str], env: Any, **kw: Any) -> dict[str, IdTable]:
        state["calls"].append((list(names), kw))
        return {n: state["tables"][n] for n in names if n in state["tables"]}

    monkeypatch.setattr(mx, "load_concepts", fake_load)
    monkeypatch.setattr(mx, "load_concept_dict", lambda: DICT)
    monkeypatch.setattr(mx, "id_windows", lambda env: state["windows"])
    monkeypatch.setattr(mx, "get_adapter", lambda name, cfg: _Adapter(state["origin"]))
    return state


def _export(
    tmp: Path, concepts: list[str], env: Any = None, **kw: Any
) -> tuple[mx.MedsExportReport, pl.DataFrame]:
    kw.setdefault("created_at", datetime(2026, 1, 1))
    rep = mx.export_meds(concepts, env or _env(), tmp, **kw)
    files = sorted((tmp / "data").rglob("*.parquet"))
    return rep, pl.concat([pl.read_parquet(f) for f in files])


def _codes(tmp: Path) -> pl.DataFrame:
    return pl.read_parquet(tmp / "metadata" / "codes.parquet")


def _rows(df: pl.DataFrame, code: str) -> pl.DataFrame:
    return df.filter(pl.col("code") == code).sort(["subject_id", "time", "stay_id"])


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------


class TestConversions:
    def test_numeric_ts(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["hr"], stay_events=False)
        hr = _rows(df, "PRICU//hr")
        assert hr["time"].to_list() == [T0, T1 + 2 * H, T2 - H]  # negative rel kept
        assert hr["subject_id"].to_list() == [10, 10, 20]
        assert hr["stay_id"].to_list() == [1, 2, 3]
        assert hr.schema["numeric_value"] == pl.Float32
        assert hr["numeric_value"].to_list() == [80.0, 90.5, 70.0]
        assert hr["end_time"].null_count() == 3
        assert rep.dropped["hr"] == {"null": 1}
        assert rep.events["hr"] == 3

    def test_ids_are_exact(self, toy: dict, tmp_path: Path) -> None:
        """Values of class ``integer_cncpt`` go to the int64 column, all others stay out of it."""
        _rep, df = _export(tmp_path, ["admission_id", "age", "dex"])
        ids = _rows(df, "PRICU//admission_id")
        assert df.schema["integer_value"] == pl.Int64
        assert ids["integer_value"].to_list() == [2**24 + 1, 2**24 + 3, 2**62 + 1]
        assert ids["numeric_value"].null_count() == 3
        assert df["integer_value"].count() == 3
        types = dict(_codes(tmp_path).select("code", "value_type").iter_rows())
        assert types["PRICU//admission_id"] == "integer" and types["PRICU//age"] == "numeric"
        ds = json.loads((tmp_path / "metadata" / "dataset.json").read_text())
        assert ds["other_extension_columns"] == ["end_time", "integer_value"]

    def test_ids_per_subject(self, toy: dict, tmp_path: Path) -> None:
        """Close IDs of one subject count as different values."""
        rep, df = _export(tmp_path, ["admission_id"], subject_static=["admission_id"])
        ids = _rows(df, "PRICU//admission_id")
        assert ids["integer_value"].to_list() == [2**24 + 1, 2**62 + 1]
        assert ids["time"].null_count() == 2
        assert rep.static_conflicts["admission_id"] == 1

    def test_default_leaves_out_parts_of_concepts(
        self, toy: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        some = {"_hr": _cfg("_hr"), "hr": DICT["hr"]}
        monkeypatch.setattr(mx, "load_concept_dict", lambda: some)
        rep = mx.export_meds(None, _env(), tmp_path, subject_static=())
        assert [names for names, _ in toy["calls"]] == [["hr"]]
        assert rep.events["hr"] == 3

    def test_logical_true_only(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["flag"], stay_events=False)
        flag = _rows(df, "PRICU//flag")
        assert flag["time"].to_list() == [T0, T2]
        assert flag["numeric_value"].null_count() == 2
        assert rep.dropped["flag"] == {"false": 1}

    def test_logical_numeric(self, toy: dict, tmp_path: Path) -> None:
        _rep, df = _export(tmp_path, ["flag"], stay_events=False, logical="numeric")
        assert sorted(_rows(df, "PRICU//flag")["numeric_value"].to_list()) == [0.0, 1.0, 1.0]

    def test_categories_in_code(self, toy: dict, tmp_path: Path) -> None:
        _rep, df = _export(tmp_path, ["avpu"], stay_events=False)
        assert sorted(df["code"].unique().to_list()) == ["PRICU//avpu//A", "PRICU//avpu//V"]
        assert df["text_value"].null_count() == df.height
        codes = _codes(tmp_path)
        val = codes.filter(pl.col("code") == "PRICU//avpu//A")
        assert val["parent_codes"].to_list() == [["PRICU//avpu"]]
        assert "PRICU//avpu" in codes["code"].to_list()  # the parent is listed too

    def test_free_text_guard(self, toy: dict, tmp_path: Path) -> None:
        _rep, df = _export(tmp_path, ["avpu"], stay_events=False, max_categories=1)
        assert df["code"].unique().to_list() == ["PRICU//avpu"]
        assert sorted(df["text_value"].to_list()) == ["A", "A", "V"]

    def test_numeric_windows(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["dex"], stay_events=False)
        start = _rows(df, "PRICU//dex")
        end = _rows(df, "PRICU//dex//END")
        # Overlapping windows keep their own end times.
        assert start["time"].to_list() == [T0, T0 + H, T2 + H]
        assert start["end_time"].to_list() == [T0 + 2 * H, T0 + 4 * H, T2 + H]
        assert start["numeric_value"].to_list() == [10.0, 20.0, 6.0]
        # zero duration -> end event at the start time
        assert end["time"].to_list() == [T0 + 2 * H, T0 + 4 * H, T2 + H]
        assert end["numeric_value"].null_count() == 3
        assert rep.events["dex"] == 6

    def test_logical_and_factor_windows(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["vent", "mode"], stay_events=False)
        assert _rows(df, "PRICU//vent")["time"].to_list() == [T0]
        assert _rows(df, "PRICU//vent//END")["time"].to_list() == [T0 + 4 * H]
        assert rep.dropped["vent"] == {"false": 1}
        assert _rows(df, "PRICU//mode//invasive")["end_time"].to_list() == [T1 + H]
        assert _rows(df, "PRICU//mode//END")["time"].to_list() == [T1 + H]

    def test_static_concepts(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["age", "sex", "los_icu"], stay_events=False)
        assert _rows(df, "PRICU//age")["time"].to_list() == [T0, T1, T2]  # ICU admission
        # ICU length of stay is emitted at discharge and omitted if discharge is missing.
        assert _rows(df, "PRICU//los_icu")["time"].to_list() == [T0 + 36 * H, T1 + 48 * H]
        assert rep.dropped["los_icu"] == {"no_discharge": 1}
        # sex: one null-time row per subject, from the first stay; conflict counted
        sex = df.filter(pl.col("code").str.starts_with("PRICU//sex"))
        assert sex["time"].null_count() == 2
        assert sorted(zip(sex["subject_id"], sex["code"], sex["stay_id"], strict=True)) == [
            (10, "PRICU//sex//Male", 1),
            (20, "PRICU//sex//Male", 3),
        ]
        assert rep.static_conflicts["sex"] == 1

    def test_los_hosp_at_hospital_discharge(self, toy: dict, tmp_path: Path) -> None:
        toy["windows"] = _windows_hadm()
        rep, df = _export(tmp_path, ["los_icu", "los_hosp"], _env(hadm=True), stay_events=False)
        assert _rows(df, "PRICU//los_icu")["time"].to_list() == [T0 + 36 * H, T1 + 48 * H]
        assert _rows(df, "PRICU//los_hosp")["time"].to_list() == [T0 + 60 * H, T1 + 72 * H]
        assert rep.dropped["los_hosp"] == {"no_discharge": 1}
        ds = json.loads((tmp_path / "metadata" / "dataset.json").read_text())
        assert ds["pricu"]["discharge_stamped"]["los_hosp"] == "hosp_discharge"

    def test_los_hosp_without_hospital_level(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["hr", "los_hosp"], stay_events=False)
        assert df.filter(pl.col("code") == "PRICU//los_hosp").height == 0
        assert rep.dropped["los_hosp"] == {"no_discharge": 3}

    def test_death_also_meds_death(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["death"], stay_events=False)
        # A death during a stay is reported at that stay's ICU discharge.
        assert _rows(df, "PRICU//death")["time"].to_list() == [T1 + 48 * H]
        assert _rows(df, "MEDS_DEATH")["time"].to_list() == [T1 + 48 * H]
        assert rep.events == {"death": 1, "MEDS_DEATH": 1}

    def test_death_once_per_subject_after_every_stay(self, toy: dict, tmp_path: Path) -> None:
        # Subject 10 dies in both stays. The source death time lies after the later discharge.
        toy["tables"]["death"] = _ts("death", [(1, 2, True), (2, 51, True), (3, 0, False)])
        toy["tables"]["hr"] = _ts("hr", [(2, 60, 99.0)])  # charted after the death
        rep, df = _export(tmp_path, ["hr", "death"])
        for code in ("PRICU//death", "MEDS_DEATH"):
            rows = _rows(df, code)
            assert rows["time"].to_list() == [T1 + 51 * H] and rows["stay_id"].to_list() == [2]
        assert rep.events["death"] == rep.events["MEDS_DEATH"] == 1
        assert rep.dropped["death"] == {"false": 1, "per_subject": 1}
        # a death before a later stay's admission moves to that stay's discharge
        toy["tables"]["death"] = _ts("death", [(1, 2, True)])
        _rep, df = _export(tmp_path / "early", ["death"])
        assert _rows(df, "MEDS_DEATH")["time"].to_list() == [T1 + 48 * H]

    def test_death_at_hospital_discharge(self, toy: dict, tmp_path: Path) -> None:
        """eicu: death is the hospital discharge status, stamped at ICU discharge by ricu."""
        toy["windows"] = _windows_hadm()
        env = _env("eicu_demo", hadm=True)
        _rep, df = _export(tmp_path, ["death"], env, stay_events=False)
        assert _rows(df, "MEDS_DEATH")["time"].to_list() == [T1 + 72 * H]
        assert _rows(df, "PRICU//death")["time"].to_list() == [T1 + 72 * H]

    def test_death_numeric(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["hr", "death"], stay_events=False, logical="numeric")
        death = _rows(df, "PRICU//death")
        assert death["numeric_value"].to_list() == [1.0, 0.0]
        assert death["time"].to_list() == [T1 + 48 * H, T2]  # false death at ICU admission
        assert _rows(df, "MEDS_DEATH")["subject_id"].to_list() == [10]
        assert (rep.events["death"], rep.events["MEDS_DEATH"]) == (2, 1)

    def test_stay_events(self, toy: dict, tmp_path: Path) -> None:
        rep, df = _export(tmp_path, ["hr"])
        assert _rows(df, "PRICU//ICU_ADMISSION")["time"].to_list() == [T0, T1, T2]
        assert _rows(df, "PRICU//ICU_DISCHARGE")["time"].to_list() == [T0 + 36 * H, T1 + 48 * H]
        assert rep.events["ICU_ADMISSION"] == 3

    def test_code_prefix_none(self, toy: dict, tmp_path: Path) -> None:
        _rep, df = _export(tmp_path, ["dex"], stay_events=False, code_prefix=None)
        assert sorted(df["code"].unique().to_list()) == ["dex", "dex//END"]

    @pytest.mark.parametrize("index", ["charttime", "time", "index_var"])
    def test_names_read_from_metadata(self, toy: dict, tmp_path: Path, index: str) -> None:
        toy["tables"]["hr"] = _ts("hr", [(1, 0, 80.0), (3, 2, 70.0)], index=index)
        _rep, df = _export(tmp_path, ["hr"], stay_events=False)
        assert _rows(df, "PRICU//hr")["time"].to_list() == [T0, T2 + 2 * H]

    def test_loads_validated_configuration(self, toy: dict, tmp_path: Path) -> None:
        _export(tmp_path, ["hr", "dex", "age"], concept_batch_size=2)
        assert [c[0] for c in toy["calls"]] == [["hr", "dex"], ["age"]]
        kw = toy["calls"][0][1]
        assert kw["merge"] is False and kw["interval"] == H and "id_type" not in kw

    def test_unavailable_concepts_skipped(self, toy: dict, tmp_path: Path) -> None:
        toy["tables"]["other_id"] = IdTable(pl.DataFrame({"subj": [10], "x": [1.0]}), ["subj"])
        rep, _df = _export(tmp_path, ["hr", "dex", "nope", "other_id"])
        assert rep.skipped == {
            "nope": "not in the concept dictionary",
            "other_id": "keyed by 'subj', not the ICU stay",
        }
        ds = json.loads((tmp_path / "metadata" / "dataset.json").read_text())
        assert ds["pricu"]["concepts"] == ["hr", "dex"]

    def test_load_failure(self, toy: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        del toy["tables"]["flag"]  # in the dictionary, but not returned by the loader

        def boom(name: str, env: Any, **kw: Any) -> None:
            raise ValueError(f"cannot load {name}")

        monkeypatch.setattr(mx, "load_concept", boom)
        rep, _df = _export(tmp_path / "skip", ["hr", "flag"])
        assert rep.skipped == {"flag": "no items for toy"}  # DICT's flag has no sources
        toy["tables"].pop("hr")
        monkeypatch.setitem(DICT, "hr", _cfg("hr", sources={"toy": [{"table": "t"}]}))
        rep, _df = _export(tmp_path / "skip2", ["hr", "dex"])
        assert rep.skipped == {"hr": "failed to load (see the log)"}
        with pytest.raises(ValueError, match="cannot load hr"):
            _export(tmp_path / "raise", ["hr", "dex"], on_unavailable="raise")


class TestSyntheticTime:
    def test_offsets_from_anchor(self, toy: dict, tmp_path: Path) -> None:
        """Anchor integer eICU offsets for ICU stays sharing a hospital admission."""
        toy["origin"] = pl.DataFrame({"stay": [1, 2, 3], "__origin__": [0, 0, 0]})
        # The shared hospital admission anchors ICU admissions at different offsets.
        toy["windows"] = _windows([0.0, -24.0, -3.0])
        rep, df = _export(tmp_path, ["hr"], stay_events=False)
        hr = _rows(df, "PRICU//hr")
        assert hr["time"].to_list() == [ANCHOR, ANCHOR + 26 * H, ANCHOR + 2 * H]
        ds = json.loads((tmp_path / "metadata" / "dataset.json").read_text())
        assert ds["pricu"]["time"] == "synthetic"
        assert ds["pricu"]["time_anchor"] == "2000-01-01T00:00:00"
        assert rep.n_subjects == 2

    def test_custom_anchor(self, toy: dict, tmp_path: Path) -> None:
        toy["origin"] = pl.DataFrame({"stay": [1, 2, 3], "__origin__": [0, 0, 0]})
        anchor = datetime(2010, 6, 1)
        _rep, df = _export(tmp_path, ["hr"], stay_events=False, time_anchor=anchor)
        assert _rows(df, "PRICU//hr")["time"].min() == anchor - H


# ---------------------------------------------------------------------------
# Sharding, splits, determinism, metadata
# ---------------------------------------------------------------------------


class TestLayout:
    def test_sorted_contiguous_one_file_per_subject(self, toy: dict, tmp_path: Path) -> None:
        rep, _df = _export(tmp_path, list(TABLES), subjects_per_shard=1)
        assert rep.shards == ["0.parquet", "1.parquet"]
        assert not (tmp_path / "metadata" / "subject_splits.parquet").exists()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "metadata"]  # no temp left
        for f in sorted((tmp_path / "data").glob("*.parquet")):
            df = pl.read_parquet(f)
            assert df["subject_id"].n_unique() == 1
            assert df["time"].null_count() == 1 and df["time"][0] is None  # sex first
            assert df["time"].drop_nulls().is_sorted()
        assert rep.validation is not None and rep.validation.ok

    def test_split_fractions(self, toy: dict, tmp_path: Path) -> None:
        rep, _df = _export(
            tmp_path, ["hr"], splits={"train": 0.5, "held_out": 0.5}, subjects_per_shard=1
        )
        sp = pl.read_parquet(tmp_path / "metadata" / "subject_splits.parquet")
        assert sp.columns == ["subject_id", "split"]
        assert sorted(sp["split"].to_list()) == ["held_out", "train"]
        assert sorted(rep.shards) == ["held_out/0.parquet", "train/0.parquet"]

    def test_explicit_splits(self, toy: dict, tmp_path: Path) -> None:
        splits = pl.DataFrame({"subject_id": [10, 20], "split": ["train", "train"]})
        rep, _df = _export(tmp_path, ["hr"], splits=splits)
        assert rep.shards == ["train/0.parquet"]
        with pytest.raises(ValueError, match="no split"):
            _export(tmp_path / "x", ["hr"], splits=splits.head(1))

    def test_deterministic(self, toy: dict, tmp_path: Path) -> None:
        def digest(root: Path) -> list[str]:
            return [
                hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(root.rglob("*"))
                if f.is_file()
            ]

        _export(tmp_path / "a", list(TABLES), subjects_per_shard=1)
        _export(tmp_path / "b", list(TABLES), subjects_per_shard=1)
        assert digest(tmp_path / "a") == digest(tmp_path / "b")

    @pytest.mark.parametrize(
        "splits",
        [
            {"../escape": 1.0},
            {"a/b": 0.5, "train": 0.5},
            {"..": 1.0},
            {"": 1.0},
            pl.DataFrame({"subject_id": [10, 20], "split": ["train", "../../escape"]}),
            pl.DataFrame({"subject_id": [10, 20], "split": ["train", "/tmp/x"]}),
            pl.DataFrame({"subject_id": [10, 20], "split": ["train", "a\\b"]}),
            {"train": 0.5, "Train": 0.5},  # one directory on case-insensitive file systems
        ],
    )
    def test_unsafe_split_names(self, toy: dict, tmp_path: Path, splits: Any) -> None:
        with pytest.raises(ValueError, match="split names must"):
            _export(tmp_path / "out", ["hr"], splits=splits)
        assert list(tmp_path.iterdir()) == []  # nothing created, inside or outside out_dir

    @pytest.mark.parametrize("ids", [[10, 10, 20], ["10", "010", "20"]])
    def test_conflicting_explicit_splits(self, toy: dict, tmp_path: Path, ids: list) -> None:
        splits = pl.DataFrame({"subject_id": ids, "split": ["train", "held_out", "train"]})
        with pytest.raises(ValueError, match="one split per subject"):
            _export(tmp_path / "out", ["hr"], splits=splits)
        assert list(tmp_path.iterdir()) == []

    def test_outcomes_not_subject_static(self, toy: dict, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="outcomes"):
            _export(tmp_path / "out", ["los_hosp"], subject_static=("sex", "los_hosp"))

    def test_overwrite_guard(self, toy: dict, tmp_path: Path) -> None:
        _export(tmp_path, ["hr"])
        with pytest.raises(FileExistsError):
            _export(tmp_path, ["hr"])
        (tmp_path / "task_labels").mkdir()  # the user's own files survive an overwrite
        rep, df = _export(tmp_path, ["hr", "age"], overwrite=True)
        assert "PRICU//age" in df["code"].to_list() and (tmp_path / "task_labels").is_dir()
        assert rep.out_dir == tmp_path and rep.validation is not None
        assert rep.validation.root == tmp_path
        assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "metadata", "task_labels"]

    def test_failed_overwrite_keeps_previous(
        self, toy: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def snapshot() -> dict[str, bytes]:
            return {str(f.relative_to(tmp_path)): f.read_bytes() for f in tmp_path.rglob("*.*")}

        _export(tmp_path, ["hr"])
        before = snapshot()
        # an incomplete split table fails before any write
        with pytest.raises(ValueError, match="no split"):
            _export(
                tmp_path,
                ["hr"],
                overwrite=True,
                splits=pl.DataFrame({"subject_id": [10], "split": ["train"]}),
            )
        assert snapshot() == before

        # Write and validation failures preserve the existing export.
        def disk_full(*args: Any) -> None:
            raise OSError("disk full")

        codes_table = mx._codes_table
        monkeypatch.setattr(mx, "_codes_table", disk_full)
        with pytest.raises(OSError, match="disk full"):
            _export(tmp_path, ["hr", "age"], overwrite=True)
        assert snapshot() == before
        monkeypatch.setattr(mx, "_codes_table", codes_table)
        invalid = mx.MedsValidationReport(root=tmp_path, errors=["broken"])
        monkeypatch.setattr(mx, "validate_meds", lambda root: invalid)
        with pytest.raises(ValueError, match="failed validation"):
            _export(tmp_path, ["hr", "age"], overwrite=True)
        assert snapshot() == before
        assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "metadata"]

    def test_replace_rolls_back(self, tmp_path: Path) -> None:
        out, work = tmp_path / "out", tmp_path / "out" / ".work"
        for d in (out / "data", out / "metadata", work / "data"):  # work lacks metadata
            d.mkdir(parents=True)
        (out / "data" / "0.parquet").write_text("old")
        with pytest.raises(FileNotFoundError):
            mx._replace_export(work, out)
        assert (out / "data" / "0.parquet").read_text() == "old"
        assert (out / "metadata").is_dir() and (work / "data").is_dir()

    def test_failed_restore_keeps_old_export(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "0.parquet").write_text("old")

        def stuck(work: Path, out: Path) -> None:  # fail after moving the old export aside
            (work / "_previous").mkdir()
            (out / "data").rename(work / "_previous" / "data")
            raise OSError("restore failed")

        monkeypatch.setattr(mx, "_replace_export", stuck)
        with pytest.raises(OSError, match="restore failed"), mx._replacing(tmp_path):
            pass
        kept = list(tmp_path.glob(".pricu_meds_*/_previous/data/0.parquet"))
        assert len(kept) == 1 and kept[0].read_text() == "old"

    def test_codes_metadata(self, toy: dict, tmp_path: Path) -> None:
        _rep, df = _export(tmp_path, list(TABLES))
        codes = _codes(tmp_path)
        assert set(df["code"].unique().to_list()) <= set(codes["code"].to_list())
        by = {r["code"]: r for r in codes.iter_rows(named=True)}
        hr = by["PRICU//hr"]
        assert hr["parent_codes"] == ["LOINC/8867-4"]
        assert (hr["unit"], hr["omop_concept_id"], hr["omop_match"]) == ("bpm", 3027018, "exact")
        assert hr["value_type"] == "numeric" and hr["category"] == "vitals"
        dur = by["PRICU//norepi_dur"]  # related: linked, but not a parent
        assert dur["parent_codes"] == [] and dur["omop_concept_id"] == 1321341
        assert by["PRICU//dex"]["unit"] == "ml/hr"
        assert by["PRICU//flag"]["value_type"] == "logical"
        assert "MEDS_DEATH" in by

    def test_dataset_json(self, toy: dict, tmp_path: Path) -> None:
        _export(tmp_path, ["hr"], dataset_version="1.4")
        ds = json.loads((tmp_path / "metadata" / "dataset.json").read_text())
        assert ds["dataset_name"] == "toy" and ds["dataset_version"] == "1.4"
        assert ds["meds_version"] == mx.MEDS_VERSION and ds["etl_name"] == "pricu"
        assert ds["created_at"] == "2026-01-01T00:00:00"
        assert ds["raw_source_id_columns"] == ["stay_id"]
        assert ds["pricu"]["time"].startswith("source datetimes")
        assert ds["pricu"]["subject_id"] == "subj" and ds["pricu"]["stay_id"] == "stay"

    def test_dataset_version_defaults_to_the_source_version(
        self, toy: dict, tmp_path: Path
    ) -> None:
        _export(tmp_path, ["hr"], env=_env(version="3.1"))
        ds = json.loads((tmp_path / "metadata" / "dataset.json").read_text())
        assert ds["dataset_version"] == "3.1"
        _export(tmp_path, ["hr"], env=_env(version="3.1"), dataset_version="3.1", overwrite=True)

    def test_conflicting_dataset_version_raises(self, toy: dict, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"dataset_version='2.2', but .* toy@3.1"):
            _export(tmp_path, ["hr"], env=_env(version="3.1"), dataset_version="2.2")
        assert not tmp_path.joinpath("metadata").exists()

    def test_unavailable_for_the_version(self) -> None:
        """A ``name@version: []`` list counts as no items, as in concept loading."""
        ccfg = _cfg("hr", sources={"toy": [{"table": "t"}], "toy@3.1": []})
        assert mx._classify_missing("hr", ccfg, _env(version="3.1").config) == (
            "no items for toy@3.1",
            False,
        )
        assert mx._classify_missing("hr", ccfg, _env(version="2.2").config)[1] is True

    def test_meds_schemas(self, toy: dict, tmp_path: Path) -> None:
        pytest.importorskip("meds")
        _export(tmp_path, list(TABLES), splits={"train": 0.5, "tuning": 0.5})
        rep = mx.validate_meds(tmp_path, strict=True)
        assert rep.ok, rep.errors


# ---------------------------------------------------------------------------
# validate_meds rejects broken datasets
# ---------------------------------------------------------------------------


_MIN_SCHEMA = {"subject_id": pa.int64(), "time": pa.timestamp("us"), "code": pa.string()}


class TestBundledOmopParents:
    """Map bundled OMOP links to MEDS parents for concepts with or without links."""

    def test_only_exact_and_broader_are_parents(self) -> None:
        for name, cfg in load_concept_dict().items():
            info = mx._base_code_info(name, cfg, None)
            o = cfg.omop
            parent = o is not None and o.match in (OmopMatch.EXACT, OmopMatch.BROADER)
            assert info.parent_codes == ([o.code] if o is not None and parent else []), name
            assert info.omop_match == (str(o.match) if o is not None else None), name

    def test_reviewed_links(self) -> None:
        d = load_concept_dict()
        if d["los_icu"].omop is None:
            pytest.skip("dictionary carries no omop links")
        parents = {n: mx._base_code_info(n, d[n], None).parent_codes for n in d}
        assert parents["los_icu"] == []  # related: calendar-day count, pricu reports elapsed days
        assert parents["basos"] == ["LOINC/30180-4"]  # percent of leukocytes, not a count
        assert parents["neut"] == ["LOINC/26511-6"]
        assert parents["ph"] == ["SNOMED/81065003"]  # broader: not only arterial blood
        assert parents["pafi"] == ["LOINC/50982-8"]


def _write(root: Path, shards: dict[str, pl.DataFrame], codes: list[str]) -> None:
    (root / "data").mkdir(parents=True, exist_ok=True)
    for name, df in shards.items():
        schema = pa.schema(
            [(c, _MIN_SCHEMA.get(c, df.to_arrow().schema.field(c).type)) for c in df.columns]
        )
        pq.write_table(df.to_arrow().cast(schema), root / "data" / name)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"code": pa.array(codes, pa.string())}), root / "metadata" / "codes.parquet"
    )


def _shard(subjects: list[int], times: list[datetime | None], code: str = "A") -> pl.DataFrame:
    return pl.DataFrame(
        {"subject_id": subjects, "time": times, "code": [code] * len(subjects)},
        schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String},
    )


class TestValidate:
    def _ok(self, root: Path) -> None:
        _write(root, {"0.parquet": _shard([1, 1, 2], [None, T0, T1])}, ["A"])

    def test_accepts(self, tmp_path: Path) -> None:
        self._ok(tmp_path)
        rep = mx.validate_meds(tmp_path)
        assert rep.ok and (rep.n_subjects, rep.n_events, rep.n_codes) == (2, 3, 1)

    def test_subject_in_two_shards(self, tmp_path: Path) -> None:
        _write(tmp_path, {"0.parquet": _shard([1], [T0]), "1.parquet": _shard([1], [T1])}, ["A"])
        assert any("in both" in e for e in mx.validate_meds(tmp_path).errors)

    def test_unsorted_times(self, tmp_path: Path) -> None:
        _write(tmp_path, {"0.parquet": _shard([1, 1], [T1, T0])}, ["A"])
        assert any("out of time order" in e for e in mx.validate_meds(tmp_path).errors)

    def test_null_time_after_event(self, tmp_path: Path) -> None:
        _write(tmp_path, {"0.parquet": _shard([1, 1], [T0, None])}, ["A"])
        assert any("out of time order" in e for e in mx.validate_meds(tmp_path).errors)

    def test_not_contiguous(self, tmp_path: Path) -> None:
        _write(tmp_path, {"0.parquet": _shard([1, 2, 1], [T0, T0, T1])}, ["A"])
        assert any("not contiguous" in e for e in mx.validate_meds(tmp_path).errors)

    def test_missing_code(self, tmp_path: Path) -> None:
        _write(tmp_path, {"0.parquet": _shard([1], [T0], code="B")}, ["A"])
        assert any("lacks 1 codes" in e for e in mx.validate_meds(tmp_path).errors)

    def test_wrong_dtype(self, tmp_path: Path) -> None:
        bad = _shard([1], [T0]).to_arrow()
        bad = bad.cast(pa.schema([("subject_id", pa.int32()), *list(_MIN_SCHEMA.items())[1:]]))
        (tmp_path / "data").mkdir(parents=True)
        pq.write_table(bad, tmp_path / "data" / "0.parquet")
        _write(tmp_path, {}, ["A"])
        assert any("subject_id is int32" in e for e in mx.validate_meds(tmp_path).errors)

    @pytest.mark.parametrize("second", ["held_out", "train"])  # conflicting or repeated
    @pytest.mark.parametrize("strict", [False, True])
    def test_one_split_row_per_subject(self, tmp_path: Path, second: str, strict: bool) -> None:
        if strict:
            pytest.importorskip("meds")
        self._ok(tmp_path)
        pl.DataFrame({"subject_id": [1, 1, 2], "split": ["train", second, "train"]}).write_parquet(
            tmp_path / "metadata" / "subject_splits.parquet"
        )
        errors = mx.validate_meds(tmp_path, strict=strict).errors
        assert "subject_splits.parquet: 2 rows of subjects split twice" in errors

    def test_bad_splits(self, tmp_path: Path) -> None:
        self._ok(tmp_path)
        pl.DataFrame({"subject_id": [1], "split": ["train"]}).write_parquet(
            tmp_path / "metadata" / "subject_splits.parquet"
        )
        assert any("splits" in e for e in mx.validate_meds(tmp_path).errors)


class TestValidateErrors:
    """Validation records each malformed part of a dataset in its report."""

    def _ok(self, root: Path) -> None:
        _write(root, {"0.parquet": _shard([1, 2], [T0, T1])}, ["A"])

    def test_empty_dataset(self, tmp_path: Path) -> None:
        errors = mx.validate_meds(tmp_path).errors
        assert "no data files under data/" in errors
        assert "metadata/codes.parquet missing" in errors

    def test_missing_required_column(self, tmp_path: Path) -> None:
        _write(tmp_path, {"0.parquet": _shard([1], [T0]).drop("code")}, ["A"])
        rep = mx.validate_meds(tmp_path)
        assert "0.parquet: missing column code" in [e.removeprefix("data/") for e in rep.errors]
        assert rep.n_events == 0  # the shard is not read further

    @pytest.mark.parametrize("column", ["numeric_value", "integer_value"])
    def test_optional_column_wrong_type(self, tmp_path: Path, column: str) -> None:
        df = _shard([1], [T0]).with_columns(pl.lit(1.5, dtype=pl.Float64).alias(column))
        _write(tmp_path, {"0.parquet": df}, ["A"])
        assert any(f"{column} is double" in e for e in mx.validate_meds(tmp_path).errors)

    def test_null_code(self, tmp_path: Path) -> None:
        df = _shard([1, 1], [T0, T1]).with_columns(pl.Series("code", ["A", None]))
        _write(tmp_path, {"0.parquet": df}, ["A"])
        assert any("null subject_id or code" in e for e in mx.validate_meds(tmp_path).errors)

    def test_codes_table_problems(self, tmp_path: Path) -> None:
        self._ok(tmp_path)
        pq.write_table(
            pa.table({"code": pa.array(["A", "A"], pa.string())}),
            tmp_path / "metadata" / "codes.parquet",
        )
        assert "codes.parquet: duplicate codes" in mx.validate_meds(tmp_path).errors
        pq.write_table(pa.table({"name": ["A"]}), tmp_path / "metadata" / "codes.parquet")
        assert "codes.parquet: missing column code" in mx.validate_meds(tmp_path).errors

    def test_split_table_problems(self, tmp_path: Path) -> None:
        self._ok(tmp_path)
        path = tmp_path / "metadata" / "subject_splits.parquet"
        pl.DataFrame({"subject": [1, 2], "split": ["train", "train"]}).write_parquet(path)
        assert any("subject_splits.parquet columns" in e for e in mx.validate_meds(tmp_path).errors)
        pl.DataFrame({"subject_id": [1, 2], "split": ["train", None]}).write_parquet(path)
        assert "subject_splits.parquet has null values" in mx.validate_meds(tmp_path).errors


class TestExportArgumentErrors:
    def test_bad_arguments(self, toy: dict, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="expected 'event' or 'numeric'"):
            _export(tmp_path, ["hr"], logical="text")
        with pytest.raises(ValueError, match="must be >= 1"):
            _export(tmp_path, ["hr"], subjects_per_shard=0)
        with pytest.raises(ValueError, match="no concepts given"):
            _export(tmp_path, [])
        with pytest.raises(ValueError, match="subject_level 'ward'"):
            _export(tmp_path, ["hr"], subject_level="ward")
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        ("splits", "match"),
        [
            (pl.DataFrame({"subject_id": [10]}), "needs columns subject_id and split"),
            ({"train": 0.5, "test": 0.4}, "sum to 1"),
            ({"train": 1.2, "test": -0.2}, ">= 0"),
        ],
    )
    def test_bad_splits(self, splits: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            mx._check_splits(splits)

    def test_windows_without_ids(self, toy: dict, tmp_path: Path) -> None:
        toy["windows"] = toy["windows"].drop("subj")
        with pytest.raises(ValueError, match="lacks 'stay' / 'subj'"):
            _export(tmp_path, ["hr"])

    def test_unsupported_value_dtype(self) -> None:
        with pytest.raises(TypeError, match="unsupported value dtype"):
            mx._value_kind(pl.List(pl.Int64))

    def test_ambiguous_value_columns_skip_the_concept(self, toy: dict, tmp_path: Path) -> None:
        two = _ts("a", [(1, 0, 1.0)]).with_columns(pl.lit(2.0).alias("b"))
        toy["tables"]["hr"] = two
        rep, df = _export(tmp_path, ["hr", "age"])
        assert "expected one value column" in rep.skipped["hr"]
        assert "hr" not in rep.events
        assert rep.events["age"] == 3
