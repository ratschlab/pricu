"""Callback and loader errors propagate; only "unavailable" ends a concept or item cleanly.

Synthetic data only.

* ``fwd_concept`` / ``fun_itm`` forward the caller's id level and bin mode, and the
  returned wrappers keep the inner table's metadata.
* An unexpected callback or load error is raised, not turned into "item skipped"
  or "concept left out"; ``ConceptUnavailableError`` stays the clean path.
* ``blood_cell_ratio`` never returns raw absolute counts as percentages.
* The MIMIC ICU-mortality callbacks do not fall back to the hospital death flag
  when ward filtering cannot run.

Tests named ``*_guard`` pin behaviour that must keep working.
"""

from __future__ import annotations

import logging
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.config.loader import load_src_cfg
from pricu.config.models import ConceptConfig, ItemClass, ItemConfig, SourceConfig
from pricu.core.tables import BinMode, TsTable, WinTable
from pricu.data import callbacks as cb_pkg
from pricu.data import concepts
from pricu.data.adapters import get_adapter
from pricu.data.callbacks.general import blood_cell_ratio, fwd_concept
from pricu.data.callbacks.miiv import miiv_death_icu
from pricu.data.callbacks.mimic import mimic_death_icu
from pricu.data.concepts import (
    ConceptUnavailableError,
    _load_concept,
    _load_fun_item,
    load_concepts,
)
from pricu.data.env import SourceEnv

H = timedelta(hours=1)


def _env(tmp_path: Path, src: str = "mimic_demo") -> SourceEnv:
    return SourceEnv(load_src_cfg(src), data_dir=tmp_path)


def _ts(
    id_var: str = "icustay_id",
    *,
    bin_mode: BinMode = BinMode.LEFT,
    interval: timedelta = H,
    val: str = "x",
) -> TsTable:
    df = pl.DataFrame({id_var: [1, 1], "charttime": [H * 0, H * 1], val: [1.0, 2.0]}).with_columns(
        pl.col("charttime").cast(pl.Duration("us"))
    )
    return TsTable(
        df,
        id_vars=[id_var],
        index_var="charttime",
        interval=interval,
        bin_mode=bin_mode,
        validate=False,
    )


class _Recorder:
    """Stand-in for ``concepts._load_concept`` that records its kwargs."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, name: str, env: object, **kw: Any) -> Any:
        self.calls.append((name, kw))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _patch_loader(monkeypatch: pytest.MonkeyPatch, result: Any) -> _Recorder:
    rec = _Recorder(result)
    monkeypatch.setattr(concepts, "_load_concept", rec)
    return rec


def _fun_item(callback: str = "fwd_concept('hr')") -> ItemConfig:
    return ItemConfig.model_validate({"class": ItemClass.FUN, "callback": callback})


# ---------------------------------------------------------------------------
# fwd_concept / fun_itm propagate id level and bin mode
# ---------------------------------------------------------------------------


class TestFwdConceptRequestPropagation:
    def test_fun_itm_forwards_id_level_and_bin_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """id_type='hadm' / RIGHT binning requested by the caller reach the inner load."""
        env = _env(tmp_path)
        rec = _patch_loader(monkeypatch, _ts("hadm_id", bin_mode=BinMode.RIGHT))
        _load_fun_item(
            _fun_item(),
            env,
            adapter=None,  # type: ignore[arg-type]
            id_var="hadm_id",
            interval=2 * H,
            bin_mode=BinMode.RIGHT,
        )
        ((_, kw),) = rec.calls
        assert kw["interval"] == 2 * H
        assert kw["id_type"] == "hadm"
        assert kw["bin_mode"] == BinMode.RIGHT
        assert kw["aggregate"] is False

    def test_fwd_concept_direct_call_forwards_id_level_and_bin_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same, bypassing the loader: the callback is handed id_var and bin_mode."""
        env = _env(tmp_path)
        rec = _patch_loader(monkeypatch, _ts("hadm_id", bin_mode=BinMode.RIGHT))
        fwd_concept("hr")(
            None,
            val_var="v",
            env=env,
            interval=H,
            id_var="hadm_id",
            bin_mode=BinMode.RIGHT,
        )
        ((_, kw),) = rec.calls
        assert kw["id_type"] == "hadm"
        assert kw["bin_mode"] == BinMode.RIGHT
        assert kw["aggregate"] is False

    def test_fwd_concept_unknown_id_column_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _env(tmp_path)
        _patch_loader(monkeypatch, _ts())
        with pytest.raises(ValueError, match="not an id level"):
            fwd_concept("hr")(None, val_var="v", env=env, interval=H, id_var="not_an_id")

    def test_ts_wrapper_keeps_inner_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Interval, bin mode and the renamed value column's unit survive the wrapper."""
        env = _env(tmp_path)
        inner = _ts(bin_mode=BinMode.RIGHT, interval=2 * H)
        inner.units = {"x": "mg"}
        _patch_loader(monkeypatch, inner)
        out = fwd_concept("hr")(None, val_var="v", env=env, interval=2 * H, id_var="icustay_id")
        assert isinstance(out, TsTable)
        assert (out.bin_mode, out.interval) == (BinMode.RIGHT, 2 * H)
        assert out.df.columns == ["icustay_id", "charttime", "v"]
        assert out.units == {"v": "mg"}

    def test_ts_wrapper_keeps_inner_bin_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _env(tmp_path)
        _patch_loader(monkeypatch, _ts(bin_mode=BinMode.RIGHT))
        out = fwd_concept("hr")(None, val_var="v", env=env, interval=H, id_var="icustay_id")
        assert isinstance(out, TsTable)
        assert out.bin_mode == BinMode.RIGHT

    def test_win_wrapper_keeps_inner_bin_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _env(tmp_path)
        df = pl.DataFrame(
            {
                "icustay_id": [1],
                "starttime": [H * 0],
                "dur_var": [H * 2],
                "x": [1.0],
            }
        ).with_columns(pl.col(["starttime", "dur_var"]).cast(pl.Duration("us")))
        win = WinTable(
            df,
            id_vars=["icustay_id"],
            index_var="starttime",
            dur_var="dur_var",
            interval=H,
            bin_mode=BinMode.RIGHT,
            validate=False,
        )
        _patch_loader(monkeypatch, win)
        out = fwd_concept("hr")(None, val_var="v", env=env, interval=H, id_var="icustay_id")
        assert isinstance(out, WinTable)
        assert out.bin_mode == BinMode.RIGHT

    def test_blood_cell_ratio_wbc_load_uses_callers_id_level_and_bin_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The wbc denominator is loaded at the table's id level and bin mode."""
        env = _env(tmp_path)
        rec = _patch_loader(monkeypatch, _ts("hadm_id", val="wbc", bin_mode=BinMode.RIGHT))
        df = pl.DataFrame({"hadm_id": [1], "charttime": [H * 0], "v": [10.0]}).with_columns(
            pl.col("charttime").cast(pl.Duration("us"))
        )
        blood_cell_ratio(
            df,
            val_var="v",
            env=env,
            id_var="hadm_id",
            index_var="charttime",
            interval=H,
            bin_mode=BinMode.RIGHT,
        )
        ((_, kw),) = rec.calls
        assert kw["id_type"] == "hadm"
        assert kw["bin_mode"] == BinMode.RIGHT

    def test_item_callbacks_receive_bin_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Standard-item callbacks get the request's bin mode (through ``**kwargs``)."""
        env = _env(tmp_path)
        seen: dict[str, Any] = {}

        def spy(tbl: object, **kw: object) -> object:
            seen.update(kw)
            return tbl

        class _LazyTable:
            def lazy(self) -> pl.LazyFrame:
                return pl.LazyFrame(
                    {
                        "icustay_id": [1],
                        "charttime": [H * 0],
                        "storetime": [H * 0],
                        "valuenum": [1.0],
                        "valueuom": ["mg"],
                    },
                    schema_overrides={
                        "charttime": pl.Duration("us"),
                        "storetime": pl.Duration("us"),
                    },
                )

        monkeypatch.setattr(cb_pkg, "parse_callback", lambda s: spy)
        monkeypatch.setattr(SourceEnv, "__getitem__", lambda self, key: _LazyTable())
        item = ItemConfig.model_validate(
            {
                "class": ItemClass.COL,
                "table": "chartevents",
                "val_var": "valuenum",
                "callback": "spy",
            }
        )
        concepts._load_standard_item(
            item,
            env,
            get_adapter(env.config.name, env.config),
            id_var="icustay_id",
            bin_mode=BinMode.RAW,
        )
        assert seen["bin_mode"] == BinMode.RAW


def _mimic_toy_env(tmp_path: Path) -> SourceEnv:
    """mimic_demo env with synthetic ``admissions`` and ``labevents`` (white cell count).

    ``labevents`` is native at the hospital-admission level, which is not the
    source's default (ICU stay) level. Each lab row is 90 minutes after
    admission, so its time bin depends on the bin mode.
    """
    raw = load_src_cfg("mimic_demo").model_dump(by_alias=True)
    admit = datetime(2100, 1, 1)
    adm: dict[str, Any] = {c: [None] * 2 for c in raw["tables"]["admissions"]["cols"]}
    adm |= {"subject_id": [1, 2], "hadm_id": [10, 20], "admittime": [admit, admit]}
    lab: dict[str, Any] = {c: [None] * 2 for c in raw["tables"]["labevents"]["cols"]}
    lab |= {
        "subject_id": [1, 2],
        "hadm_id": [10, 20],
        "itemid": [51301, 51301],
        "charttime": [admit + 1.5 * H] * 2,
        "valuenum": [8.0, 12.0],
    }
    (tmp_path / "mimic_demo").mkdir()
    for name, data in (("admissions", adm), ("labevents", lab)):
        time_cols = [c for c in data if c.endswith("time")]
        pl.DataFrame(data).with_columns(pl.col(time_cols).cast(pl.Datetime("us"))).write_parquet(
            tmp_path / "mimic_demo" / f"{name}.parquet"
        )
    return SourceEnv(SourceConfig.model_validate(raw), data_dir=tmp_path)


class TestRealForwardedLoad:
    """``fwd_concept`` through the real loader (no stub) on a synthetic source."""

    def test_outer_fun_itm_concept_keeps_id_level_and_bin_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both loads (outer ``fun_itm`` concept, forwarded inner concept) honour the request."""
        outer = ConceptConfig(
            name="wbc_outer",
            description="d",
            sources={"mimic_demo": [_fun_item("fwd_concept('wbc')")]},
        )
        orig = concepts.load_concept_cfg
        monkeypatch.setattr(
            concepts, "load_concept_cfg", lambda n: outer if n == "wbc_outer" else orig(n)
        )
        out = _load_concept(
            "wbc_outer",
            _mimic_toy_env(tmp_path),
            interval=H,
            bin_mode=BinMode.RIGHT,
            id_type="hadm",
        )
        assert isinstance(out, TsTable)
        assert out.id_vars == ["hadm_id"]
        assert out.bin_mode == BinMode.RIGHT
        assert sorted(out.df["hadm_id"].to_list()) == [10, 20]
        assert set(out.df[out.index_var].to_list()) == {2 * H}

    @pytest.mark.parametrize(
        ("bin_mode", "expected_hour"),
        [(BinMode.LEFT, 1), (BinMode.RIGHT, 2)],
    )
    def test_forwarded_load_keeps_id_level_and_bin_mode(
        self, tmp_path: Path, bin_mode: BinMode, expected_hour: int
    ) -> None:
        env = _mimic_toy_env(tmp_path)
        out = fwd_concept("wbc")(
            None, val_var="v", env=env, interval=H, id_var="hadm_id", bin_mode=bin_mode
        )
        assert isinstance(out, TsTable)
        # Loaded at the caller's (hospital) level, not the default ICU-stay level,
        # in the caller's bin, with the inner table's metadata kept.
        assert out.id_vars == ["hadm_id"]
        assert (out.bin_mode, out.interval) == (bin_mode, H)
        assert sorted(out.df["hadm_id"].to_list()) == [10, 20]
        assert "v" in out.df.columns
        assert set(out.df[out.index_var].to_list()) == {H * expected_hour}


# ---------------------------------------------------------------------------
# callback failures must not become "item skipped"
# ---------------------------------------------------------------------------


class TestCallbackErrorsPropagate:
    def test_fwd_concept_inner_load_error_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _env(tmp_path)
        _patch_loader(monkeypatch, pl.exceptions.ColumnNotFoundError("boom"))
        with pytest.raises(pl.exceptions.ColumnNotFoundError, match="boom"):
            fwd_concept("hr")(None, val_var="v", env=env, interval=H, id_var="icustay_id")

    def test_fun_itm_callback_error_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _env(tmp_path)

        def bad(df: object, **kw: object) -> object:
            raise RuntimeError("io failure")

        monkeypatch.setattr(cb_pkg, "parse_callback", lambda s: bad)
        with pytest.raises(RuntimeError, match="io failure"):
            _load_fun_item(_fun_item("bad"), env, adapter=None, id_var="icustay_id")  # type: ignore[arg-type]

    def test_fun_itm_without_callback_raises(self, tmp_path: Path) -> None:
        item = ItemConfig.model_validate({"class": ItemClass.FUN})
        with pytest.raises(ValueError, match="no callback"):
            _load_fun_item(item, _env(tmp_path), adapter=None, id_var="icustay_id")  # type: ignore[arg-type]

    @pytest.mark.parametrize("returned", [None, {"a": 1}, [1, 2]], ids=["none", "dict", "list"])
    def test_fun_itm_callback_returning_no_table_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returned: object
    ) -> None:
        """A callback result that is not a table is a broken callback, not 'no data'."""
        monkeypatch.setattr(cb_pkg, "parse_callback", lambda s: lambda df, **kw: returned)
        with pytest.raises(TypeError, match="expected a table"):
            _load_fun_item(
                _fun_item("cb"),
                _env(tmp_path),
                adapter=None,  # type: ignore[arg-type]
                id_var="icustay_id",
            )

    def test_fun_itm_unparseable_callback_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A config error (callback string that does not parse) is not 'no data'."""
        env = _env(tmp_path)
        with pytest.raises(ValueError, match="parse"):
            _load_fun_item(
                _fun_item("no_such_callback_fn"),
                env,
                adapter=None,  # type: ignore[arg-type]
                id_var="icustay_id",
            )

    def _concept(self, n_items: int) -> ConceptConfig:
        items = [_fun_item(f"cb{i}") for i in range(n_items)]
        return ConceptConfig(name="c1", description="d", sources={"mimic_demo": items})

    def test_failing_only_item_is_not_reported_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A real error must surface as itself, not as ConceptUnavailableError."""
        env = _env(tmp_path)
        monkeypatch.setattr(concepts, "load_concept_cfg", lambda n: self._concept(1))

        def bad(df: object, **kw: object) -> object:
            raise RuntimeError("io failure")

        monkeypatch.setattr(cb_pkg, "parse_callback", lambda s: bad)
        with pytest.raises(RuntimeError, match="io failure"):
            _load_concept("c1", env)

    def test_failing_second_item_does_not_yield_incomplete_concept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _env(tmp_path)
        monkeypatch.setattr(concepts, "load_concept_cfg", lambda n: self._concept(2))
        good = pl.DataFrame(
            {"icustay_id": [1], "index_var": [H * 0], "val_var": [1.0]}
        ).with_columns(pl.col("index_var").cast(pl.Duration("us")))

        def good_cb(df: object, **kw: object) -> object:
            return good

        def bad(df: object, **kw: object) -> object:
            raise RuntimeError("io failure")

        monkeypatch.setattr(cb_pkg, "parse_callback", lambda s: good_cb if s == "cb0" else bad)
        with pytest.raises(RuntimeError, match="io failure"):
            _load_concept("c1", env)

    def test_inner_unavailable_concept_stays_clean_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Genuine 'forwarded concept not on this source' still ends as ConceptUnavailableError."""
        env = _env(tmp_path)
        monkeypatch.setattr(concepts, "load_concept_cfg", lambda n: self._concept(1))
        rec = _Recorder(ConceptUnavailableError("hr has no items"))
        monkeypatch.setattr(concepts, "_load_concept", rec)

        def fwd(df: object, **kw: object) -> object:
            return fwd_concept("hr")(df, **kw)

        monkeypatch.setattr(cb_pkg, "parse_callback", lambda s: fwd)
        # ``_load_concept`` imported at module top is the real loader; only the
        # inner (forwarded) load is stubbed.
        with pytest.raises(ConceptUnavailableError):
            _load_concept("c1", env)

    def test_fwd_concept_propagates_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``fwd_concept`` passes the error on; the item loader converts it."""
        env = _env(tmp_path)
        _patch_loader(monkeypatch, ConceptUnavailableError("hr has no items"))
        with pytest.raises(ConceptUnavailableError):
            fwd_concept("hr")(None, val_var="v", env=env, interval=H, id_var="icustay_id")

    def test_fun_itm_unavailable_callback_gives_no_item(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _env(tmp_path)
        _patch_loader(monkeypatch, ConceptUnavailableError("hr has no items"))
        out = _load_fun_item(_fun_item(), env, adapter=None, id_var="icustay_id")  # type: ignore[arg-type]
        assert out is None

    def test_unavailable_item_is_skipped_when_another_item_loads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One unavailable item among several does not make the concept unavailable."""
        env = _env(tmp_path)
        monkeypatch.setattr(concepts, "load_concept_cfg", lambda n: self._concept(2))
        good = pl.DataFrame(
            {"icustay_id": [1], "index_var": [H * 0], "val_var": [1.0]}
        ).with_columns(pl.col("index_var").cast(pl.Duration("us")))

        def good_cb(df: object, **kw: object) -> object:
            return good

        def unavailable(df: object, **kw: object) -> object:
            raise ConceptUnavailableError("not on this source")

        monkeypatch.setattr(
            cb_pkg, "parse_callback", lambda s: unavailable if s == "cb0" else good_cb
        )
        out = _load_concept("c1", env)
        assert out.df.height == 1


class TestLoadConcepts:
    """``load_concepts`` leaves out unavailable concepts only; real errors surface."""

    @staticmethod
    def _loader(monkeypatch: pytest.MonkeyPatch, failures: dict[str, Exception]) -> None:
        def load(name: str, env: object, **kw: Any) -> TsTable:
            if name in failures:
                raise failures[name]
            return _ts(val=name)

        monkeypatch.setattr(concepts, "_load_concept", load)

    @pytest.mark.parametrize("n_workers", [1, 2])
    @pytest.mark.parametrize("merge", [True, False])
    def test_unavailable_concept_is_left_out_with_warning(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        n_workers: int,
        merge: bool,
    ) -> None:
        self._loader(monkeypatch, {"b": ConceptUnavailableError("no items")})
        with caplog.at_level(logging.WARNING, logger="pricu.data.concepts"):
            out = load_concepts(["a", "b"], _env(tmp_path), merge=merge, n_workers=n_workers)
        assert set(out if isinstance(out, dict) else out.columns) >= {"a"}
        assert "b" not in (out if isinstance(out, dict) else out.columns)
        assert any(
            "'b'" in r.getMessage() and "unavailable" in r.getMessage() for r in caplog.records
        )

    @pytest.mark.parametrize("n_workers", [1, 2])
    @pytest.mark.parametrize(
        "err",
        [
            pl.exceptions.ColumnNotFoundError("boom"),
            pl.exceptions.ComputeError("boom"),
            ValueError("boom"),
            KeyError("boom"),
            FileNotFoundError("boom"),
        ],
        ids=lambda e: type(e).__name__,
    )
    def test_real_errors_propagate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err: Exception, n_workers: int
    ) -> None:
        self._loader(monkeypatch, {"b": err})
        with pytest.raises(type(err), match="boom"):
            load_concepts(["a", "b"], _env(tmp_path), n_workers=n_workers)

    def test_unknown_concept_name_raises(self, tmp_path: Path) -> None:
        with pytest.raises(KeyError, match="no_such_concept_xyz"):
            load_concepts(["no_such_concept_xyz"], _env(tmp_path))

    def test_all_unavailable_raises_value_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._loader(
            monkeypatch,
            {"a": ConceptUnavailableError("x"), "b": ConceptUnavailableError("y")},
        )
        with pytest.raises(ValueError, match="None of the requested concepts"):
            load_concepts(["a", "b"], _env(tmp_path))


# ---------------------------------------------------------------------------
# blood_cell_ratio
# ---------------------------------------------------------------------------


class TestBloodCellRatio:
    def _df(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "icustay_id": [1],
                "charttime": [H * 0],
                "v": [10.0],
                "u": ["#/uL"],
            }
        ).with_columns(pl.col("charttime").cast(pl.Duration("us")))

    def _call(self, env: SourceEnv, df: pl.DataFrame | None = None) -> pl.DataFrame | None:
        return blood_cell_ratio(
            self._df() if df is None else df,
            val_var="v",
            unit_var="u",
            env=env,
            id_var="icustay_id",
            index_var="charttime",
            interval=H,
        )

    def test_percentage_guard(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_loader(monkeypatch, _ts(val="wbc").with_columns(pl.col("wbc").mul(10.0)))
        out = self._call(_env(tmp_path))
        assert out is not None
        assert out.filter(pl.col("charttime") == H * 0)["v"].to_list() == [100.0]
        assert out["u"].to_list() == ["%"]

    def test_unavailable_wbc_gives_typed_empty_frame(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """No denominator: no rows (never raw counts), same columns and dtypes as normal output."""
        _patch_loader(monkeypatch, ConceptUnavailableError("no wbc"))
        # Input dtypes differ from the expected output (Int64 counts, Categorical
        # unit), so the empty frame must be cast, not merely emptied.
        raw = self._df().with_columns(pl.col("v").cast(pl.Int64), pl.col("u").cast(pl.Categorical))
        with caplog.at_level(logging.WARNING, logger="pricu.data.callbacks.general"):
            out = self._call(_env(tmp_path), raw)
        assert out is not None
        assert out.height == 0
        assert out.columns == ["icustay_id", "charttime", "v", "u"]
        assert out.schema["v"] == pl.Float64
        assert out.schema["u"] == pl.String
        assert out.schema["charttime"] == pl.Duration("us")
        assert any("wbc unavailable" in r.getMessage() for r in caplog.records)

    def test_unavailable_wbc_keeps_typed_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A typed input table comes back as the same table type, empty."""
        _patch_loader(monkeypatch, ConceptUnavailableError("no wbc"))
        tbl = TsTable(self._df(), id_vars=["icustay_id"], index_var="charttime", interval=H)
        out = self._call(_env(tmp_path), tbl)  # type: ignore[arg-type]
        assert isinstance(out, TsTable)
        assert len(out) == 0

    def test_wbc_load_error_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unexpected error is not turned into a fallback of any kind."""
        _patch_loader(monkeypatch, RuntimeError("io failure"))
        with pytest.raises(RuntimeError, match="io failure"):
            self._call(_env(tmp_path))

    def test_wbc_without_value_column_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wbc = _ts(val="wbc")
        _patch_loader(monkeypatch, wbc.with_columns().drop("wbc"))
        with pytest.raises(ValueError, match="no value column"):
            self._call(_env(tmp_path))


# ---------------------------------------------------------------------------
# MIMIC ICU mortality
# ---------------------------------------------------------------------------


class _Tbl:
    def __init__(self, df: pl.DataFrame) -> None:
        self.df = df


class _FakeEnv:
    """Minimal ``env[...]`` provider; a missing key raises like a missing table."""

    def __init__(self, **tables: pl.DataFrame) -> None:
        self._t = tables

    def __getitem__(self, key: str) -> _Tbl:
        if key not in self._t:
            raise FileNotFoundError(key)
        return _Tbl(self._t[key])


def _death_inputs(kind: str) -> tuple[pl.DataFrame, dict[str, pl.DataFrame], str, str, str]:
    """Hospital death for stays 1 and 2; stay 2's last ward is NOT an ICU."""
    if kind == "mimic":
        id_var, unit_col = "icustay_id", "curr_careunit"
    else:
        id_var, unit_col = "stay_id", "careunit"
    stays = pl.DataFrame({"hadm_id": [10, 20], id_var: [1, 2], "first_careunit": ["MICU", "MICU"]})
    transfers = pl.DataFrame(
        {
            "hadm_id": [10, 10, 20, 20, 20],
            "eventtype": ["admit", "discharge", "admit", "transfer", "discharge"],
            unit_col: ["MICU", None, "MICU", "Ward A", None],
            "intime": [1, 2, 3, 4, 5],
        }
    )
    df = pl.DataFrame({id_var: [1, 2], "hospital_expire_flag": [1, 1]})
    return df, {"icustays": stays, "transfers": transfers}, id_var, unit_col, "hospital_expire_flag"


FUNS = {"mimic": mimic_death_icu, "miiv": miiv_death_icu}


@pytest.mark.parametrize("kind", ["mimic", "miiv"])
class TestIcuMortality:
    def test_ward_filtering_still_works_guard(self, kind: str) -> None:
        df, tables, id_var, _, val = _death_inputs(kind)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            out = FUNS[kind](df, val_var=val, env=_FakeEnv(**tables), id_var=id_var)
        assert out is not None
        assert dict(zip(out[id_var].to_list(), out[val].to_list(), strict=True)) == {
            1: True,
            2: False,
        }

    def test_missing_transfers_table_does_not_return_hospital_death(self, kind: str) -> None:
        df, tables, id_var, _, val = _death_inputs(kind)
        tables.pop("transfers")
        with pytest.raises(FileNotFoundError, match="transfers"):
            FUNS[kind](df, val_var=val, env=_FakeEnv(**tables), id_var=id_var)

    def test_transfers_missing_columns_does_not_return_hospital_death(self, kind: str) -> None:
        df, tables, id_var, unit_col, val = _death_inputs(kind)
        tables["transfers"] = tables["transfers"].drop(unit_col)
        with pytest.raises(ValueError, match="transfers table lacks"):
            FUNS[kind](df, val_var=val, env=_FakeEnv(**tables), id_var=id_var)

    def test_transfers_without_intime_raise(self, kind: str) -> None:
        """ricu orders the transfers by ``intime``; without it the stored order would decide."""
        df, tables, id_var, _, val = _death_inputs(kind)
        tables["transfers"] = tables["transfers"].drop("intime")
        with pytest.raises(ValueError, match="intime"):
            FUNS[kind](df, val_var=val, env=_FakeEnv(**tables), id_var=id_var)

    def test_stay_with_null_last_ward_is_cleared(self, kind: str) -> None:
        """ricu's ``is_true(ward %in% icu_wards)`` is FALSE for a missing ward name."""
        df, tables, id_var, unit_col, val = _death_inputs(kind)
        tables["transfers"] = tables["transfers"].with_columns(
            pl.when(pl.col("hadm_id") == 10).then(None).otherwise(pl.col(unit_col)).alias(unit_col)
        )
        out = FUNS[kind](df, val_var=val, env=_FakeEnv(**tables), id_var=id_var)
        assert out is not None
        assert out[val].to_list() == [False, False]

    def test_unmappable_transfers_raise(self, kind: str) -> None:
        """Without ``hadm_id`` in icustays, transfers cannot be mapped to stays."""
        df, tables, id_var, _, val = _death_inputs(kind)
        tables["icustays"] = tables["icustays"].drop("hadm_id")
        with pytest.raises(ValueError, match="icustays"):
            FUNS[kind](df, val_var=val, env=_FakeEnv(**tables), id_var=id_var)

    def test_join_error_propagates(self, kind: str) -> None:
        """A failure inside the transfers-to-stays join is not swallowed."""
        df, tables, id_var, _, val = _death_inputs(kind)
        tables["icustays"] = tables["icustays"].with_columns(pl.col("hadm_id").cast(pl.String))
        with pytest.raises(pl.exceptions.PolarsError):
            FUNS[kind](df, val_var=val, env=_FakeEnv(**tables), id_var=id_var)

    def test_stay_without_transfer_history_keeps_hospital_flag(self, kind: str) -> None:
        """Parity with ricu's ``mi_death_icu``: only stays whose last ward is positively
        not an ICU are cleared; a stay with no usable transfer rows keeps its flag."""
        df, tables, id_var, _, val = _death_inputs(kind)
        tables["transfers"] = tables["transfers"].filter(pl.col("hadm_id") == 10)
        out = FUNS[kind](df, val_var=val, env=_FakeEnv(**tables), id_var=id_var)
        assert out is not None
        assert dict(zip(out[id_var].to_list(), out[val].to_list(), strict=True)) == {
            1: True,
            2: True,
        }
