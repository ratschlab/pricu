"""Config/data mismatches must fail loudly instead of degrading concepts.

Regression tests: a missing or mis-declared column must not produce a wrong
concept (e.g. every ``admissions`` row returned as ``height``), and a composite
score must not be silently computed from an empty component.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.config import loader
from pricu.config.loader import load_all_src_cfgs, load_concept_dict, load_src_cfg
from pricu.config.models import ConceptConfig, SourceConfig
from pricu.data import concepts
from pricu.data.concepts import (
    MissingColumnError,
    _check_item_columns,
    load_concept,
    load_concepts,
    resolve_columns,
)
from pricu.data.env import SourceEnv


def _aumc_env(tmp_path: Path, *, declare_height: bool, store_height: bool) -> SourceEnv:
    """aumc env with a synthetic 4-stay ``admissions`` table (2 with a height)."""
    raw = load_src_cfg("aumc").model_dump(by_alias=True)
    adm_cols = raw["tables"]["admissions"]["cols"]
    data: dict[str, Any] = {c: [None] * 4 for c in adm_cols}
    data |= {
        "patientid": [1, 2, 3, 4],
        "admissionid": [11, 12, 13, 14],
        "admissioncount": [1] * 4,
        "admittedat": [0] * 4,
        "dischargedat": [3_600_000 * 48] * 4,
        "weightgroup": ["70-79", "80-89", "60-69", "90-99"],
        "heightgroup": ["170-179", None, "180-189", None],
    }
    df = pl.DataFrame(data).with_columns(
        pl.col(["admittedat", "dischargedat", "dateofdeath"]).cast(pl.Int64)
    )
    if not store_height:
        df = df.drop("heightgroup")
    if not declare_height:
        adm_cols.pop("heightgroup")
    (tmp_path / "aumc").mkdir()
    df.write_parquet(tmp_path / "aumc" / "admissions.parquet")
    return SourceEnv(SourceConfig.model_validate(raw), data_dir=tmp_path)


class TestUndeclaredColumn:
    def test_col_itm_with_undeclared_val_var_raises(self, tmp_path: Path) -> None:
        """An undeclared ``height`` column raises instead of returning every row."""
        env = _aumc_env(tmp_path, declare_height=False, store_height=True)
        with pytest.raises(MissingColumnError, match="'height' on source 'aumc'.*heightgroup"):
            load_concept("height", env)

    def test_declared_column_loads(self, tmp_path: Path) -> None:
        env = _aumc_env(tmp_path, declare_height=True, store_height=True)
        res = load_concept("height", env)
        assert res.df.height == 2
        assert "height" in res.df.columns


class TestSubConceptFailures:
    def test_sub_concept_load_error_propagates(self, tmp_path: Path) -> None:
        """Declared-but-not-imported column: bmi raises instead of returning 0 rows."""
        env = _aumc_env(tmp_path, declare_height=True, store_height=False)
        with pytest.raises(pl.exceptions.ColumnNotFoundError, match="heightgroup"):
            load_concept("bmi", env)

    def test_load_concepts_raises_for_failed_composite(self, tmp_path: Path) -> None:
        """A load error is raised by load_concepts, not turned into a skipped concept.

        Only an unavailable concept is left out (see ``test_error_propagation``);
        a declared-but-not-imported column is a broken import, so ``bmi`` raises
        instead of silently disappearing from the merged table.
        """
        env = _aumc_env(tmp_path, declare_height=True, store_height=False)
        with pytest.raises(pl.exceptions.ColumnNotFoundError, match="heightgroup"):
            load_concepts(["weight", "bmi"], env)

    def test_unavailable_sub_concept_uses_empty_table(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A sub-concept with no items on the source still yields 0 rows (as in R)."""
        env = _aumc_env(tmp_path, declare_height=True, store_height=True)
        real = concepts.load_concept_cfg

        def no_aumc_height(name: str) -> ConceptConfig:
            cfg = real(name)
            if name == "height":
                srcs = {k: v for k, v in (cfg.sources or {}).items() if k != "aumc"}
                return cfg.model_copy(update={"sources": srcs})
            return cfg

        monkeypatch.setattr(concepts, "load_concept_cfg", no_aumc_height)
        with caplog.at_level(logging.WARNING, logger="pricu.data.concepts"):
            res = load_concept("bmi", env)
        assert res.df.height == 0
        assert any("'height' of 'bmi' unavailable" in r.getMessage() for r in caplog.records)


def test_bundled_items_reference_declared_columns() -> None:
    """Every bundled concept item only references columns its table declares."""
    srcs = load_all_src_cfgs()
    bad = []
    for name, cfg in load_concept_dict().items():
        for src, items in (cfg.sources or {}).items():
            if src not in srcs:
                continue
            for item in items:
                if item.table is None or item.table not in srcs[src].tables:
                    continue
                table_cfg = srcs[src].tables[item.table]
                cols = resolve_columns(item, table_cfg, "id")
                synthesized: frozenset[str] = frozenset()
                try:
                    _check_item_columns(cols, table_cfg.ricu_col_names, item, synthesized)
                except MissingColumnError as e:
                    bad.append(f"{src}/{name}: {e}")
    assert not bad, "\n".join(bad)


class TestLoaderDuplicates:
    def test_duplicate_concept_across_files_raises(self, tmp_path: Path) -> None:
        spec = '{"hr": {"description": "heart rate", "category": "vitals", "sources": {}}}'
        (tmp_path / "a.json").write_text(spec)
        (tmp_path / "b.json").write_text(spec)
        with pytest.raises(ValueError, match="'hr' defined in both a.json and b.json"):
            load_concept_dict(config_dir=tmp_path)

    def test_source_name_must_match_file(self, tmp_path: Path) -> None:
        cfg = loader._read_json(loader._default_config_dir() / "mimic_demo.json")
        (tmp_path / "mimic_copy.json").write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="mimic_copy.json declares name 'mimic_demo'"):
            load_all_src_cfgs(tmp_path)
