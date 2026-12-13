"""Config/data mismatches must fail loudly instead of degrading concepts.

A missing or misdeclared column must raise rather than produce a wrong concept,
such as every ``admissions`` row returned as ``height``. A composite score must
not be computed silently from an empty component.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pricu.config import loader
from pricu.config.loader import (
    list_available_sources,
    list_src_versions,
    load_all_src_cfgs,
    load_concept_dict,
    load_src_cfg,
    parse_src_key,
)
from pricu.config.models import ConceptConfig, SourceConfig
from pricu.data import concepts
from pricu.data.concepts import (
    ConceptUnavailableError,
    MissingColumnError,
    _check_item_columns,
    load_concept,
    load_concepts,
    resolve_columns,
)
from pricu.data.env import SourceEnv


def _aumc_env(tmp_path: Path, *, declare_height: bool, store_height: bool) -> SourceEnv:
    """AUMC env over a synthetic ``admissions`` table, height optionally declared and stored."""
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
    (tmp_path / "aumc" / "v1_0_2").mkdir(parents=True)
    df.write_parquet(tmp_path / "aumc" / "v1_0_2" / "admissions.parquet")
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
        """Loading ``bmi`` raises when a declared component column is missing from the import."""
        env = _aumc_env(tmp_path, declare_height=True, store_height=False)
        with pytest.raises(pl.exceptions.ColumnNotFoundError, match="heightgroup"):
            load_concept("bmi", env)

    def test_load_concepts_raises_for_failed_composite(self, tmp_path: Path) -> None:
        """``load_concepts`` raises a load error instead of skipping the concept.

        Only an unavailable concept is left out (see ``test_error_propagation``).
        A declared column missing from the import is a broken import, so ``bmi``
        raises instead of silently disappearing from the merged table.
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
        """A sub-concept with no items for the source yields an empty table, as in ricu."""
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

    def test_empty_version_list_through_recursive_concept(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """``"aumc@<version>": []`` removes ``height`` for that version only."""
        env = _aumc_env(tmp_path, declare_height=True, store_height=True)
        version = env.config.version
        assert version is not None
        real = concepts.load_concept_cfg

        def height_gone_in(key: str) -> Callable[[str], ConceptConfig]:
            def load(name: str) -> ConceptConfig:
                cfg = real(name)
                if name == "height":
                    return cfg.model_copy(update={"sources": {**(cfg.sources or {}), key: []}})
                return cfg

            return load

        monkeypatch.setattr(concepts, "load_concept_cfg", height_gone_in(f"aumc@{version}"))
        with caplog.at_level(logging.WARNING, logger="pricu.data.concepts"):
            assert load_concept("bmi", env).df.height == 0
        assert any("'height' of 'bmi' unavailable" in r.getMessage() for r in caplog.records)
        with pytest.raises(ConceptUnavailableError, match=r"no items for source 'aumc'"):
            load_concept("height", env)

        monkeypatch.setattr(concepts, "load_concept_cfg", height_gone_in("aumc@0.1"))
        assert load_concept("bmi", env).df.height > 0


# Recursive concepts allowed to run with an empty component on a version whose
# item list for that component is ``[]``. List one only after confirming that
# the parent stays meaningful without the component, as in R.
REVIEWED_EMPTY_DEPENDENTS: dict[str, set[str]] = {}


def test_empty_version_lists_have_reviewed_dependents() -> None:
    """Require an explicit allowance for each recursive concept affected by ``name@version: []``."""
    concept_dict = load_concept_dict()

    def depends_on(name: str, target: str, seen: frozenset[str] = frozenset()) -> bool:
        cfg = concept_dict.get(name)
        if cfg is None or not cfg.is_recursive or name in seen:
            return False
        subs = cfg.concepts or []
        return target in subs or any(depends_on(s, target, seen | {name}) for s in subs)

    found: dict[str, set[str]] = {}
    for name, cfg in concept_dict.items():
        for key, items in (cfg.sources or {}).items():
            if "@" in key and not items:
                parents = {p for p in concept_dict if depends_on(p, name)}
                found.setdefault(f"{key}/{name}", set()).update(parents)
    assert found == REVIEWED_EMPTY_DEPENDENTS


def test_malformed_source_key_in_dictionary(tmp_path: Path) -> None:
    spec = '{"hr": {"description": "heart rate", "sources": {"miiv@3.01": []}}}'
    (tmp_path / "a.json").write_text(spec)
    with pytest.raises(ValueError, match="Concept 'hr' in a.json: Malformed source key"):
        load_concept_dict(config_dir=tmp_path)


def test_bundled_items_reference_declared_columns() -> None:
    """Require each resolved item to reference declared columns for its source version.

    Each source key must name a bundled source or version.
    """
    srcs = {
        (name, version): load_src_cfg(f"{name}@{version}")
        for name in list_available_sources()
        for version in list_src_versions(name)
    }
    bad = []
    for name, cfg in load_concept_dict().items():
        for key in cfg.sources or {}:
            family, version = parse_src_key(key)
            if (family, version) not in srcs and not (
                version is None and family in list_available_sources()
            ):
                bad.append(f"{key}/{name}: unknown source key")
        for (src, version), src_cfg in srcs.items():
            for item in cfg.items_for_source(src, version):
                if item.table is None or item.table not in src_cfg.tables:
                    continue
                table_cfg = src_cfg.tables[item.table]
                cols = resolve_columns(item, table_cfg, "id")
                synthesized: frozenset[str] = frozenset()
                try:
                    _check_item_columns(cols, table_cfg.ricu_col_names, item, synthesized)
                except MissingColumnError as e:
                    bad.append(f"{src}@{version}/{name}: {e}")
    assert not bad, "\n".join(bad)


class TestLoaderDuplicates:
    def test_duplicate_concept_across_files_raises(self, tmp_path: Path) -> None:
        spec = '{"hr": {"description": "heart rate", "category": "vitals", "sources": {}}}'
        (tmp_path / "a.json").write_text(spec)
        (tmp_path / "b.json").write_text(spec)
        with pytest.raises(ValueError, match="'hr' defined in both a.json and b.json"):
            load_concept_dict(config_dir=tmp_path)

    def test_source_name_must_match_file(self, tmp_path: Path) -> None:
        cfg = loader._read_json(loader.src_cfg_path("mimic_demo"))
        (tmp_path / "mimic_copy.json").write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="mimic_copy.json declares name 'mimic_demo'"):
            load_all_src_cfgs(tmp_path)
