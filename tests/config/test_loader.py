"""Tests for configuration loading against the bundled JSON files."""

from __future__ import annotations

import pytest

from pricu.config.loader import (
    list_available_sources,
    list_concept_categories,
    list_concepts,
    load_all_src_cfgs,
    load_concept_cfg,
    load_concept_dict,
    load_src_cfg,
)
from pricu.config.models import ColSpec, ConceptClass


class TestListAvailableSources:
    def test_lists_sources(self) -> None:
        # The eight sources of the CRAN ricu 0.6.3 configuration plus miiv_demo.
        sources = list_available_sources()
        assert len(sources) == 9
        assert "mimic_demo" in sources
        assert "eicu" in sources
        assert "hirid" in sources
        assert "aumc" in sources
        assert "sic" in sources


class TestLoadSrcCfg:
    def test_load_mimic_demo(self) -> None:
        cfg = load_src_cfg("mimic_demo")
        assert cfg.name == "mimic_demo"
        assert cfg.class_prefix == ["mimic_demo", "mimic"]
        assert "admissions" in cfg.tables
        assert "chartevents" in cfg.tables
        assert cfg.id_vars == ["subject_id", "hadm_id", "icustay_id"]

    def test_load_mimic_full(self) -> None:
        """MIMIC full has uppercase CSV column names."""
        cfg = load_src_cfg("mimic")
        admissions = cfg.tables["admissions"]
        # CSV name is uppercase, ricu name is lowercase
        assert admissions.cols["subject_id"].name == "SUBJECT_ID"
        rename_map = admissions.col_rename_map
        assert rename_map["SUBJECT_ID"] == "subject_id"

    def test_load_eicu(self) -> None:
        """eICU has empty defaults: [] on some tables."""
        cfg = load_src_cfg("eicu")
        assert cfg.name == "eicu"
        # Should not raise, empty defaults handled
        for tbl in cfg.tables.values():
            assert tbl.defaults is not None

    def test_load_hirid(self) -> None:
        """HiRID has many files for observations and single-int breaks on pharma."""
        cfg = load_src_cfg("hirid")
        assert cfg.name == "hirid"

        # Observations has many files (list)
        obs = cfg.tables["observations"]
        assert len(obs.files) > 100

        # Pharma has partitioning with single-int breaks
        pharma = cfg.tables["pharma"]
        assert pharma.is_partitioned
        assert pharma.partitioning is not None
        assert pharma.partitioning.breaks == [431]
        assert pharma.n_partitions == 2

    def test_load_aumc(self) -> None:
        """AUMC has no url."""
        cfg = load_src_cfg("aumc")
        assert cfg.name == "aumc"
        assert cfg.url is None

    def test_aumc_text_tables_declare_windows_1252(self) -> None:
        """AUMC CSVs are windows-1252; the lossy UTF-8 default would mangle text.

        ``numericitems`` carries unit symbols (``°C``, ``µmol/l``) and item
        labels, so it needs the declaration as much as the Dutch free-text tables.
        """
        cfg = load_src_cfg("aumc")
        text_tables = {
            name
            for name, table in cfg.tables.items()
            if any(c.spec == ColSpec.CHARACTER for c in table.cols.values())
        }
        assert "numericitems" in text_tables
        assert {name: cfg.tables[name].encoding for name in text_tables} == dict.fromkeys(
            text_tables, "windows-1252"
        )

    def test_load_sic(self) -> None:
        """SICdb has defaults: [] on some tables."""
        cfg = load_src_cfg("sic")
        assert cfg.name == "sic"

    def test_mimic_demo_partitioning(self) -> None:
        """mimic_demo chartevents has partitioning with single-int breaks."""
        cfg = load_src_cfg("mimic_demo")
        ce = cfg.tables["chartevents"]
        assert ce.is_partitioned
        assert ce.partitioning is not None
        assert ce.partitioning.col == "itemid"
        assert ce.partitioning.breaks == [100000]
        assert ce.n_partitions == 2

    def test_time_vars_as_single_string(self) -> None:
        """mimic_demo cptevents has time_vars: 'chartdate' (string, not list)."""
        cfg = load_src_cfg("mimic_demo")
        cpt = cfg.tables["cptevents"]
        assert isinstance(cpt.defaults.time_vars, list)
        assert "chartdate" in cpt.defaults.time_vars

    def test_nonexistent_source(self) -> None:
        with pytest.raises(FileNotFoundError, match="No config file"):
            load_src_cfg("nonexistent_source")


class TestLoadAllSrcCfgs:
    def test_loads_all_sources(self) -> None:
        configs = load_all_src_cfgs()
        assert len(configs) == 9
        for name, cfg in configs.items():
            assert cfg.name == name
            assert len(cfg.tables) > 0
            assert len(cfg.id_cfg) > 0

    def test_all_tables_have_cols(self) -> None:
        """Every table in every source should have at least one column."""
        configs = load_all_src_cfgs()
        for src_name, cfg in configs.items():
            for tbl_name, tbl in cfg.tables.items():
                assert len(tbl.cols) > 0, f"{src_name}.{tbl_name} has no columns"

    def test_all_datetime_cols_have_format(self) -> None:
        """All datetime columns should have a format string."""
        configs = load_all_src_cfgs()
        for src_name, cfg in configs.items():
            for tbl_name, tbl in cfg.tables.items():
                for col_name, col_cfg in tbl.cols.items():
                    if col_cfg.spec == ColSpec.DATETIME:
                        assert col_cfg.format is not None, (
                            f"{src_name}.{tbl_name}.{col_name}: datetime column without format"
                        )


class TestLoadConceptDict:
    def test_loads_all_concepts(self) -> None:
        concepts = load_concept_dict()
        # The 121 concepts of CRAN ricu 0.6.3's dictionary plus 87 pricu extension concepts.
        assert len(concepts) == 208

    def test_every_concept_has_name_and_description(self) -> None:
        concepts = load_concept_dict()
        for name, cfg in concepts.items():
            assert cfg.name == name
            assert cfg.description is not None
            assert len(cfg.description) > 0

    def test_rec_cncpt_have_concepts_field(self) -> None:
        concepts = load_concept_dict()
        for cfg in concepts.values():
            if cfg.is_recursive:
                assert cfg.concepts is not None
                assert len(cfg.concepts) > 0

    def test_non_rec_concepts_have_sources(self) -> None:
        concepts = load_concept_dict()
        for cfg in concepts.values():
            if not cfg.is_recursive:
                # Non-recursive should have sources dict (may be empty)
                assert cfg.sources is not None

    def test_known_concepts_present(self) -> None:
        concepts = load_concept_dict()
        known = ["hr", "death", "map", "glu", "age", "sbp", "dbp"]
        for name in known:
            assert name in concepts, f"Expected concept '{name}' not found"


class TestLoadConcept:
    def test_load_hr(self) -> None:
        cfg = load_concept_cfg("hr")
        assert cfg.name == "hr"
        assert cfg.class_ == ConceptClass.NUM
        assert cfg.unit in (["bpm", "/min"], ["bpm"], "/min")
        assert cfg.category == "vitals"
        assert "mimic_demo" in cfg.source_names

    def test_load_death(self) -> None:
        cfg = load_concept_cfg("death")
        assert cfg.name == "death"
        assert cfg.class_ == ConceptClass.LGL
        assert cfg.category == "outcome"

    def test_load_map(self) -> None:
        # CRAN ricu 0.6.3 ships `map` as a plain numeric concept (direct
        # measurement), not a recursive variant derived from sbp/dbp.
        cfg = load_concept_cfg("map")
        assert cfg.name == "map"
        assert cfg.class_ == ConceptClass.NUM
        assert not cfg.is_recursive
        assert cfg.category == "vitals"

    def test_load_adm_factor(self) -> None:
        cfg = load_concept_cfg("adm")
        assert cfg.name == "adm"
        assert cfg.class_ == ConceptClass.FCT
        assert cfg.levels == ["med", "surg", "other"]
        assert cfg.target == "id_tbl"

    def test_nonexistent_concept_raises(self) -> None:
        with pytest.raises(KeyError, match="No concept 'nonexistent_concept_xyz'"):
            load_concept_cfg("nonexistent_concept_xyz")


class TestListConcepts:
    def test_returns_sorted_list(self) -> None:
        concepts = list_concepts()
        assert isinstance(concepts, list)
        assert len(concepts) == 208
        # Check sorted
        assert concepts == sorted(concepts)

    def test_known_concepts_present(self) -> None:
        concepts = list_concepts()
        assert "hr" in concepts
        assert "death" in concepts
        assert "map" in concepts


class TestListConceptCategories:
    def test_lists_all_categories(self) -> None:
        categories = list_concept_categories()
        assert len(categories) == 15
        # Check sorted
        assert categories == sorted(categories)

    def test_known_categories_present(self) -> None:
        categories = list_concept_categories()
        assert "vitals" in categories
        assert "demographics" in categories
        assert "medications" in categories
        assert "outcome" in categories
