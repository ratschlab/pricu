"""Tests for configuration Pydantic models."""

from __future__ import annotations

import polars as pl
import pytest
from pydantic import ValidationError

from pricu.config.models import (
    ColSpec,
    ColumnConfig,
    ConceptClass,
    ConceptConfig,
    IdLevelConfig,
    ItemClass,
    ItemConfig,
    PartitionConfig,
    SourceConfig,
    TableConfig,
    TableDefaults,
)


class TestColSpec:
    def test_to_polars_type(self) -> None:
        assert ColSpec.INTEGER.to_polars_type() == pl.Int64()
        assert ColSpec.DOUBLE.to_polars_type() == pl.Float64()
        assert ColSpec.CHARACTER.to_polars_type() == pl.Utf8()
        assert ColSpec.DATETIME.to_polars_type() == pl.Utf8()  # Read as string
        assert ColSpec.LOGICAL.to_polars_type() == pl.Boolean()
        assert ColSpec.SKIP.to_polars_type() is None

    def test_from_string(self) -> None:
        assert ColSpec("col_integer") == ColSpec.INTEGER
        assert ColSpec("col_double") == ColSpec.DOUBLE


class TestPartitionConfig:
    def test_breaks_as_list(self) -> None:
        cfg = PartitionConfig(col="itemid", breaks=[100, 200, 300])
        assert cfg.breaks == [100, 200, 300]
        assert cfg.n_partitions == 4

    def test_breaks_as_single_int(self) -> None:
        """Normalize a scalar partition break, as used in the HiRID pharma config."""
        cfg = PartitionConfig(col="pharmaid", breaks=431)  # type: ignore[arg-type]
        assert cfg.breaks == [431]
        assert cfg.n_partitions == 2


class TestTableDefaults:
    def test_basic(self) -> None:
        td = TableDefaults(val_var="rate", unit_var="rateuom")
        assert td.val_var == "rate"
        assert td.unit_var == "rateuom"
        assert td.time_vars == []

    def test_time_vars_string_normalized(self) -> None:
        """Edge case: time_vars as single string (e.g., 'chartdate')."""
        td = TableDefaults(time_vars="chartdate")  # type: ignore[arg-type]
        assert td.time_vars == ["chartdate"]

    def test_time_vars_list(self) -> None:
        td = TableDefaults(time_vars=["admittime", "dischtime"])
        assert td.time_vars == ["admittime", "dischtime"]

    def test_empty_defaults(self) -> None:
        td = TableDefaults()
        assert td.id_var is None
        assert td.index_var is None
        assert td.val_var is None
        assert td.unit_var is None
        assert td.time_vars == []


class TestTableConfig:
    def test_basic(self) -> None:
        cfg = TableConfig(
            table_name="admissions",
            files=["ADMISSIONS.csv"],
            cols={
                "subject_id": ColumnConfig(name="SUBJECT_ID", spec=ColSpec.INTEGER),
                "admittime": ColumnConfig(
                    name="ADMITTIME", spec=ColSpec.DATETIME, format="%Y-%m-%d %H:%M:%S"
                ),
            },
        )
        assert cfg.table_name == "admissions"
        assert cfg.files == ["ADMISSIONS.csv"]
        assert not cfg.is_partitioned
        assert cfg.n_partitions == 1

    def test_files_as_string(self) -> None:
        """Edge case: files as single string."""
        cfg = TableConfig(table_name="test", files="ADMISSIONS.csv")  # type: ignore[arg-type]
        assert cfg.files == ["ADMISSIONS.csv"]

    def test_defaults_as_empty_list(self) -> None:
        """Edge case: eICU has defaults: [] in JSON."""
        cfg = TableConfig(
            table_name="test",
            files=["test.csv"],
            defaults=[],  # type: ignore[arg-type]
        )
        assert cfg.defaults == TableDefaults()

    def test_col_rename_map(self) -> None:
        """MIMIC has SUBJECT_ID→subject_id renames."""
        cfg = TableConfig(
            table_name="admissions",
            files=["ADMISSIONS.csv"],
            cols={
                "subject_id": ColumnConfig(name="SUBJECT_ID", spec=ColSpec.INTEGER),
                "hadm_id": ColumnConfig(name="HADM_ID", spec=ColSpec.INTEGER),
                "value": ColumnConfig(name="value", spec=ColSpec.DOUBLE),
            },
        )
        rename_map = cfg.col_rename_map
        assert rename_map == {"SUBJECT_ID": "subject_id", "HADM_ID": "hadm_id"}
        assert "value" not in rename_map  # unchanged names are omitted

    def test_ricu_col_names_excludes_skip(self) -> None:
        cfg = TableConfig(
            table_name="test",
            files=["test.csv"],
            cols={
                "col_a": ColumnConfig(name="COL_A", spec=ColSpec.INTEGER),
                "col_b": ColumnConfig(name="COL_B", spec=ColSpec.SKIP),
                "col_c": ColumnConfig(name="COL_C", spec=ColSpec.CHARACTER),
            },
        )
        assert cfg.ricu_col_names == ["col_a", "col_c"]
        assert cfg.csv_col_names == ["COL_A", "COL_C"]

    def test_datetime_cols(self) -> None:
        cfg = TableConfig(
            table_name="test",
            files=["test.csv"],
            cols={
                "admittime": ColumnConfig(
                    name="ADMITTIME", spec=ColSpec.DATETIME, format="%Y-%m-%d %H:%M:%S"
                ),
                "value": ColumnConfig(name="value", spec=ColSpec.DOUBLE),
            },
        )
        assert cfg.datetime_cols == {"admittime": "%Y-%m-%d %H:%M:%S"}

    def test_polars_schema_overrides(self) -> None:
        cfg = TableConfig(
            table_name="test",
            files=["test.csv"],
            cols={
                "subject_id": ColumnConfig(name="SUBJECT_ID", spec=ColSpec.INTEGER),
                "admittime": ColumnConfig(name="ADMITTIME", spec=ColSpec.DATETIME),
                "skipped": ColumnConfig(name="SKIPPED", spec=ColSpec.SKIP),
            },
        )
        overrides = cfg.polars_schema_overrides()
        assert overrides["SUBJECT_ID"] == pl.Int64()
        assert overrides["ADMITTIME"] == pl.Utf8()  # Datetimes read as Utf8
        assert "SKIPPED" not in overrides

    def test_partitioned(self) -> None:
        cfg = TableConfig(
            table_name="chartevents",
            files=["CHARTEVENTS.csv"],
            partitioning=PartitionConfig(col="itemid", breaks=[100000, 200000]),
        )
        assert cfg.is_partitioned
        assert cfg.n_partitions == 3


class TestIdLevelConfig:
    def test_basic(self) -> None:
        cfg = IdLevelConfig(
            id="subject_id",
            position=1,
            start="dob",
            end="dod",
            table="patients",
        )
        assert cfg.id == "subject_id"
        assert cfg.position == 1
        assert cfg.start == "dob"

    def test_optional_fields(self) -> None:
        cfg = IdLevelConfig(id="patientid", position=1)
        assert cfg.start is None
        assert cfg.end is None
        assert cfg.table is None


class TestSourceConfig:
    def test_basic(self) -> None:
        cfg = SourceConfig(
            name="mimic_demo",
            url="https://physionet.org/files/mimiciii-demo/1.4",
            class_prefix=["mimic_demo", "mimic"],
            id_cfg={
                "patient": IdLevelConfig(id="subject_id", position=1),
                "hadm": IdLevelConfig(id="hadm_id", position=2),
            },
            tables={
                "admissions": TableConfig(
                    table_name="admissions",
                    files=["ADMISSIONS.csv"],
                ),
            },
        )
        assert cfg.name == "mimic_demo"
        assert cfg.table_names == ["admissions"]
        assert cfg.id_vars == ["subject_id", "hadm_id"]

    def test_class_prefix_defaults_to_name(self) -> None:
        cfg = SourceConfig(
            name="test_src",
            id_cfg={"patient": IdLevelConfig(id="pid", position=1)},
            tables={},
        )
        assert cfg.class_prefix == ["test_src"]

    def test_extra_fields_ignored(self) -> None:
        cfg = SourceConfig(
            name="aumc",
            id_cfg={"patient": IdLevelConfig(id="patientid", position=1)},
            tables={},
            not_a_field="x",  # type: ignore[call-arg]
        )
        assert cfg.name == "aumc"

    def test_unit_mapping(self) -> None:
        """AUMC's unit_mapping (R installs these units when the source is attached)."""
        cfg = SourceConfig.model_validate(
            {
                "name": "aumc",
                "id_cfg": {"patient": {"id": "patientid", "position": 1}},
                "tables": {},
                "unit_mapping": [{"symbol": "uur", "def": "1 hour"}],
            }
        )
        assert [(m.symbol, m.definition) for m in cfg.unit_mapping] == [("uur", "1 hour")]

    def test_table_name_injection(self) -> None:
        """Verify model_validator injects table_name from dict key."""
        raw = {
            "name": "test",
            "id_cfg": {"patient": {"id": "pid", "position": 1}},
            "tables": {
                "admissions": {
                    "files": "ADMISSIONS.csv",
                    "cols": {},
                },
            },
        }
        cfg = SourceConfig.model_validate(raw)
        assert cfg.tables["admissions"].table_name == "admissions"

    def test_url_optional(self) -> None:
        """Some sources like AUMC have no url."""
        cfg = SourceConfig(
            name="aumc",
            id_cfg={"patient": IdLevelConfig(id="pid", position=1)},
            tables={},
        )
        assert cfg.url is None


class TestItemConfig:
    def test_scalar_id_normalization(self) -> None:
        """Normalize scalar JSON ``ids`` given as integers or strings."""
        cfg_int = ItemConfig(ids=220045)  # type: ignore[arg-type]
        assert cfg_int.ids == [220045]

        cfg_str = ItemConfig(ids="SV6")  # type: ignore[arg-type]
        assert cfg_str.ids == ["SV6"]

    def test_list_ids_kept_as_is(self) -> None:
        cfg = ItemConfig(ids=[211, 220045])
        assert cfg.ids == [211, 220045]

    def test_default_class_is_sel_itm(self) -> None:
        cfg = ItemConfig(table="chartevents")
        assert cfg.class_ == ItemClass.SEL

    def test_class_alias_from_dict(self) -> None:
        raw = {"table": "vitalperiodic", "val_var": "heartrate", "class": "col_itm"}
        cfg = ItemConfig.model_validate(raw)
        assert cfg.class_ == ItemClass.COL
        assert cfg.table == "vitalperiodic"
        assert cfg.val_var == "heartrate"

    def test_time_vars_scalar_normalization(self) -> None:
        cfg = ItemConfig(time_vars="admittime")  # type: ignore[arg-type]
        assert cfg.time_vars == ["admittime"]

    def test_extra_fields_ignored(self) -> None:
        """extra='ignore' means unknown fields don't raise."""
        raw = {
            "table": "test",
            "unknown_field": "should_be_ignored",
            "another_unknown": 123,
        }
        cfg = ItemConfig.model_validate(raw)
        assert cfg.table == "test"


class TestConceptConfig:
    def test_numeric_concept(self) -> None:
        raw = {
            "name": "hr",
            "unit": ["bpm", "/min"],
            "min": 0,
            "max": 300,
            "description": "heart rate",
            "omopid": 4239408,
            "category": "vitals",
            "sources": {
                "mimic_demo": [{"ids": [211, 220045], "table": "chartevents", "sub_var": "itemid"}]
            },
        }
        cfg = ConceptConfig.model_validate(raw)
        assert cfg.name == "hr"
        assert cfg.class_ == ConceptClass.NUM  # default
        assert cfg.unit == ["bpm", "/min"]
        assert cfg.min == 0
        assert cfg.max == 300
        assert not cfg.is_recursive

    def test_logical_concept(self) -> None:
        raw = {
            "name": "death",
            "class": "lgl_cncpt",
            "description": "in hospital mortality",
            "category": "outcome",
            "sources": {"mimic_demo": [{"table": "admissions"}]},
        }
        cfg = ConceptConfig.model_validate(raw)
        assert cfg.class_ == ConceptClass.LGL
        assert cfg.description == "in hospital mortality"

    def test_factor_concept(self) -> None:
        raw = {
            "name": "adm",
            "class": "fct_cncpt",
            "levels": ["med", "surg", "other"],
            "description": "admission type",
            "target": "id_tbl",
            "sources": {},
        }
        cfg = ConceptConfig.model_validate(raw)
        assert cfg.class_ == ConceptClass.FCT
        assert cfg.levels == ["med", "surg", "other"]
        assert cfg.target == "id_tbl"

    def test_interval_by_name(self) -> None:
        raw = {
            "name": "dobu60",
            "class": "rec_cncpt",
            "concepts": ["dobu_rate", "dobu_dur"],
            "interval": {"dobu_dur": "00:01:00"},
            "description": "dobutamine administration for min 1h",
        }
        assert ConceptConfig.model_validate(raw).interval == {"dobu_dur": "00:01:00"}
        raw["interval"] = {"dobu_dur": "00:01:00", "dopa_dur": "00:01:00"}
        with pytest.raises(ValidationError, match=r"dobu60: interval names \['dopa_dur'\], not in"):
            ConceptConfig.model_validate(raw)

    def test_recursive_concept(self) -> None:
        raw = {
            "name": "map",
            "class": "rec_cncpt",
            "concepts": ["sbp", "dbp", "map_raw"],
            "callback": "map_imputation",
            "description": "mean arterial pressure",
        }
        cfg = ConceptConfig.model_validate(raw)
        assert cfg.class_ == ConceptClass.REC
        assert cfg.concepts == ["sbp", "dbp", "map_raw"]
        assert cfg.callback == "map_imputation"
        assert cfg.is_recursive
        assert cfg.sources is None

    def test_class_as_list(self) -> None:
        """Some concepts have class: ["unt_cncpt", "num_cncpt"]."""
        raw = {
            "name": "dex",
            "class": ["unt_cncpt", "num_cncpt"],
            "description": "test",
            "sources": {},
        }
        cfg = ConceptConfig.model_validate(raw)
        assert isinstance(cfg.class_, list)
        assert cfg.class_ == [ConceptClass.UNT, ConceptClass.NUM]
        assert cfg.primary_class == ConceptClass.UNT

    def test_nested_unit_lists(self) -> None:
        """rec_cncpt can have unit as list of lists."""
        raw = {
            "name": "map",
            "class": "rec_cncpt",
            "concepts": ["sbp", "dbp", "map_raw"],
            "unit": [["mmHg", "mm Hg"], ["mmHg", "mm Hg"], ["mmHg", "mm Hg"]],
            "description": "test",
        }
        cfg = ConceptConfig.model_validate(raw)
        assert cfg.unit == [["mmHg", "mm Hg"], ["mmHg", "mm Hg"], ["mmHg", "mm Hg"]]

    def test_source_names_property(self) -> None:
        raw = {
            "name": "hr",
            "description": "test",
            "sources": {
                "mimic_demo": [{"table": "chartevents"}],
                "eicu": [{"table": "vitalperiodic"}],
            },
        }
        cfg = ConceptConfig.model_validate(raw)
        assert cfg.source_names == ["eicu", "mimic_demo"]  # sorted

    def test_items_for_source(self) -> None:
        raw = {
            "name": "hr",
            "description": "test",
            "sources": {
                "mimic_demo": [{"ids": [211, 220045], "table": "chartevents", "sub_var": "itemid"}],
                "eicu": [{"table": "vitalperiodic", "val_var": "heartrate", "class": "col_itm"}],
            },
        }
        cfg = ConceptConfig.model_validate(raw)
        mimic_items = cfg.items_for_source("mimic_demo")
        assert len(mimic_items) == 1
        assert mimic_items[0].table == "chartevents"
        assert mimic_items[0].ids == [211, 220045]

    def test_items_for_version(self) -> None:
        """A ``name@version`` list replaces the family list; ``[]`` removes the concept."""
        raw = {
            "name": "hr",
            "description": "test",
            "sources": {
                "miiv": [{"ids": [220045], "table": "chartevents", "sub_var": "itemid"}],
                "miiv@3.1": [{"ids": [1, 2], "table": "chartevents", "sub_var": "itemid"}],
                "miiv@2.2": [],
            },
        }
        cfg = ConceptConfig.model_validate(raw)
        assert cfg.items_for_source("miiv")[0].ids == [220045]
        assert cfg.items_for_source("miiv", "3.1")[0].ids == [1, 2]
        assert cfg.items_for_source("miiv", "2.2") == []
        assert cfg.items_for_source("miiv", "4.0")[0].ids == [220045]  # fallback
        assert cfg.has_items("miiv") and cfg.has_items("miiv", "3.1")
        assert not cfg.has_items("miiv", "2.2")
        assert not cfg.has_items("eicu") and not cfg.has_items("eicu", "2.0")


class TestSourceKey:
    def test_key_and_version(self) -> None:
        cfg = SourceConfig.model_validate({"name": "toy", "id_cfg": {}, "tables": {}})
        assert (cfg.version, cfg.key) == (None, "toy")
        versioned = cfg.model_copy(update={"version": "3.1"})
        assert versioned.key == "toy@3.1"
