"""Malformed-input errors of the config loader and scalar normalisation of the models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pricu.config.loader import (
    list_available_sources,
    list_concept_categories,
    load_concept_dict,
    load_src_cfg,
)
from pricu.config.models import ConceptClass, ConceptConfig, ItemConfig, SourceConfig

_SRC = {"name": "toy", "id_cfg": {"patient": {"id": "pid", "position": 1}}, "tables": {}}


def _write(path: Path, obj: object) -> Path:
    path.write_text(json.dumps(obj))
    return path


class TestLoaderErrors:
    def test_multi_element_source_array(self, tmp_path: Path) -> None:
        _write(tmp_path / "toy.json", [_SRC, _SRC])
        with pytest.raises(ValueError, match="single-element array"):
            load_src_cfg("toy", tmp_path)

    def test_single_element_array_is_unwrapped(self, tmp_path: Path) -> None:
        _write(tmp_path / "toy.json", [_SRC])
        assert load_src_cfg("toy", tmp_path).name == "toy"

    def test_missing_dirs_list_nothing(self, tmp_path: Path) -> None:
        assert list_available_sources(tmp_path / "absent") == []
        assert list_concept_categories(tmp_path / "absent") == []

    def test_concept_file_must_be_a_dict(self, tmp_path: Path) -> None:
        _write(tmp_path / "cat.json", ["hr"])
        with pytest.raises(ValueError, match="Expected top-level dict"):
            load_concept_dict(tmp_path)

    def test_concept_spec_must_be_a_dict(self, tmp_path: Path) -> None:
        _write(tmp_path / "cat.json", {"hr": "heart rate"})
        with pytest.raises(ValueError, match="Expected dict for concept 'hr'"):
            load_concept_dict(tmp_path)

    def test_custom_dir_lists_categories(self, tmp_path: Path) -> None:
        _write(tmp_path / "vitals.json", {"hr": {"description": "heart rate"}})
        _write(tmp_path / "labs.json", {})
        assert list_concept_categories(tmp_path) == ["labs", "vitals"]
        assert set(load_concept_dict(tmp_path)) == {"hr"}


class TestModelNormalisation:
    def test_class_prefix_string_becomes_list(self) -> None:
        cfg = SourceConfig.model_validate({**_SRC, "class_prefix": "toy_cls"})
        assert cfg.class_prefix == ["toy_cls"]

    def test_item_ids_and_time_vars_none_and_tuple(self) -> None:
        cfg = ItemConfig(ids=None, time_vars=None)
        assert cfg.ids is None
        assert cfg.time_vars is None
        cfg = ItemConfig(ids=(1, "a"), time_vars=("t1", "t2"))  # type: ignore[arg-type, unused-ignore]
        assert cfg.ids == [1, "a"]
        assert cfg.time_vars == ["t1", "t2"]

    def test_concept_class_already_enum(self) -> None:
        cfg = ConceptConfig.model_validate(
            {"name": "x", "description": "d", "class": ConceptClass.LGL}
        )
        assert cfg.class_ is ConceptClass.LGL
        assert cfg.primary_class is ConceptClass.LGL

    def test_concepts_none_and_tuple(self) -> None:
        assert ConceptConfig(name="x", description="d", concepts=None).concepts is None
        cfg = ConceptConfig(name="x", description="d", concepts=("a", "b"))  # type: ignore[arg-type, unused-ignore]
        assert cfg.concepts == ["a", "b"]

    def test_no_sources(self) -> None:
        cfg = ConceptConfig(name="x", description="d")
        assert cfg.source_names == []
        assert cfg.items_for_source("toy") == []
