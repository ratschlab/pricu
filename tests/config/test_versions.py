"""Source versions: keys, overlay files, merge rules and the bundled versions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pricu.config.loader import (
    SourceVersionError,
    list_available_sources,
    list_src_versions,
    load_src_cfg,
    parse_src_key,
    src_cfg_path,
    version_token,
    version_tuple,
)
from pricu.config.models import SourceConfig


def _base(**extra: Any) -> dict[str, Any]:
    """Build a source fixture with table counts and a URL."""
    cfg: dict[str, Any] = {
        "name": "toy",
        "url": "https://example.org/files/toy/2.0",
        "id_cfg": {"patient": {"id": "pid", "position": 1, "table": "pat"}},
        "tables": {
            "pat": {
                "files": "pat.csv",
                "defaults": {"time_vars": "birth"},
                "num_rows": 20,
                "cols": {
                    "pid": {"name": "PID", "spec": "col_integer"},
                    "birth": {"name": "BIRTH", "spec": "col_datetime"},
                },
            },
            "obs": {
                "files": ["obs.csv"],
                "defaults": [],
                "num_rows": 200,
                "cols": {
                    "pid": {"name": "PID", "spec": "col_integer"},
                    "val": {"name": "VAL", "spec": "col_double"},
                },
                "partitioning": {"col": "pid", "breaks": [5]},
            },
        },
    }
    cfg.update(extra)
    return cfg


def _v2() -> dict[str, Any]:
    return {
        "version": "2.0",
        "url": "https://example.org/files/toy/2.0",
        "tables": {"pat": {"num_rows": 20}, "obs": {"num_rows": 200}},
    }


def _v1() -> dict[str, Any]:
    return {
        "version": "1.0",
        "url": "https://example.org/files/toy/1.0",
        "tables": {"pat": {"num_rows": 10}, "obs": {"num_rows": 100}},
    }


def _write(root: Path, base: dict[str, Any], *overlays: dict[str, Any]) -> Path:
    folder = root / base["name"]
    folder.mkdir(parents=True)
    (folder / f"{base['name']}.json").write_text(json.dumps([base]))
    for overlay in overlays:
        (folder / f"{version_token(overlay['version'])}.json").write_text(json.dumps(overlay))
    return root


class TestKeys:
    @pytest.mark.parametrize(
        ("key", "parsed"),
        [
            ("miiv", ("miiv", None)),
            ("miiv@3.1", ("miiv", "3.1")),
            ("miiv@3.10", ("miiv", "3.10")),
            ("toy@0", ("toy", "0")),
            ("toy@0.1.0", ("toy", "0.1.0")),
        ],
    )
    def test_parse(self, key: str, parsed: tuple[str, str | None]) -> None:
        assert parse_src_key(key) == parsed

    @pytest.mark.parametrize(
        "key",
        [
            "",
            "@3.1",
            "miiv@",
            "miiv@3.1@2",
            "miiv@3x1",
            "miiv@03.1",
            "miiv@3.01",
            "miiv@3.",
            "miiv@v3",
        ],
    )
    def test_malformed(self, key: str) -> None:
        with pytest.raises(SourceVersionError, match="Malformed source key"):
            parse_src_key(key)

    def test_numeric_order(self) -> None:
        versions = ["3.10", "3.9", "10.0", "2.2", "3.1"]
        assert sorted(versions, key=version_tuple) == ["2.2", "3.1", "3.9", "3.10", "10.0"]

    def test_token(self) -> None:
        assert version_token("3.1") == "v3_1"
        assert version_token("3.10") == "v3_10"
        with pytest.raises(SourceVersionError):
            version_token("3.1.x")

    def test_at_in_source_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not contain '@'"):
            SourceConfig.model_validate({"name": "a@b", "id_cfg": {}, "tables": {}})

    def test_malformed_version_field_rejected(self) -> None:
        with pytest.raises(ValueError, match="malformed version"):
            SourceConfig.model_validate({"name": "a", "version": "1.x", "id_cfg": {}, "tables": {}})


class TestDiscovery:
    def test_versions_and_default(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(), _v2(), _v1())
        assert list_available_sources(root) == ["toy"]
        assert list_src_versions("toy", root) == ["1.0", "2.0"]
        cfg = load_src_cfg("toy", root)
        assert (cfg.version, cfg.key, cfg.url) == ("2.0", "toy@2.0", _v2()["url"])
        old = load_src_cfg("toy@1.0", root)
        assert old.key == "toy@1.0"
        assert {t: c.num_rows for t, c in old.tables.items()} == {"pat": 10, "obs": 100}

    def test_ten_after_nine(self, tmp_path: Path) -> None:
        nine = {**_v1(), "version": "3.9", "url": "u9"}
        ten = {**_v2(), "version": "3.10", "url": "u10"}
        root = _write(tmp_path, _base(url="u10"), nine, ten)
        assert load_src_cfg("toy", root).version == "3.10"

    def test_unknown_version(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(), _v2(), _v1())
        with pytest.raises(SourceVersionError, match=r"no version '3.0'.*1.0, 2.0 \(default 2.0\)"):
            load_src_cfg("toy@3.0", root)

    def test_file_name_and_version_field_disagree(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(), _v2())
        (root / "toy" / "v1_0.json").write_text(json.dumps(_v2()))
        with pytest.raises(ValueError, match="file name says '1.0'"):
            load_src_cfg("toy", root)

    @pytest.mark.parametrize("name", ["v1.0.json", "v01.json", "notes.json", "toy@1.0.json"])
    def test_unexpected_file_in_folder(self, tmp_path: Path, name: str) -> None:
        root = _write(tmp_path, _base(), _v2())
        (root / "toy" / name).write_text("{}")
        with pytest.raises(ValueError, match="unexpected file"):
            load_src_cfg("toy", root)

    def test_custom_flat_config_is_versionless(self, tmp_path: Path) -> None:
        (tmp_path / "toy.json").write_text(json.dumps([_base()]))
        cfg = load_src_cfg("toy", tmp_path)
        assert cfg.version is None and cfg.key == "toy"
        assert list_src_versions("toy", tmp_path) == []
        with pytest.raises(SourceVersionError, match="has no versions"):
            load_src_cfg("toy@2.0", tmp_path)

    def test_folder_without_overlay_is_versionless(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base())
        assert load_src_cfg("toy", root).version is None

    def test_src_cfg_path_takes_a_key(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(), _v2())
        assert src_cfg_path("toy@2.0", root) == root / "toy" / "toy.json"

    def test_versionless_config_dump(self) -> None:
        cfg = SourceConfig.model_validate({"name": "x", "id_cfg": {}, "tables": {}})
        assert cfg.version is None and cfg.key == "x"
        assert "version" not in cfg.model_dump(exclude_none=True)


class TestOverlayValidation:
    @pytest.mark.parametrize(
        ("at", "message"),
        [
            ("colour", "'colour' is not a field of SourceConfig"),
            ("name", "'name' cannot be set"),
            ("tables.pat.rows", "'tables.pat.rows' is not a field of TableConfig"),
            (
                "tables.pat.cols.pid.type",
                "'tables.pat.cols.pid.type' is not a field of ColumnConfig",
            ),
            (
                "tables.pat.defaults.index",
                "'tables.pat.defaults.index' is not a field of TableDefaults",
            ),
            ("tables.obs.partitioning.brk", "'tables.obs.partitioning.brk' is not a field of"),
            ("id_cfg.patient.idx", "'id_cfg.patient.idx' is not a field of IdLevelConfig"),
            ("tables.pat.table_name", "'tables.pat.table_name' cannot be set"),
        ],
    )
    def test_unknown_field(self, tmp_path: Path, at: str, message: str) -> None:
        overlay = _v2()
        *parents, leaf = at.split(".")
        node = overlay
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = "x"
        root = _write(tmp_path, _base(), overlay)
        with pytest.raises(ValueError, match=message):
            load_src_cfg("toy", root)

    @pytest.mark.parametrize("at", ["tables.pat", "tables.pat.cols.pid", "id_cfg.patient"])
    def test_map_entry_must_be_object(self, tmp_path: Path, at: str) -> None:
        overlay = _v2()
        *parents, leaf = at.split(".")
        node = overlay
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = 3
        root = _write(tmp_path, _base(), overlay)
        with pytest.raises(ValueError, match="must be an object or null"):
            load_src_cfg("toy", root)

    def test_optional_field_absent_from_base_allowed(self, tmp_path: Path) -> None:
        overlay = _v2()
        overlay["tables"]["pat"]["encoding"] = "windows-1252"
        overlay["tables"]["pat"]["defaults"] = {"val_var": "pid"}
        overlay["id_cfg"] = {"patient": {"start": "birth"}}
        root = _write(tmp_path, _base(), overlay)
        cfg = load_src_cfg("toy", root)
        assert cfg.tables["pat"].encoding == "windows-1252"
        assert cfg.tables["pat"].defaults.val_var == "pid"
        assert cfg.tables["pat"].defaults.time_vars == [
            "birth"
        ]  # the merge preserves the base time variable
        assert cfg.id_cfg["patient"].start == "birth"

    def test_new_entries_in_maps(self, tmp_path: Path) -> None:
        overlay = _v1()
        overlay["tables"]["pat"]["cols"] = {"sex": {"name": "SEX", "spec": "col_character"}}
        overlay["tables"]["extra"] = {
            "files": "extra.csv",
            "num_rows": 5,
            "cols": {"pid": {"name": "PID", "spec": "col_integer"}},
        }
        overlay["id_cfg"] = {"stay": {"id": "sid", "position": 2}}
        root = _write(tmp_path, _base(), _v2(), overlay)
        cfg = load_src_cfg("toy@1.0", root)
        assert list(cfg.tables["pat"].cols) == ["pid", "birth", "sex"]
        assert cfg.tables["extra"].num_rows == 5 and cfg.tables["extra"].files == ["extra.csv"]
        assert cfg.id_cfg["stay"].position == 2
        assert "extra" not in load_src_cfg("toy@2.0", root).tables

    @pytest.mark.parametrize(
        "patch",
        [
            {"unit_mapping": None},
            {"tables": {"nope": None}},
            {"tables": {"pat": {"num_rows": 20, "cols": {"nope": None}}}},
            {"tables": {"pat": {"num_rows": 20, "encoding": None}}},
        ],
    )
    def test_null_only_on_existing_keys(self, tmp_path: Path, patch: dict[str, Any]) -> None:
        overlay = _v2()
        for key, value in patch.items():
            if key == "tables":
                overlay["tables"].update(value)
            else:
                overlay[key] = value
        root = _write(tmp_path, _base(), overlay)
        with pytest.raises(ValueError, match="is null but the base has no such"):
            load_src_cfg("toy", root)

    def test_null_deletes(self, tmp_path: Path) -> None:
        base = _base()
        base["tables"]["pat"]["encoding"] = "latin1"
        old = {
            "version": "1.0",
            "url": None,
            "tables": {
                "obs": {"num_rows": None, "partitioning": None, "cols": {"val": None}},
                "pat": {"num_rows": 10, "encoding": None},
            },
        }
        root = _write(tmp_path, base, _v2(), old)
        cfg = load_src_cfg("toy@1.0", root)
        assert cfg.url is None
        assert cfg.tables["obs"].num_rows is None and cfg.tables["obs"].partitioning is None
        assert list(cfg.tables["obs"].cols) == ["pid"]
        assert cfg.tables["pat"].encoding is None

    def test_null_deletes_a_table(self, tmp_path: Path) -> None:
        old = {**_v1(), "tables": {"pat": {"num_rows": 10}, "obs": None}}
        root = _write(tmp_path, _base(), _v2(), old)
        assert list(load_src_cfg("toy@1.0", root).tables) == ["pat"]

    def test_lists_replace(self, tmp_path: Path) -> None:
        old = _v1()
        old["tables"]["obs"]["files"] = ["obs_a.csv", "obs_b.csv"]
        old["tables"]["obs"]["partitioning"] = {"breaks": [2, 4]}
        old["tables"]["pat"]["files"] = "patients.csv"
        root = _write(tmp_path, _base(), _v2(), old)
        cfg = load_src_cfg("toy@1.0", root)
        assert cfg.tables["obs"].files == ["obs_a.csv", "obs_b.csv"]
        assert cfg.tables["obs"].partitioning is not None
        assert cfg.tables["obs"].partitioning.breaks == [2, 4]
        assert cfg.tables["obs"].partitioning.col == "pid"
        assert cfg.tables["pat"].files == ["patients.csv"]


class TestCompleteness:
    def test_url_required_when_base_has_one(self, tmp_path: Path) -> None:
        overlay = _v1()
        del overlay["url"]
        root = _write(tmp_path, _base(), _v2(), overlay)
        with pytest.raises(ValueError, match="'url' missing"):
            load_src_cfg("toy", root)

    def test_count_required_for_surviving_tables(self, tmp_path: Path) -> None:
        overlay = _v1()
        del overlay["tables"]["obs"]
        root = _write(tmp_path, _base(), _v2(), overlay)
        with pytest.raises(ValueError, match=r"'tables.obs.num_rows' missing"):
            load_src_cfg("toy", root)

    def test_deleted_table_needs_no_count(self, tmp_path: Path) -> None:
        overlay = {**_v1(), "tables": {"pat": {"num_rows": 10}, "obs": None}}
        root = _write(tmp_path, _base(), _v2(), overlay)
        assert "obs" not in load_src_cfg("toy@1.0", root).tables

    def test_uncounted_base_table_needs_no_count(self, tmp_path: Path) -> None:
        base = _base()
        del base["tables"]["obs"]["num_rows"]
        v2 = _v2()
        del v2["tables"]["obs"]
        root = _write(tmp_path, base, v2)
        assert load_src_cfg("toy", root).tables["obs"].num_rows is None

    def test_new_table_needs_count_or_null(self, tmp_path: Path) -> None:
        extra = {"files": "x.csv", "cols": {"pid": {"name": "PID", "spec": "col_integer"}}}
        overlay = _v1()
        overlay["tables"]["extra"] = dict(extra)
        root = _write(tmp_path, _base(), _v2(), overlay)
        with pytest.raises(ValueError, match="new table 'tables.extra' needs 'num_rows'"):
            load_src_cfg("toy", root)
        overlay["tables"]["extra"] = {**extra, "num_rows": None}
        (root / "toy" / "v1_0.json").write_text(json.dumps(overlay))
        assert load_src_cfg("toy@1.0", root).tables["extra"].num_rows is None


class TestNullBaseValues:
    """Version overlays treat null base values as missing."""

    @pytest.mark.parametrize("url_in_overlay", [False, True])
    def test_base_with_null_url(self, tmp_path: Path, url_in_overlay: bool) -> None:
        v1, v2 = _v1(), _v2()
        for overlay in (v1, v2):
            if url_in_overlay:
                overlay["url"] = None
            else:
                del overlay["url"]
        root = _write(tmp_path, _base(url=None), v2, v1)
        assert list_src_versions("toy", root) == ["1.0", "2.0"]
        assert load_src_cfg("toy@1.0", root).url is None
        assert load_src_cfg("toy", root).tables["pat"].num_rows == 20

    def test_overlay_may_set_a_url_the_base_lacks(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(url=None), {**_v2(), "url": None}, _v1())
        assert load_src_cfg("toy@1.0", root).url == "https://example.org/files/toy/1.0"
        assert load_src_cfg("toy@2.0", root).url is None

    def test_base_with_null_count(self, tmp_path: Path) -> None:
        base = _base()
        base["tables"]["obs"]["num_rows"] = None
        v1, v2 = _v1(), _v2()
        del v1["tables"]["obs"]
        del v2["tables"]["obs"]
        root = _write(tmp_path, base, v2, v1)
        assert load_src_cfg("toy@1.0", root).tables["obs"].num_rows is None


class TestOverlayValueTypes:
    @pytest.mark.parametrize("url", [[], {}, 3, True])
    def test_url_type(self, tmp_path: Path, url: Any) -> None:
        root = _write(tmp_path, _base(), _v2(), {**_v1(), "url": url})
        with pytest.raises(ValueError, match=r"v1_0\.json: 'url' must be a string or null"):
            load_src_cfg("toy@1.0", root)

    @pytest.mark.parametrize("rows", ["10", [], 1.5, True, {}])
    def test_count_type(self, tmp_path: Path, rows: Any) -> None:
        overlay = _v1()
        overlay["tables"]["pat"]["num_rows"] = rows
        root = _write(tmp_path, _base(), _v2(), overlay)
        with pytest.raises(
            ValueError, match=r"v1_0\.json: 'tables\.pat\.num_rows' must be an integer or null"
        ):
            load_src_cfg("toy@1.0", root)

    def test_tables_type(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(), _v2(), {**_v1(), "tables": []})
        with pytest.raises(ValueError, match=r"v1_0\.json: 'tables' must be an object"):
            load_src_cfg("toy@1.0", root)

    def test_null_values_are_valid(self, tmp_path: Path) -> None:
        overlay = _v1()
        overlay["tables"]["pat"]["num_rows"] = None
        root = _write(tmp_path, _base(), _v2(), overlay)
        assert load_src_cfg("toy@1.0", root).tables["pat"].num_rows is None


class TestFlatConfigs:
    def test_version_field_of_a_flat_config_stays_versionless(self, tmp_path: Path) -> None:
        # The field is file metadata for custom configs, which are versionless.
        (tmp_path / "toy.json").write_text(json.dumps({**_base(), "version": "1.0"}))
        cfg = load_src_cfg("toy", tmp_path)
        assert cfg.version is None and cfg.key == "toy"
        with pytest.raises(SourceVersionError, match="has no versions"):
            load_src_cfg("toy@1.0", tmp_path)


class TestBaseConsistency:
    def test_base_must_equal_one_version(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(url="https://example.org/other"), _v2(), _v1())
        with pytest.raises(ValueError, match="match none of the versions"):
            load_src_cfg("toy", root)

    def test_missing_values_count(self, tmp_path: Path) -> None:
        """A base without a count is not the version that has one."""
        base = _base()
        del base["tables"]["obs"]["num_rows"]
        root = _write(tmp_path, base, _v2())
        with pytest.raises(ValueError, match="match none of the versions"):
            load_src_cfg("toy", root)

    def test_null_count_is_not_the_base_count(self, tmp_path: Path) -> None:
        v2 = _v2()
        v2["tables"]["obs"]["num_rows"] = None
        root = _write(tmp_path, _base(), v2)
        with pytest.raises(ValueError, match="match none of the versions"):
            load_src_cfg("toy", root)

    def test_two_versions_with_one_projection(self, tmp_path: Path) -> None:
        twin = {**_v2(), "version": "2.1"}
        root = _write(tmp_path, _base(), _v2(), twin)
        with pytest.raises(ValueError, match="same URL and row counts as version"):
            load_src_cfg("toy", root)

    def test_base_without_url_or_counts(self, tmp_path: Path) -> None:
        base = _base()
        del base["url"]
        for tbl in base["tables"].values():
            del tbl["num_rows"]
        root = _write(tmp_path, base, {"version": "1.0.1"})
        cfg = load_src_cfg("toy", root)
        assert cfg.url is None and cfg.version == "1.0.1"


class TestReferences:
    def test_deleted_column_still_named(self, tmp_path: Path) -> None:
        overlay = _v1()
        overlay["tables"]["pat"]["cols"] = {"birth": None}
        root = _write(tmp_path, _base(), _v2(), overlay)
        with pytest.raises(ValueError, match=r"tables.pat.time_vars: unknown column 'birth'"):
            load_src_cfg("toy", root)

    def test_deleted_table_still_named(self, tmp_path: Path) -> None:
        overlay = {**_v1(), "tables": {"pat": None, "obs": {"num_rows": 100}}}
        root = _write(tmp_path, _base(), _v2(), overlay)
        with pytest.raises(ValueError, match="id_cfg.patient.table: unknown table 'pat'"):
            load_src_cfg("toy", root)

    def test_partition_column_deleted(self, tmp_path: Path) -> None:
        overlay = _v1()
        overlay["tables"]["obs"]["cols"] = {"pid": None}
        root = _write(tmp_path, _base(), _v2(), overlay)
        with pytest.raises(ValueError, match="tables.obs.partitioning.col"):
            load_src_cfg("toy", root)

    def test_new_reference_to_unknown_column(self, tmp_path: Path) -> None:
        overlay = _v1()
        overlay["tables"]["obs"]["defaults"] = {"val_var": "value"}
        root = _write(tmp_path, _base(), _v2(), overlay)
        with pytest.raises(ValueError, match="tables.obs.val_var: unknown column 'value'"):
            load_src_cfg("toy", root)

    def test_reference_broken_in_base_is_kept(self, tmp_path: Path) -> None:
        """Versions may inherit a dangling reference from the base."""
        base = _base()
        base["tables"]["obs"]["defaults"] = {"index_var": "OFFSET"}
        root = _write(tmp_path, base, _v2())
        assert load_src_cfg("toy", root).tables["obs"].defaults.index_var == "OFFSET"


class TestCache:
    def test_changed_overlay_is_read_again(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(), _v2(), _v1())
        assert load_src_cfg("toy@1.0", root).tables["pat"].num_rows == 10
        overlay = _v1()
        overlay["tables"]["pat"]["num_rows"] = 11
        (root / "toy" / "v1_0.json").write_text(json.dumps(overlay) + " ")
        assert load_src_cfg("toy@1.0", root).tables["pat"].num_rows == 11

    def test_calls_share_no_configuration(self, tmp_path: Path) -> None:
        root = _write(tmp_path, _base(), _v2())
        first = load_src_cfg("toy", root)
        first.tables.pop("obs")
        assert "obs" in load_src_cfg("toy", root).tables


# Bundled source versions
BUNDLED_VERSIONS = {
    "aumc": ["1.0.2"],
    "eicu": ["2.0"],
    "eicu_demo": ["2.0.1"],
    "hirid": ["1.1.1"],
    "miiv": ["2.2", "3.1"],
    "miiv_demo": ["2.2"],
    "mimic": ["1.4"],
    "mimic_demo": ["1.4"],
    "sic": ["1.0.6", "1.0.8"],
}


class TestBundled:
    def test_every_source_declares_its_versions(self) -> None:
        assert {n: list_src_versions(n) for n in list_available_sources()} == BUNDLED_VERSIONS

    @pytest.mark.parametrize("key", [f"{n}@{v}" for n, vs in BUNDLED_VERSIONS.items() for v in vs])
    def test_every_version_resolves(self, key: str) -> None:
        cfg = load_src_cfg(key)
        assert cfg.key == key
        if cfg.url is not None:
            assert cfg.url.endswith("/" + cfg.version)  # type: ignore[operator]

    def test_default_is_latest(self) -> None:
        assert load_src_cfg("miiv").key == "miiv@3.1"
        assert load_src_cfg("sic").key == "sic@1.0.8"

    def test_miiv_versions_differ_in_every_count(self) -> None:
        """Every table count differs between the two versions.

        Files of one version in the other's folder therefore fail on the first table.
        """
        old, new = load_src_cfg("miiv@2.2"), load_src_cfg("miiv@3.1")
        assert old.tables.keys() == new.tables.keys()
        for name, tbl in old.tables.items():
            assert tbl.num_rows is not None and new.tables[name].num_rows is not None
            assert tbl.num_rows != new.tables[name].num_rows, name
        assert old.url == "https://physionet.org/files/mimiciv/2.2"
        assert new.url == "https://physionet.org/files/mimiciv/3.1"

    def test_miiv_versions_share_columns(self) -> None:
        old, new = load_src_cfg("miiv@2.2"), load_src_cfg("miiv@3.1")
        for name, tbl in old.tables.items():
            assert tbl.cols == new.tables[name].cols, name

    def test_sic_versions_differ_in_columns_and_counts(self) -> None:
        old, new = load_src_cfg("sic@1.0.6"), load_src_cfg("sic@1.0.8")
        assert old.tables.keys() == new.tables.keys()
        added = {
            name: set(new.tables[name].cols) - set(tbl.cols)
            for name, tbl in old.tables.items()
            if new.tables[name].cols != tbl.cols
        }
        assert added == {
            "cases": {
                "hospitaldischargeday",
                "hospitalstaydays",
                "admissionurgency",
                "surgicaladmissiontype",
            },
            "d_references": {"loinc_code", "loinc_short", "loinc_long"},
        }
        for name, tbl in old.tables.items():
            assert tbl.cols.items() <= new.tables[name].cols.items()
        # Only these tables keep their expected row count.
        same = {n for n, tbl in old.tables.items() if tbl.num_rows == new.tables[n].num_rows}
        assert same == {"data_range", "unitlog"}
        # The per-minute table is built from the rows of data_float_h.
        for cfg in (old, new):
            assert cfg.tables["data_float_m"].num_rows == cfg.tables["data_float_h"].num_rows
            assert cfg.tables["data_float_m"].num_rows is not None
