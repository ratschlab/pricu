"""Tests for finding the concepts that a change of the configuration affects."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pricu.config import changes
from pricu.config.changes import changed_concepts, changed_tables, concept_lines
from pricu.config.loader import _read_src_json, parse_src_key

_PACKAGE = Path(changes.__file__).parents[1]


def _copy(folder: Path) -> Path:
    package = folder / "src" / "pricu"
    for part in ("config", "data"):
        shutil.copytree(
            _PACKAGE / part, package / part, ignore=shutil.ignore_patterns("__pycache__")
        )
    return package


@pytest.fixture(scope="module")
def before(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _copy(tmp_path_factory.mktemp("before"))


@pytest.fixture
def after(tmp_path: Path) -> Path:
    return _copy(tmp_path)


def _edit(package: Path, concept: str, change: Callable[[dict[str, Any]], object]) -> None:
    """Change the definition of a concept in a copy of the package."""
    for path in (package / "config" / "concept_dict").glob("*.json"):
        entries = json.loads(path.read_text())
        if concept in entries:
            change(entries[concept])
            path.write_text(json.dumps(entries, indent=4, ensure_ascii=False) + "\n")
            return
    raise AssertionError(concept)


def _edit_table(package: Path, file: str, table: str) -> None:
    """Change the configuration of a table in a copy of the package."""
    path = package / "config" / "data_sources" / file
    config = _read_src_json(path)
    config.setdefault("tables", {}).setdefault(table, {})["defaults"] = {"val_var": "other"}
    path.write_text(json.dumps(config, indent=4))


def _names(keys: set[str]) -> set[str]:
    return {parse_src_key(key)[0] for key in keys}


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


class TestChangedConcepts:
    def test_no_change(self, before: Path, after: Path) -> None:
        assert changed_concepts(before, after) == {}

    def test_item_of_one_source(self, before: Path, after: Path) -> None:
        _edit(after, "plt", lambda c: c["sources"]["hirid"][0].update(ids=[1]))
        found = changed_concepts(before, after)
        assert {"plt", "sofa_coag", "sofa"} <= found.keys()
        assert _names(set.union(*found.values())) == {"hirid"}
        assert "hr" not in found

    def test_limits_concern_every_source(self, before: Path, after: Path) -> None:
        _edit(after, "plt", lambda c: c.update(max=1))
        found = changed_concepts(before, after)
        sources = {"mimic", "miiv", "eicu", "hirid", "aumc", "sic", "eicu_demo"}
        assert sources <= _names(found["plt"])
        assert found["sofa"] >= found["plt"]

    def test_texts_change_no_value(self, before: Path, after: Path) -> None:
        _edit(after, "plt", lambda c: c.update(description="x", omopid=1, category="x"))
        assert changed_concepts(before, after) == {}

    def test_new_and_removed_concept(self, before: Path, after: Path) -> None:
        def rename(folder: Path) -> None:
            path = folder / "config" / "concept_dict" / "chemistry.json"
            entries = json.loads(path.read_text())
            entries["alb_new"] = entries.pop("alb")
            path.write_text(json.dumps(entries, indent=4))

        rename(after)
        found = changed_concepts(before, after)
        assert found["alb"] == found["alb_new"]
        assert {"mimic", "eicu_demo"} <= _names(found["alb"])

    def test_table_of_a_source(self, before: Path, after: Path) -> None:
        path = after / "config" / "data_sources" / "eicu_demo" / "eicu_demo.json"
        _replace(path, '"labmeasurenamesystem"', '"labmeasurenameinterface"')
        found = changed_concepts(before, after)
        assert _names(found["alb"]) == {"eicu_demo"}
        assert "hr" not in found
        assert _names(changed_tables(before, after)) == {"eicu_demo"}

    @pytest.mark.parametrize(
        ("source", "table", "concept", "other"),
        [
            pytest.param("miiv", "transfers", "death_icu", "alb", id="a callback"),
            pytest.param("hirid", "variables", "alb", None, id="the code for a class of items"),
        ],
    )
    def test_table_that_no_item_names(
        self, before: Path, after: Path, source: str, table: str, concept: str, other: str | None
    ) -> None:
        _edit_table(after, f"{source}/{source}.json", table)
        found = changed_concepts(before, after)
        assert _names(found[concept]) == {source}
        assert other not in found

    def test_items_of_one_version(self, before: Path, after: Path) -> None:
        def change(concept: dict[str, Any]) -> None:
            concept["sources"]["miiv@2.2"] = [{**concept["sources"]["miiv"][0], "ids": [1]}]

        _edit(after, "alb", change)
        assert changed_concepts(before, after)["alb"] == {"miiv@2.2"}

    def test_table_of_one_version(self, before: Path, after: Path) -> None:
        _edit_table(after, "miiv/v2_2.json", "labevents")
        assert changed_concepts(before, after)["alb"] == {"miiv@2.2"}
        assert changed_tables(before, after) == {"miiv@2.2"}

    @pytest.mark.parametrize(
        ("function", "concepts"),
        [
            pytest.param("sofa_resp", {"sofa_resp", "sofa"}, id="and the concepts built from it"),
            pytest.param("_match_fio2", {"pafi", "safi"}, id="a helper of two callbacks"),
        ],
    )
    def test_code_of_a_callback(
        self, before: Path, after: Path, function: str, concepts: set[str]
    ) -> None:
        for path in (after / "data" / "callbacks" / "concept_callbacks").glob("*.py"):
            code = path.read_text()
            path.write_text(code.replace(f"def {function}(", f"def {function}(extra, ", 1))
        found = changed_concepts(before, after)
        assert concepts <= found.keys()
        assert "sofa_coag" not in found

    @pytest.mark.parametrize(
        ("file", "old", "new", "affected", "other"),
        [
            pytest.param(
                "general.py", "def as_numeric(", "def as_numeric(extra, ", "cvp", "ca",
                id="as.numeric",
            ),
            pytest.param(
                "registry.py", '"_op_mul": operator.mul', '"_op_mul": operator.add', "ca", "cvp",
                id="an operator in backticks",
            ),
            pytest.param(
                "registry.py", "s = callback_str", "s = callback_str.lower()", "ca", "alb",
                id="the translation itself",
            ),
        ],
    )  # fmt: skip
    def test_callback_in_r_syntax(
        self, before: Path, after: Path, file: str, old: str, new: str, affected: str, other: str
    ) -> None:
        _replace(after / "data" / "callbacks" / file, old, new)
        found = {
            name for name, keys in changed_concepts(before, after).items() if "eicu" in _names(keys)
        }
        assert affected in found
        assert other not in found

    def test_docstrings_and_comments_change_no_value(self, before: Path, after: Path) -> None:
        path = after / "data" / "callbacks" / "concept_callbacks" / "respiratory.py"
        _replace(path, '    """', '    """Another text. ')
        path.write_text(path.read_text() + "\n# a comment\n")
        assert changed_concepts(before, after) == {}


class TestConceptLines:
    def test_first_changed_line(self, before: Path, after: Path) -> None:
        path = next(
            p
            for p in (after / "config" / "concept_dict").glob("*.json")
            if '\n    "plt": {' in p.read_text()
        )
        lines = path.read_text().splitlines()
        start = lines.index('    "plt": {')
        changed = next(i for i in range(start, len(lines)) if '"max"' in lines[i])
        lines[changed] = '        "max": 1,'
        path.write_text("\n".join(lines) + "\n")
        found = concept_lines(before, after)
        assert found["plt"] == (f"src/pricu/config/concept_dict/{path.name}", changed + 1)

    def test_unchanged_concept_points_to_its_name(self, before: Path, after: Path) -> None:
        name, number = concept_lines(before, after)["alb"]
        path = after.parents[1] / name
        assert path.read_text().splitlines()[number - 1] == '    "alb": {'


class TestGit:
    @pytest.fixture
    def repo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        package = tmp_path / "repo" / "src" / "pricu"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("state = 1\n")
        monkeypatch.setattr(changes, "_PACKAGE", package)
        self.git("init", "-q", "-b", "main")
        self.commit()
        return package

    @staticmethod
    def git(*args: str) -> str:
        command = ["git", "-c", "user.name=test", "-c", "user.email=test", *args]
        done = subprocess.run(
            command, cwd=changes._PACKAGE, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "state")
        return self.git("rev-parse", "--short=10", "HEAD")

    def test_branch_point_and_export(self, repo: Path, tmp_path: Path) -> None:
        base = changes.current_commit()
        assert base is not None
        self.git("switch", "-q", "-c", "topic")
        (repo / "__init__.py").write_text("state = 2\n")
        assert changes.current_commit() == f"{base} with local changes"
        self.commit()
        self.git("switch", "-q", "main")
        (repo / "__init__.py").write_text("state = 3\n")
        self.commit()
        self.git("switch", "-q", "topic")
        assert changes.branch_point("main") == base
        exported = changes.export_package(base, tmp_path / "old")
        assert exported == tmp_path / "old" / "pricu"
        assert (exported / "__init__.py").read_text() == "state = 1\n"

    def test_unknown_revision(self, repo: Path) -> None:
        with pytest.raises(ValueError, match="git history of pricu"):
            changes.branch_point("no-such-revision")

    def test_no_checkout(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(changes, "_PACKAGE", tmp_path)
        assert changes.current_commit() is None
        with pytest.raises(ValueError, match="git history of pricu"):
            changes.branch_point("main")
