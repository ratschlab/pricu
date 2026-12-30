"""Find the concepts that a change of the configuration affects, and for which sources.

Compares two folders of the package, usually a git revision and the working tree. A concept
is affected for a source if one of these differs:

- its definition: the items of the source, or what holds for all sources, such as limits,
- the configuration of a table that it may read,
- the code of a callback that it names, or of what the callback uses,
- a concept that it is built from.

In doubt, a concept counts as affected. Code outside ``data/callbacks`` is not looked at. It
serves every concept, so a change there cannot be assigned to some of them.
"""

from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pricu.config.loader import _merge, _overlay_paths, _read_src_json, parse_src_key
from pricu.data.callbacks.registry import _preprocess

_PACKAGE = Path(__file__).resolve().parents[1]

# Fields that do not change any value.
_TEXTS = {"description", "category", "omopid", "omop", "name", "url", "version", "num_rows"}

# Dictionaries that give a callback the name it has in the concept dictionary.
_REGISTRIES = {"_NAMESPACE", "_OP_MAP", "CONCEPT_CALLBACKS"}

# Per concept, callback and table: what defines it, and the names of what it uses. Names of
# callbacks end in "()" and names of tables in "[]", as they may be called like a concept.
_Graph = dict[str, tuple[Any, set[str]]]
_Specs = dict[str, dict[str, Any]]


def _git(*args: str) -> bytes:
    """Run git in the package folder.

    Raises:
        ValueError: If git reports an error, or pricu does not run from a git checkout.
    """
    try:
        for command in (["ls-files", "--error-unmatch", "__init__.py"], list(args)):
            done = subprocess.run(["git", *command], cwd=_PACKAGE, capture_output=True, check=True)
    except FileNotFoundError:
        raise ValueError("git is not installed") from None
    except subprocess.CalledProcessError as exc:
        reason = exc.stderr.decode().strip()
        raise ValueError(f"cannot read the git history of pricu: {reason}") from None
    return done.stdout


def current_commit() -> str | None:
    """The commit that pricu runs from; ``None`` outside a git checkout."""
    try:
        commit = _git("rev-parse", "--short=10", "HEAD").decode().strip()
        return f"{commit} with local changes" if _git("status", "--porcelain", ".") else commit
    except ValueError:
        return None


def branch_point(revision: str) -> str:
    """The commit where the working tree branched off *revision*, e.g. ``"main"``."""
    commit = _git("merge-base", revision, "HEAD").decode().strip()
    return _git("rev-parse", "--short=10", commit).decode().strip()


def export_package(commit: str, folder: Path) -> Path:
    """Write the package as of *commit* to *folder* and return the package folder there."""
    # In a subfolder, git archives that folder, with paths relative to it.
    with tarfile.open(fileobj=io.BytesIO(_git("archive", "--format=tar", commit, "."))) as tar:
        tar.extractall(folder / _PACKAGE.name, filter="data")
    return folder / _PACKAGE.name


def changed_concepts(before: Path, after: Path) -> dict[str, set[str]]:
    """The concepts that differ between two folders of the package, with the sources concerned.

    Args:
        before: The package folder (``src/pricu``) before the change.
        after: The package folder after the change.

    Returns:
        Concept to source keys, one per version. Includes new and removed concepts. A change
        that is not specific to a source concerns every source that has the concept.
    """
    old_specs, new_specs = _concept_specs(before), _concept_specs(after)
    old_code, new_code = _callbacks(before), _callbacks(after)
    affected: dict[str, set[str]] = {}
    for key in _source_keys(after):
        old = old_code | _concepts(old_specs, key, before)
        new = new_code | _concepts(new_specs, key, after)
        changed = {n for n in old.keys() | new.keys() if old.get(n) != new.get(n)}
        while more := {n for n, (_, uses) in new.items() if n not in changed and uses & changed}:
            changed |= more
        for name in changed:
            if not name.endswith(("()", "[]")):
                affected.setdefault(name, set()).add(key)
    return dict(sorted(affected.items()))


def changed_tables(before: Path, after: Path) -> set[str]:
    """The keys of the sources whose tables are configured differently in two folders."""
    return {
        key
        for key in _source_keys(before) & _source_keys(after)
        if _source_config(before, key)[1] != _source_config(after, key)[1]
    }


def concept_lines(before: Path, after: Path) -> dict[str, tuple[str, int]]:
    """Where each concept is defined: file and line number.

    The line is the first one of the definition that differs from *before*, or the one with
    the name of the concept. The file is relative to the folder that holds ``src``.
    """
    old, lines = _text_blocks(before), {}
    for name, (path, start, block) in _text_blocks(after).items():
        previous = old[name][2] if name in old else block
        same = [a == b for a, b in zip(block, previous, strict=False)]
        first = same.index(False) if False in same else 0
        lines[name] = (path.relative_to(after.parents[1]).as_posix(), start + first)
    return lines


def _text_blocks(package: Path) -> dict[str, tuple[Path, int, list[str]]]:
    """File, first line number and lines of each entry of the concept dictionary."""
    blocks: dict[str, tuple[Path, int, list[str]]] = {}
    for path in (package / "config" / "concept_dict").glob("*.json"):
        block: list[str] = []
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if match := re.match(r' {4}"(\w+)": \{', line):
                block = []
                blocks[match[1]] = (path, number, block)
            block.append(line)
    return blocks


def _without_texts(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k not in _TEXTS}


def _concept_specs(package: Path) -> _Specs:
    return {
        name: _without_texts(spec)
        for path in (package / "config" / "concept_dict").glob("*.json")
        for name, spec in json.loads(path.read_text()).items()
    }


def _source_keys(package: Path) -> set[str]:
    """The keys of all sources in a package folder, one per version."""
    keys = set()
    for folder in (package / "config" / "data_sources").iterdir():
        versions = _overlay_paths(folder / f"{folder.name}.json") if folder.is_dir() else {}
        keys |= {f"{folder.name}@{version}" for version in versions}
    return keys


def _source_config(package: Path, key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The configuration of a source: what holds for all its tables, and the tables by name."""
    name, version = parse_src_key(key)
    base = package / "config" / "data_sources" / name / f"{name}.json"
    overlay = _overlay_paths(base).get(version or "") if base.exists() else None
    if overlay is None:
        return {}, {}
    config = _without_texts(_merge(_read_src_json(base), _read_src_json(overlay)))
    tables = config.pop("tables", {})
    return config, {table: _without_texts(cfg or {}) for table, cfg in tables.items()}


def _concepts(specs: _Specs, key: str, package: Path) -> _Graph:
    """The concepts and the tables that a source has."""
    config, tables = _source_config(package, key)
    if not config:
        return {}
    name = parse_src_key(key)[0]
    # Every concept needs the tables of the ids. The loading code names further ones, some for
    # a class of items only.
    common = {(level or {}).get("table") for level in (config.get("id_cfg") or {}).values()}
    for path in (package / "data").glob("*.py"):
        common |= set(re.findall(r"""\benv\[["'](\w+)["']\]""", path.read_text()))

    def items_of(spec: dict[str, Any]) -> list[dict[str, Any]]:
        sources = spec.get("sources") or {}
        return sources.get(key, sources.get(name)) or []

    def parts_of(spec: dict[str, Any]) -> list[str]:
        parts = spec.get("concepts") or []
        return [parts] if isinstance(parts, str) else parts

    def available(concept: str) -> bool:
        spec = specs.get(concept, {})
        return bool(items_of(spec)) or any(map(available, parts_of(spec)))

    graph: _Graph = {f"{table}[]": (cfg, set()) for table, cfg in tables.items()}
    for concept in filter(available, specs):
        spec, items = specs[concept], items_of(specs[concept])
        general = {k: v for k, v in spec.items() if k != "sources"}
        read = common | {item.get("table") for item in items}
        callbacks = [item["callback"] for item in items if item.get("callback")]
        code = " ".join(map(_translated, [spec.get("callback") or "", *callbacks]))
        loads = r"(?:fwd_concept|repeat_with_last)\(\s*['\"](\w+)"
        uses = set(parts_of(spec)) | set(re.findall(loads, code))
        uses |= {f"{word}()" for word in re.findall(r"\w+", code)}
        uses |= {"parse_callback()"} if callbacks else set()
        graph[concept] = ((general, items, config), uses | {f"{table}[]" for table in read})
    return graph


def _translated(callback: str) -> str:
    """A callback of the concept dictionary with the names that its parser gives to R syntax."""
    try:
        return _preprocess(callback)
    except ValueError:
        return callback


def _callbacks(package: Path) -> _Graph:
    """What the callback modules define at their top level, without comments and docstrings."""
    graph: _Graph = {}
    for path in sorted((package / "data" / "callbacks").rglob("*.py")):
        for name, node in _definitions(ast.parse(path.read_text())):
            code, uses = graph.get(f"{name}()", ("", set()))
            graph[f"{name}()"] = (code + ast.dump(node), uses | _used_names(node))
    return graph


def _definitions(module: ast.Module) -> Iterator[tuple[str, ast.AST]]:
    for node in ast.walk(module):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node):
            node.body = node.body[1:]
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            yield node.name, node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for name in (t.id for t in targets if isinstance(t, ast.Name)):
                if name in _REGISTRIES and isinstance(node.value, ast.Dict):
                    for key, value in zip(node.value.keys, node.value.values, strict=True):
                        if isinstance(key, ast.Constant):
                            yield str(key.value), value
                else:
                    yield name, node.value


def _used_names(node: ast.AST) -> set[str]:
    """The callbacks that the code refers to, and the concepts and tables that it reads."""
    names = [n for n in ast.walk(node) if isinstance(n, ast.Name)]
    own = {n.id for n in names if isinstance(n.ctx, ast.Store)}
    own |= {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
    uses = {f"{n.id}()" for n in names if n.id not in own}
    for part in ast.walk(node):
        if isinstance(part, ast.Call) and "concept" in getattr(part.func, "id", ""):
            constants = [a.value for a in part.args if isinstance(a, ast.Constant)]
            uses |= {value for value in constants if isinstance(value, str)}
        elif isinstance(part, ast.Subscript) and isinstance(part.slice, ast.Constant):
            uses.add(f"{part.slice.value!s}[]")
    return uses
