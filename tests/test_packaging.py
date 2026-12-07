"""The built wheel ships exactly the package.

Tests run against the source tree (editable install), so a packaging mistake
such as listing only the top-level package in ``pyproject.toml`` goes unnoticed
until someone installs the wheel. Build one from a copy of the project and
check that it contains exactly the files under ``src/pricu`` (including the
``py.typed`` marker) and that its version is ``pricu.__version__``.
"""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "pricu"
_IGNORE = ("__pycache__", "*.pyc")


def _package_files() -> set[str]:
    files = {
        p.relative_to(PKG.parent).as_posix()
        for p in PKG.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }
    assert files, "no package files found"
    return files


def _source_version() -> str:
    """``__version__`` as written in ``src/pricu/__init__.py`` (no import)."""
    tree = ast.parse((PKG / "__init__.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, str)
            return value
    raise AssertionError("no __version__ assignment in src/pricu/__init__.py")


def test_wheel_ships_exactly_the_package(tmp_path: Path) -> None:
    # Build from a copy so the source tree gets no build/ or *.egg-info. Call the
    # setuptools PEP 517 backend directly: no network, no `wheel` package needed
    # (setuptools >= 70.1, pinned in the dev extra), so the test cannot skip.
    proj = tmp_path / "proj"
    proj.mkdir()
    shutil.copy2(ROOT / "pyproject.toml", proj)
    shutil.copy2(ROOT / "README.md", proj)
    shutil.copytree(PKG, proj / "src" / "pricu", ignore=shutil.ignore_patterns(*_IGNORE))
    out = tmp_path / "dist"
    out.mkdir()
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, setuptools.build_meta as b; print(b.build_wheel(sys.argv[1]))",
            str(out),
        ],
        cwd=proj,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    (wheel,) = out.glob("pricu-*.whl")
    with zipfile.ZipFile(wheel) as zf:
        shipped = {n for n in zf.namelist() if not n.startswith("pricu-") and not n.endswith("/")}
        (entry_points,) = [n for n in zf.namelist() if n.endswith(".dist-info/entry_points.txt")]
        console = zf.read(entry_points).decode()
        (metadata,) = [n for n in zf.namelist() if n.endswith(".dist-info/METADATA")]
        meta_lines = zf.read(metadata).decode().splitlines()
    assert "[console_scripts]" in console and "pricu = pricu.__main__:main" in console
    # One version source: the wheel's metadata comes from pricu.__version__.
    assert f"Version: {_source_version()}" in meta_lines
    assert wheel.name.startswith(f"pricu-{_source_version()}-")
    # PEP 561 marker, so type checkers use pricu's inline annotations.
    assert "pricu/py.typed" in shipped
    expected = _package_files()
    missing, extra = sorted(expected - shipped), sorted(shipped - expected)
    assert not missing, f"{len(missing)} file(s) missing from the wheel: {missing[:10]}"
    assert not extra, f"{len(extra)} unexpected file(s) in the wheel: {extra[:10]}"
