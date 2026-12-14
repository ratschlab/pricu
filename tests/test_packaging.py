"""Exercise the built wheel to catch packaging errors an editable install can hide.

Build from a copy and check that the wheel contains exactly the files under
``src/pricu``, including ``py.typed``, and uses ``pricu.__version__``. From
the unpacked wheel, resolve bundled versions and use the public entry points
to import and attach a synthetic versioned source.
"""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

import pytest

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


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Build from a copy to keep build artifacts out of the source tree.
    # The dev extra supplies setuptools >= 70.1, so its PEP 517 backend can
    # build the wheel directly without network access or the wheel package.
    # The test therefore never needs to skip.
    tmp_path: Path = tmp_path_factory.mktemp("wheel")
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
    wheels = sorted(out.glob("pricu-*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


def test_wheel_ships_exactly_the_package(wheel: Path) -> None:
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


# Runs in a fresh interpreter on the unpacked wheel; argv: wheel dir, data dir.
_SMOKE = """
import pathlib, sys
import pricu
assert pricu.__file__.startswith(sys.argv[1]), pricu.__file__
assert pricu.list_src_versions("miiv") == ["2.2", "3.1"]
assert pricu.config.load_src_cfg("miiv@2.2").url.endswith("/2.2")
cfg = pricu.config.SourceConfig.model_validate({
    "name": "toy",
    "version": "1.0",
    "id_cfg": {"patient": {"id": "pid", "position": 1}},
    "tables": {"pat": {"files": "pat.csv", "num_rows": 2,
                       "cols": {"pid": {"name": "PID", "spec": "col_integer"}}}},
})
root = pathlib.Path(sys.argv[2])
folder = root / "toy" / "v1_0"
folder.mkdir(parents=True)
(folder / "pat.csv").write_text("PID\\n1\\n2\\n")
assert pricu.mark_src_dir(cfg, root) == folder
pricu.import_src(cfg, data_dir=root, verbose=False)
env = pricu.attach_src(cfg, data_dir=root)
assert env["pat"].lazy().collect()["pid"].to_list() == [1, 2]
assert pricu.check_src_fingerprint(cfg, root).ok
print("ok")
"""


def test_wheel_imports_and_attaches_a_versioned_source(wheel: Path, tmp_path: Path) -> None:
    unpacked = tmp_path / "site"
    with zipfile.ZipFile(wheel) as zf:
        zf.extractall(unpacked)
    # -S: no site processing, so the editable install of the source tree stays
    # out; the dependencies come from this interpreter's site-packages.
    deps = sorted({sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]})
    code = f"import sys; sys.path[:0] = [sys.argv[1]]; sys.path += {deps!r}\n" + _SMOKE
    r = subprocess.run(
        [sys.executable, "-S", "-c", code, str(unpacked), str(tmp_path / "data")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]
