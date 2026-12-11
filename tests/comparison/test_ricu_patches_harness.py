"""Release harness: in-memory CRAN ricu 0.6.3 bug patches for R reference generation.

The R side lives in
``r_scripts/ricu_patches.R`` (the patches) and ``r_scripts/source_overrides/<src>.R``
(generated wrappers). These tests check the Python wiring without R; the R self-test
(``r_scripts/test_ricu_patches.R``) runs only with the ``comparison`` marker because
it needs the ``pricu-cran063`` conda env.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from tests.comparison import r_commands
from tests.comparison.proc_utils import run_process_tree

R_SCRIPTS = Path(__file__).parent / "r_scripts"
PATCH_FILE = R_SCRIPTS / "ricu_patches.R"
# Source-scoped patches: own file, sourced (md5-pinned) only by the wrappers of the
# sources that use them. Must match the wrappers' SCOPED_PATCH_FILES.
SCOPED = {
    "vaso_ind": R_SCRIPTS / "ricu_patch_vaso_ind.R",
    "mg_eicu": R_SCRIPTS / "ricu_patch_mg_eicu.R",
    "sic_cfg": R_SCRIPTS / "ricu_patch_sic.R",
    "sic_dict": R_SCRIPTS / "ricu_patch_sic.R",
    "sic_import": R_SCRIPTS / "ricu_patch_sic.R",
    "qsofa_empty": R_SCRIPTS / "ricu_patch_sic.R",
    "sic_win": R_SCRIPTS / "ricu_patch_sic_windows.R",
    "sic_origin": R_SCRIPTS / "ricu_patch_sic_windows.R",
    "sic_dur": R_SCRIPTS / "ricu_patch_sic_windows.R",
}

# Must match the patch sets in the generated wrappers.
_ALL = ("merge_ranges", "fill_gaps", "urine24")
PATCHED = {
    "mimic": ("trunc_time", *_ALL),
    "mimic_demo": ("trunc_time", *_ALL),
    # mg_eicu: CRAN's eicu/eicu_demo mg items divide mEq/L by 1.215 (ricu #81);
    # the release dictionary multiplies, and so does the reference there.
    "eicu": ("trunc_time", *_ALL, "mg_eicu"),
    "eicu_demo": ("trunc_time", *_ALL, "mg_eicu"),
    # vaso_ind only where a *_dur sub-concept is unmapped (hirid: no dopa_dur);
    # on the other sources (all four mapped) it would be a no-op.
    "hirid": ("trunc_time", *_ALL, "vaso_ind"),
    "aumc": ("aumc_origin", *_ALL),
    "miiv": _ALL,
    "miiv_demo": _ALL,
    # sic: column names, FieldID, partitions, rawdata not imported (sic_cfg,
    # sic_dict, sic_import), qsofa without gcs (qsofa_empty), and the SICdb time
    # frame and infusion durations (sic_win, sic_origin, sic_dur); pricu applies
    # the same rules.
    "sic": (
        *_ALL,
        "sic_cfg",
        "sic_dict",
        "sic_import",
        "qsofa_empty",
        "sic_win",
        "sic_origin",
        "sic_dur",
    ),
}
UNPATCHED: tuple[str, ...] = ()

# Extension concepts: when the release ships concepts beyond ricu 0.6.3's dictionary, every
# source also gets "ext" (ricu_patch_ext.R adds their callbacks and classes, nothing else).
EXT_FILE = R_SCRIPTS / "ricu_patch_ext.R"
if EXT_FILE.exists():
    SCOPED["ext"] = EXT_FILE
    PATCHED = {src: (*p, "ext") for src, p in PATCHED.items()}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_wrappers_installed_and_pinned_to_patch_file() -> None:
    md5 = _md5(PATCH_FILE)
    for src, patches in PATCHED.items():
        text = (r_commands.OVERRIDES_DIR / f"{src}.R").read_text()
        assert f'PATCHES_MD5 <- "{md5}"' in text, src
        assert "PATCHES <- c({})".format(", ".join(f'"{p}"' for p in patches)) in text, src
        for path in set(SCOPED.values()):
            pinned = f'"{path.name}" = "{_md5(path)}"' in text
            used = any(SCOPED[p] == path for p in patches if p in SCOPED)
            assert pinned == used, (src, path.name)
        if not any(p in SCOPED for p in patches):
            assert "SCOPED_PATCH_FILES" not in text, src
    for src in UNPATCHED:
        assert not (r_commands.OVERRIDES_DIR / f"{src}.R").exists(), src


def test_override_hash_only_for_patched_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRICU_RICU_PATCHES", raising=False)
    for src in PATCHED:
        assert r_commands.override_hash(src), src
    for src in UNPATCHED:
        assert r_commands.override_hash(src) == "", src
    # Distinct patch sets / sources give distinct cache keys.
    assert len({r_commands.override_hash(s) for s in PATCHED}) == len(PATCHED)


def test_scoped_patches_not_in_shared_registry() -> None:
    # A scoped patch defined in ricu_patches.R would change every source's cache key.
    shared = PATCH_FILE.read_text()
    for name, path in SCOPED.items():
        assert path.exists(), path
        if name == "ext":  # additions only, applied by its own machinery
            assert "pricu_ricu_ext_functions <- " in path.read_text()
            assert "\n  ext = list(" not in shared
            continue
        assert f"pricu_ricu_patches${name} <- list(" in path.read_text(), name
        assert f"\n  {name} = list(" not in shared, name


def test_rscript_command_prefixes_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRICU_RICU_PATCHES", raising=False)
    cmd = r_commands.rscript_command("conda", "env", Path("gen.R"), "hirid", ["a"])
    assert cmd[5] == str(r_commands.OVERRIDES_DIR / "hirid.R")
    assert cmd[6:] == ["gen.R", "a"]
    cmd = r_commands.rscript_command("conda", "env", Path("gen.R"), "miiv", ["a"])
    assert cmd[5] == str(r_commands.OVERRIDES_DIR / "miiv.R")


def test_toggle_off_restores_stock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRICU_RICU_PATCHES", "0")
    for src in PATCHED:
        assert r_commands.override_hash(src) == "", src
        cmd = r_commands.rscript_command("conda", "env", Path("gen.R"), src, ["a"])
        assert cmd[5:] == ["gen.R", "a"], src


@pytest.mark.comparison
def test_r_selftest(conda_bin: str) -> None:
    env = os.environ.get("PRICU_RICU_ENV", "pricu-cran063")
    # run_process_tree: kills the whole conda/R tree on timeout, no orphaned R.
    r = run_process_tree(
        [conda_bin, "run", "-n", env, "Rscript", str(R_SCRIPTS / "test_ricu_patches.R")],
        timeout=600,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "checks passed" in r.stdout
    assert "sic self-test (test_ricu_patches_sic.R, own process) passed" in r.stdout
