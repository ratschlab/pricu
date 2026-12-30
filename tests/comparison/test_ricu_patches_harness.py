"""Release harness: in-memory CRAN ricu 0.6.3 bug patches for R reference generation.

The patches live in ``r_scripts/ricu_patches.R`` and the generated wrappers in
``r_scripts/source_overrides/<src>.R``. These tests check the Python wiring without R.
The R self-test (``r_scripts/test_ricu_patches.R``) runs only with the ``comparison``
marker because it needs the ``pricu-cran063`` conda env.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from pricu.data.callbacks.concept_callbacks import sofa
from tests.comparison import r_commands
from tests.comparison.proc_utils import run_process_tree

R_SCRIPTS = Path(__file__).parent / "r_scripts"
PATCH_FILE = R_SCRIPTS / "ricu_patches.R"
# Match the wrappers' SCOPED_PATCH_FILES. Each wrapper loads only its source's
# scoped patch files and pins them by MD5.
SCOPED = {
    "dict_replace": R_SCRIPTS / "ricu_patch_definitions.R",
    "sofa_resp": R_SCRIPTS / "ricu_patch_definitions.R",
    "sofa_cardio": R_SCRIPTS / "ricu_patch_definitions.R",
    "rec_cncpt_init": R_SCRIPTS / "ricu_patch_definitions.R",
    "rec_cncpt_load": R_SCRIPTS / "ricu_patch_definitions.R",
    "vaso60": R_SCRIPTS / "ricu_patch_definitions.R",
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
# The last six give the reference pricu's own definitions of some concepts.
_ALL = (
    "merge_ranges",
    "fill_gaps",
    "urine24",
    "vaso_ind",
    "norepi_equiv",
    "dict_replace",
    "sofa_resp",
    "sofa_cardio",
    "rec_cncpt_init",
    "rec_cncpt_load",
    "vaso60",
)
# Only the sources with rates that have no stop time reach these.
_INTERVALS = ("trunc_time", "create_intervals")
PATCHED = {
    "mimic": (*_INTERVALS, *_ALL),
    "mimic_demo": (*_INTERVALS, *_ALL),
    # mg_eicu: CRAN's eicu and eicu_demo mg items divide mEq/L by 1.215 (ricu #81).
    # The release dictionary multiplies, and the patch makes the reference multiply too.
    "eicu": (*_INTERVALS, *_ALL, "mg_eicu"),
    "eicu_demo": (*_INTERVALS, *_ALL, "mg_eicu"),
    "hirid": (*_INTERVALS, *_ALL),
    "aumc": ("aumc_origin", *_ALL),
    "miiv": _ALL,
    "miiv_demo": _ALL,
    # Match pricu's SICdb rules for column names, FieldID, partitions and rawdata
    # exclusion (sic_cfg, sic_dict, sic_import), qsofa without gcs (qsofa_empty),
    # and time origins, stay windows and infusion durations (sic_win, sic_origin, sic_dur).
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

# When the dictionary extends ricu 0.6.3, all sources get "ext", which adds
# those concepts' callbacks and classes through ricu_patch_ext.R.
EXT_FILE = R_SCRIPTS / "ricu_patch_ext.R"
if EXT_FILE.exists():
    SCOPED["ext"] = EXT_FILE
    PATCHED = {src: (*p, "ext") for src, p in PATCHED.items()}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_assumed_weights_match_pricu() -> None:
    text = EXT_FILE.read_text()
    by_sex = ", ".join(f"{sex} = {kg:g}" for sex, kg in sofa.ASSUMED_WEIGHT.items())
    assert f"assumed <- c({by_sex})\n" in text
    assert f"assumed_unknown_sex <- {sofa.ASSUMED_WEIGHT_UNKNOWN_SEX:g}\n" in text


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


def test_no_unit_for_derived_concepts() -> None:
    # ricu passes the unit on to the parts and stops at a list of spellings.
    ext = json.loads((R_SCRIPTS / "ricu_ext_config" / "concept-dict.json").read_text())
    assert not [name for name, cfg in ext.items() if "concepts" in cfg and "unit" in cfg]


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
    # Terminate the entire conda/R process tree on timeout to prevent orphaned R processes.
    r = run_process_tree(
        [conda_bin, "run", "-n", env, "Rscript", str(R_SCRIPTS / "test_ricu_patches.R")],
        timeout=600,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "checks passed" in r.stdout
    assert "sic self-test (test_ricu_patches_sic.R, own process) passed" in r.stdout
