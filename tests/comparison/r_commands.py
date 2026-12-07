"""Build R reference-generation commands, honouring per-source overrides.

A source may ship ``r_scripts/source_overrides/<source>.R``: a wrapper that
prepares source-specific input for ricu and then runs the regular target
script (``generate_reference.R``, ``generate_grid_reference.R``, ...) with the
same arguments. Supporting files of an override are named
``<source>_*.R``. Overrides (and only they) enter that source's reference cache
key, so adding or changing one regenerates the references of that source only.

Plain module (no pytest imports) so ``generate_all_refs.py`` can use it too.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

OVERRIDES_DIR = Path(__file__).parent / "r_scripts" / "source_overrides"


def override_files(source_name: str) -> list[Path]:
    """The override wrapper of *source_name* and its supporting files (sorted).

    Release: the overrides apply the in-memory CRAN ricu bug patches
    (r_scripts/ricu_patches.R). ``PRICU_RICU_PATCHES=0`` disables them, which
    also restores the stock reference cache hash.
    """
    if os.environ.get("PRICU_RICU_PATCHES", "1") == "0":
        return []
    if not (OVERRIDES_DIR / f"{source_name}.R").exists():
        return []
    return sorted([OVERRIDES_DIR / f"{source_name}.R", *OVERRIDES_DIR.glob(f"{source_name}_*.R")])


def override_hash(source_name: str) -> str:
    """Digest of the source's override files; empty string if it has none."""
    files = override_files(source_name)
    if not files:
        return ""
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def rscript_command(
    conda_bin: str, env_name: str, script: Path, source_name: str, args: list[str]
) -> list[str]:
    """``conda run ... Rscript [<override>] <script> <args>`` for *source_name*."""
    wrapper = OVERRIDES_DIR / f"{source_name}.R"
    prefix = [str(wrapper)] if override_files(source_name) else []
    return [conda_bin, "run", "-n", env_name, "Rscript", *prefix, str(script), *args]
