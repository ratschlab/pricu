#!/usr/bin/env python3
"""Write a ``miiv_demo`` source for CRAN ricu 0.6.3, which has none.

ricu reads additional configuration from the directories in ``RICU_CONFIG_PATH``.
This script writes such a directory, built the way ricu ships its own
``mimic_demo`` (class prefix ``[demo, full]``, unpartitioned tables, items copied
from the full source):

- ``data-sources.json``: ricu's ``miiv`` entry renamed ``miiv_demo``, with class
  prefix ``["miiv_demo", "miiv"]`` (so every ``miiv`` S3 method applies), the
  demo's URL and row counts, no table partitioning, and the demo files' spelling of
  the column names that differ from the full dataset only in case. Partitioning
  only changes ricu's on-disk layout, and ricu's partitioned import fails on a
  partition without rows, which a small demo can have.
- ``concept-dict.json``: for every ricu concept with a ``miiv`` source, a
  ``miiv_demo`` source identical to it; ricu merges these into its dictionary.

The demo specifics (URL, row counts, column spelling) come from pricu's own
``miiv_demo`` configuration, which is ricu's ``miiv`` plus the same specifics, so R
and pricu then load ``miiv_demo`` from the same files and the comparison harness
treats it like any other source.

Usage::

    python tests/comparison/make_miivdemo_ricu_config.py <out_dir>
    RICU_CONFIG_PATH=<out_dir> PRICU_TEST_DATA=... pytest ... -k miiv_demo

``--ricu-config`` defaults to the configuration of the ricu installed in the conda
environment ``$PRICU_RICU_ENV`` (default ``pricu-cran063``), ``--pricu-config`` to
the ``miiv_demo`` configuration of the installed pricu.
"""

from __future__ import annotations

import argparse
import copy
import importlib.resources
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_RICU_CONFIG_R = 'cat(system.file("extdata", "config", package = "ricu"))'


def ricu_config_dir(env_name: str) -> Path:
    """The ``extdata/config`` directory of the ricu installed in conda env *env_name*."""
    conda = shutil.which("mamba") or shutil.which("conda")
    if conda is None:
        raise SystemExit("neither mamba nor conda found on PATH; pass --ricu-config")
    res = subprocess.run(
        [conda, "run", "-n", env_name, "Rscript", "-e", _RICU_CONFIG_R],
        capture_output=True,
        text=True,
        check=False,
    )
    path = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
    if res.returncode != 0 or not path:
        raise SystemExit(
            f"could not locate ricu's config in conda env {env_name!r}; pass --ricu-config"
        )
    return Path(path)


def pricu_miiv_demo_config() -> Path:
    """pricu's own ``miiv_demo`` data-source configuration."""
    ref = importlib.resources.files("pricu.config") / "data_sources" / "miiv_demo.json"
    return Path(str(ref))


def build(
    ricu_sources: list[dict[str, Any]],
    ricu_dict: dict[str, Any],
    pricu_demo: dict[str, Any] | list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """The ``miiv_demo`` data source, the dictionary additions and change notes."""
    miiv = next(s for s in ricu_sources if s["name"] == "miiv")
    pdemo = pricu_demo[0] if isinstance(pricu_demo, list) else pricu_demo

    demo = copy.deepcopy(miiv)
    demo["name"] = "miiv_demo"
    demo["class_prefix"] = ["miiv_demo", "miiv"]
    demo["url"] = pdemo["url"]
    notes: list[str] = []
    for tbl, cfg in demo["tables"].items():
        if cfg.pop("partitioning", None) is not None:
            notes.append(f"{tbl}: unpartitioned")
        pcfg = pdemo["tables"][tbl]
        if "num_rows" in cfg and pcfg.get("num_rows") is not None:
            cfg["num_rows"] = pcfg["num_rows"]
        # A column whose name differs only in case in the demo files: take the key
        # and raw name of pricu's miiv_demo configuration.
        pcols = pcfg.get("cols", {})
        by_lower = {k.lower(): k for k in pcols}
        cols = cfg.get("cols", {})
        for col in list(cols):
            pkey = by_lower.get(col.lower())
            if col not in pcols and pkey is not None:
                spec = cols.pop(col)
                spec["name"] = pcols[pkey].get("name", pkey)
                cols[pkey] = spec
                notes.append(f"{tbl}.{col} -> {pkey} (raw {spec['name']!r})")

    extra = {
        name: {"sources": {"miiv_demo": entry["sources"]["miiv"]}}
        for name, entry in ricu_dict.items()
        if "miiv" in entry.get("sources", {})
    }
    return [demo], extra, notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out_dir", type=Path, help="directory to write (use as RICU_CONFIG_PATH)")
    ap.add_argument(
        "--ricu-config",
        type=Path,
        help="ricu's extdata/config directory (default: from the ricu conda environment)",
    )
    ap.add_argument(
        "--pricu-config",
        type=Path,
        help="pricu's miiv_demo.json (default: from the installed pricu)",
    )
    args = ap.parse_args(argv)

    ricu_dir = args.ricu_config or ricu_config_dir(
        os.environ.get("PRICU_RICU_ENV", "pricu-cran063")
    )
    pricu_cfg = args.pricu_config or pricu_miiv_demo_config()
    sources, extra, notes = build(
        json.loads((ricu_dir / "data-sources.json").read_text()),
        json.loads((ricu_dir / "concept-dict.json").read_text()),
        json.loads(pricu_cfg.read_text()),
    )

    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "data-sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    (out / "concept-dict.json").write_text(json.dumps(extra, indent=2) + "\n")
    print(f"miiv_demo source -> {out}; {len(extra)} concepts get a miiv_demo source")
    for n in notes:
        print("  " + n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
