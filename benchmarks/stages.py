"""Benchmark stages; ``run`` executes one stage and is the process ``run.py`` measures.

    stages.py run WORKLOAD --source S --data-dir D [--n-workers N]
    stages.py link-raw --source S --raw-dir R --scratch-dir X
    stages.py count DIR

``run`` prints one JSON line with the row and column counts of the result and
the inner timings. On failure the line holds only the exception class and the
function that raised it, never the message, which can echo data values
(``PRICU_BENCH_TRACEBACK=1`` also prints the traceback). ``link-raw`` and
``count`` run outside the measured process: the first prepares a scratch
directory for the ``import`` stage, the second counts what it wrote.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path
from typing import Any

WORKLOADS = Path(__file__).with_name("workloads.json")


def load_workloads(path: Path = WORKLOADS) -> dict[str, dict[str, Any]]:
    workloads: dict[str, dict[str, Any]] = json.loads(path.read_text())["workloads"]
    return workloads


def parquet_stats(src_dir: Path) -> dict[str, int]:
    """Tables, rows and columns of the Parquet files in *src_dir*, from their footers.

    Symlinked entries (the raw inputs) are skipped.
    """
    import pyarrow.parquet as pq

    tables = rows = cols = 0
    for entry in sorted(src_dir.iterdir()):
        if entry.is_symlink() or entry.name.startswith("."):
            continue
        if entry.suffix == ".parquet":
            files = [entry]
        elif entry.is_dir():
            files = sorted(entry.glob("*.parquet"))
        else:
            continue
        metas = [pq.read_metadata(f) for f in files]
        if metas:
            tables += 1
            cols += metas[0].num_columns
            rows += sum(m.num_rows for m in metas)
    return {"tables": tables, "rows": rows, "cols": cols}


def import_outputs(source: str) -> set[str]:
    """Names pricu's importer writes into a source directory."""
    from pricu.config.loader import load_src_cfg

    names = set(load_src_cfg(source).tables)
    return names | {f"{n}.parquet" for n in names}


def link_raw(source: str, raw_dir: Path, scratch_dir: Path) -> int:
    """Symlink ``raw_dir/source/*`` into ``scratch_dir/source``, without import outputs."""
    skip = import_outputs(source)
    src, dst = raw_dir / source, scratch_dir / source
    if not src.is_dir():
        raise SystemExit(f"no raw directory for {source} under --raw-dir")
    dst.mkdir(parents=True, exist_ok=False)
    n = 0
    for item in src.iterdir():
        if item.name in skip or item.name.startswith(".pricu_"):
            continue
        (dst / item.name).symlink_to(item.resolve())
        n += 1
    return n


def run_stage(
    workload: str, wl: dict[str, Any], source: str, data_dir: Path, n_workers: int
) -> dict[str, Any]:
    t_pkg = time.perf_counter()
    import polars as pl

    import pricu

    out: dict[str, Any] = {"workload": workload, "polars_threads": pl.thread_pool_size()}
    t_attach = time.perf_counter()
    out["import_pkg_s"] = round(t_attach - t_pkg, 4)
    stage = wl["stage"]
    if stage == "import":
        pricu.import_src(source, data_dir=data_dir, verbose=False)
        t_work, t_end = t_attach, time.perf_counter()
    else:
        env = pricu.attach_src(source, data_dir=data_dir)
        t_work = time.perf_counter()
        interval = timedelta(hours=wl["interval_h"])
        if stage == "load":
            tbl = pricu.load_concepts(wl["concepts"], env, interval=interval, n_workers=n_workers)
            assert not isinstance(tbl, dict)
            out["rows"], out["cols"] = tbl.shape
        elif stage == "grid":
            dyn, sta = pricu.extract_ts(
                wl["concepts"],
                env,
                interval=interval,
                clip=wl.get("clip", False),
                static=wl.get("static"),
                n_workers=n_workers,
            )
            out["rows"], out["cols"] = dyn.shape
            out["static_rows"], out["static_cols"] = sta.shape
        else:
            raise ValueError(f"unknown stage {stage!r}")
        t_end = time.perf_counter()
    out["attach_s"] = round(t_work - t_attach, 4)
    out["work_s"] = round(t_end - t_work, 4)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("workload")
    r.add_argument("--source", required=True)
    r.add_argument("--data-dir", type=Path, required=True)
    r.add_argument("--n-workers", type=int, default=1)
    r.add_argument("--workloads-file", type=Path, default=WORKLOADS)
    lr = sub.add_parser("link-raw")
    lr.add_argument("--source", required=True)
    lr.add_argument("--raw-dir", type=Path, required=True)
    lr.add_argument("--scratch-dir", type=Path, required=True)
    sub.add_parser("count").add_argument("dir", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "count":
        print(json.dumps(parquet_stats(args.dir)))
        return 0

    if args.cmd == "link-raw":
        print(json.dumps({"linked": link_raw(args.source, args.raw_dir, args.scratch_dir)}))
        return 0
    wl = load_workloads(args.workloads_file)[args.workload]
    try:
        out = run_stage(args.workload, wl, args.source, args.data_dir, args.n_workers)
    except Exception as exc:
        if os.environ.get("PRICU_BENCH_TRACEBACK") == "1":
            traceback.print_exc()
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        where = f"{Path(frame.filename).name}:{frame.name}"
        print(json.dumps({"workload": args.workload, "error": type(exc).__name__, "where": where}))
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
