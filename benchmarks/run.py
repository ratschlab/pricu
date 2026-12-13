"""Run the benchmark matrix (source x workload x threads x n_workers x repeat).

    python benchmarks/run.py --id machine-a --data-dir "$DEMO_DATA_DIR"
    python benchmarks/run.py --id machine-b --sources miiv eicu --threads 1 8 \\
        --data-dir "$DATA_DIR" --raw-dir "$RAW_DIR" --scratch-dir "$SCRATCH_DIR"

Update one JSON result file after each run. See benchmarks/README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import machine  # noqa: E402
from compare import summarize  # noqa: E402
from measure import measure  # noqa: E402
from stages import WORKLOADS, load_workloads  # noqa: E402

SCHEMA = 1
STAGES = Path(__file__).resolve().with_name("stages.py")
DEMOS = ["mimic_demo", "eicu_demo", "miiv_demo"]
TIMEOUT_H = {"import": 12, "load": 4, "grid": 8}


def warm(paths: list[Path]) -> None:
    """Read each file once so the page cache holds it."""
    buf = bytearray(8 << 20)
    for p in paths:
        with open(p, "rb", buffering=0) as f:
            while f.readinto(buf):
                pass


def _files(root: Path, suffix: str | None = None) -> list[Path]:
    return [
        p for p in sorted(root.rglob("*")) if p.is_file() and (suffix is None or p.suffix == suffix)
    ]


def ensure_demo(python: str, source: str, data_dir: Path) -> None:
    """Download and import a demo into *data_dir* unless it holds imported tables."""
    if any((data_dir / source).rglob("*.parquet")):  # version folders below the source
        return
    print(f"downloading and importing {source}", file=sys.stderr)
    code = (
        "import sys, pricu; s, d = sys.argv[1:]; "
        "pricu.download_src(s, data_dir=d); pricu.import_src(s, data_dir=d)"
    )
    subprocess.run([python, "-c", code, source, str(data_dir)], check=True)


def write(path: Path, res: dict[str, Any]) -> None:
    res["summary"] = summarize(res["runs"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1) + "\n")
    tmp.replace(path)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--id", required=True, help="machine label stored in the result (no host name)")
    ap.add_argument("--sources", nargs="+", default=DEMOS)
    ap.add_argument("--workloads", nargs="+", help="default: all (import only with --raw-dir)")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 8], help="POLARS_MAX_THREADS")
    ap.add_argument("--n-workers", nargs="+", type=int, default=[1])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--data-dir", type=Path, help="imported sources (default $PRICU_DATA_PATH)")
    ap.add_argument(
        "--raw-dir",
        type=Path,
        help="raw files, one folder per source and version (<dir>/<source>/v<version>/)",
    )
    ap.add_argument("--scratch-dir", type=Path, help="for the import workload (default: temp dir)")
    ap.add_argument(
        "--keep-import", action="store_true", help="keep the last repeat's import of each cell"
    )
    ap.add_argument("--python", default=sys.executable, help="interpreter with pricu installed")
    ap.add_argument("--timeout-h", type=float, help=f"per run (default per stage: {TIMEOUT_H})")
    ap.add_argument("--mem-limit-gb", type=float, help="kill a run above this RSS (needs psutil)")
    ap.add_argument("--no-warm", action="store_true", help="do not pre-read input files")
    ap.add_argument("--source-version", nargs="+", default=[], metavar="SRC=VER")
    ap.add_argument("--workloads-file", type=Path, default=WORKLOADS)
    ap.add_argument("--out", type=Path, help="default: bench_<id>_<UTC time>.json")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    all_wl = load_workloads(args.workloads_file)
    names = args.workloads or [w for w in all_wl if w != "import" or args.raw_dir]
    unknown = sorted(set(names) - set(all_wl))
    if unknown:
        raise SystemExit(f"unknown workloads: {unknown}")
    needs_import = any(all_wl[w]["stage"] == "import" for w in names)
    if needs_import and not args.raw_dir:
        raise SystemExit("the import workload needs --raw-dir")
    if args.keep_import and not args.scratch_dir:
        raise SystemExit("--keep-import needs --scratch-dir")
    env_dir = os.environ.get("PRICU_DATA_PATH")
    data_dir = args.data_dir or (Path(env_dir) if env_dir else None)
    if data_dir is None and any(all_wl[w]["stage"] != "import" for w in names):
        raise SystemExit("set --data-dir or PRICU_DATA_PATH")
    versions = dict(v.split("=", 1) for v in args.source_version)

    tmp_scratch = None
    scratch = args.scratch_dir
    if needs_import and scratch is None:
        scratch = Path(tmp_scratch := tempfile.mkdtemp(prefix="pricu_bench_"))
    dirs = {"data": data_dir, "raw": args.raw_dir if needs_import else None, "scratch": scratch}
    store = {role: machine.storage(d) for role, d in dirs.items() if d is not None}
    for role, info in store.items():
        machine.check_storage(role, info)

    for src in args.sources:
        if data_dir is not None and src in DEMOS:
            ensure_demo(args.python, src, data_dir)

    sw = machine.software(args.python)
    hw = machine.hardware()
    timeouts = {st: (args.timeout_h if args.timeout_h else h) * 3600 for st, h in TIMEOUT_H.items()}
    mem_limit = int(args.mem_limit_gb * 1e9) if args.mem_limit_gb else None
    start = machine.load_snapshot()
    res: dict[str, Any] = {
        "schema": SCHEMA,
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pricu": sw["pricu"],
        "deps": sw["deps"],
        "machine": {
            "id": args.id,
            "hardware": hw,
            "os": machine.os_info(),
            "storage": store,
            "load": {"start": start, "end": None},
            "noisy": machine.is_noisy(start, None),
        },
        "settings": {
            "threads": args.threads,
            "n_workers": args.n_workers,
            "repeats": args.repeats,
            "page_cache": "as_found" if args.no_warm else "warm",
            "timeouts_s": timeouts,
            "mem_limit_bytes": mem_limit,
            **machine.speed_settings(),
        },
        "workloads": {w: all_wl[w] for w in names},
        "runs": [],
    }
    out = args.out or Path(f"bench_{args.id}_{res['created'].replace(':', '')}.json")

    def one(
        src: str, wl: str, stage: str, threads: int, n_workers: int, rep: int
    ) -> dict[str, Any]:
        env = {**os.environ, "POLARS_MAX_THREADS": str(threads)}
        cmd = [args.python, str(STAGES), "run", wl, "--source", src]
        cmd += ["--n-workers", str(n_workers), "--workloads-file", str(args.workloads_file)]
        import_dir = folder = None
        before = machine.load_snapshot()
        try:
            if stage == "import":
                assert scratch is not None
                import_dir = Path(tempfile.mkdtemp(prefix=f"{src}_", dir=scratch))
                link = [args.python, str(STAGES), "link-raw", "--source", src]
                link += ["--raw-dir", str(args.raw_dir), "--scratch-dir", str(import_dir)]
                linked = subprocess.run(link, check=True, capture_output=True, text=True)
                folder = Path(json.loads(linked.stdout)["folder"])
            cmd += ["--data-dir", str(import_dir or data_dir)]
            m = measure(cmd, env=env, timeout=timeouts[stage], mem_limit_bytes=mem_limit)
            if folder is not None and m["status"] == "ok":
                count = [args.python, str(STAGES), "count", str(folder)]
                counted = subprocess.run(count, check=True, capture_output=True, text=True)
                m["result"] = {**(m["result"] or {}), **json.loads(counted.stdout)}
        finally:
            if import_dir and not (args.keep_import and rep == args.repeats - 1):
                shutil.rmtree(import_dir, ignore_errors=True)
        result = m.pop("result") or {}
        run: dict[str, Any] = {
            "source": src,
            "source_version": versions.get(src),
            "stage": stage,
            "workload": wl,
            "threads": threads,
            "n_workers": n_workers,
            "repeat": rep,
            **m,
            "rows": result.pop("rows", None),
            "cols": result.pop("cols", None),
            "detail": result,
            "load_before": {
                k: before[k] for k in ("busy_cpus", "usable_cpus", "mem_available_bytes", "loadavg")
            },
        }
        run["noisy"] = machine.is_noisy(before, run["peak_rss_bytes"])
        if result.get("polars_threads") not in (None, threads):
            warnings.warn(f"{wl}: polars used {result['polars_threads']} threads", stacklevel=1)
        return run

    try:
        for src in args.sources:
            warmed: set[str] = set()
            for wl in names:
                stage = all_wl[wl]["stage"]
                inputs = "raw" if stage == "import" else "data"
                if not args.no_warm and inputs not in warmed:
                    if inputs == "raw":
                        warm(_files(args.raw_dir / src))
                    else:
                        warm(_files(data_dir / src, ".parquet"))
                    warmed.add(inputs)
                for threads in args.threads:
                    for nw in [1] if stage == "import" else args.n_workers:
                        for rep in range(args.repeats):
                            run = one(src, wl, stage, threads, nw, rep)
                            res["runs"].append(run)
                            write(out, res)
                            print(_progress(run), file=sys.stderr, flush=True)
    finally:
        res["machine"]["load"]["end"] = machine.load_snapshot()
        res["machine"]["noisy"] = res["machine"]["noisy"] or any(r["noisy"] for r in res["runs"])
        write(out, res)
        if tmp_scratch:
            shutil.rmtree(tmp_scratch, ignore_errors=True)
    print(out)


def _progress(run: dict[str, Any]) -> str:
    gb = (run["peak_rss_bytes"] or 0) / 1e9
    return (
        f"{run['source']} {run['workload']} t{run['threads']} w{run['n_workers']} "
        f"#{run['repeat']}: {run['status']} {run['wall_s']:.2f} s {gb:.2f} GB"
        + (" noisy" if run["noisy"] else "")
    )


if __name__ == "__main__":
    main()
