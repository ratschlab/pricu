"""Benchmark the vectorised ``ts_utils`` / callback rewrites against their old loops.

Compares the production (vectorised) implementation with the frozen per-row /
per-patient Python-loop oracle that the unit tests use as ground truth
(``tests/core/test_ts_utils.py``, ``tests/data/test_urine24.py``), on synthetic
data at several scales. Everything is generated in-process from a deterministic
hash, so results are reproducible and no clinical data is touched.

Each (case, implementation, scale) cell runs in a fresh subprocess so that peak
RSS is per-cell. The reported time is the median of ``--repeats`` runs of the
function itself (data generation excluded); the first run counts, so JIT-free
Polars warm-up costs are included.

Usage (from the repository root, with the dev dependencies installed)::

    python scripts/bench_vectorised_ts.py                       # all cases, 1k/10k/100k
    python scripts/bench_vectorised_ts.py --cases slide_locf --scales 1000 10000
    python scripts/bench_vectorised_ts.py --old-max 1000        # run the slow loops only up to 1k

The old loops are O(rows) Python; ``--old-max`` (default 10000 patients) skips
them at larger scales, where only the new implementation is timed, and
``--old-repeats`` (default 3) limits how often they are repeated.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # makes the frozen oracles in tests/ importable

H_US = 3_600_000_000


def _hash(i: pl.Expr, salt: int) -> pl.Expr:
    """Cheap deterministic pseudo-random integer in [0, 2**31 - 1) per row index."""
    return (i * 2654435761 + salt * 40503 + 12345) % 2147483647


# ---------------------------------------------------------------------------
# Case: slide(locf) -- gcs-shaped (4 sparse columns, 6 h validity window)
# ---------------------------------------------------------------------------

ROWS_PER_PATIENT_LOCF = 60


def _make_locf(n_patients: int) -> Any:
    from pricu.core.tables import TsTable

    n = n_patients * ROWS_PER_PATIENT_LOCF
    i = pl.col("i")
    df = (
        pl.DataFrame({"i": pl.int_range(0, n, eager=True)})
        .with_columns(
            (i // ROWS_PER_PATIENT_LOCF).alias("stay_id"),
            (_hash(i, 1) % 4).alias("step"),  # 0 h (ties), 1, 2, 3 h
        )
        .with_columns((pl.col("step").cum_sum().over("stay_id") * H_US).alias("t"))
        .with_columns(pl.col("t").cast(pl.Duration("us")))
    )
    cols = []
    for k, name in enumerate(["egcs", "vgcs", "mgcs", "tgcs"]):
        cols.append(
            pl.when(_hash(i, 10 + k) % 10 < 3)
            .then((_hash(i, 20 + k) % 6 + 1).cast(pl.Float64))
            .alias(name)
        )
    df = df.with_columns(cols).select("stay_id", "t", "egcs", "vgcs", "mgcs", "tgcs")
    return TsTable(df, id_vars=["stay_id"], index_var="t", interval=timedelta(hours=1))


def _run_locf(impl: str) -> Callable[[Any], Any]:
    from pricu.core.ts_utils import locf, slide

    agg = dict.fromkeys(["egcs", "vgcs", "mgcs", "tgcs"], locf)
    before = timedelta(hours=6)
    if impl == "new":
        return lambda x: slide(x, agg, before=before)
    from tests.core.test_ts_utils import slide_loop_oracle

    return lambda x: slide_loop_oracle(x, agg, before=before)


# ---------------------------------------------------------------------------
# Case: merge_ranges -- vaso60-shaped (about 6 intervals per patient, max_gap 5 min)
# ---------------------------------------------------------------------------

INTERVALS_PER_PATIENT = 6


def _make_ranges(n_patients: int) -> Any:
    n = n_patients * INTERVALS_PER_PATIENT
    i = pl.col("i")
    return (
        pl.DataFrame({"i": pl.int_range(0, n, eager=True)})
        .with_columns(
            (_hash(i, 5) % n_patients).alias("stay_id"),  # interleaved, unsorted ids
            (_hash(i, 6) % 3000).alias("start_min"),
            (_hash(i, 7) % 200 + 1).alias("len_min"),
        )
        .select(
            "stay_id",
            (pl.col("start_min") * 60_000_000).cast(pl.Duration("us")).alias("start"),
            ((pl.col("start_min") + pl.col("len_min")) * 60_000_000)
            .cast(pl.Duration("us"))
            .alias("end"),
        )
    )


def _run_ranges(impl: str) -> Callable[[Any], Any]:
    gap = timedelta(minutes=5)
    if impl == "new":
        from pricu.core.ts_utils import merge_ranges

        return lambda df: merge_ranges(df, ["stay_id"], "start", "end", gap)
    from tests.core.test_ts_utils import merge_ranges_loop_oracle

    return lambda df: merge_ranges_loop_oracle(df, ["stay_id"], "start", "end", gap)


# ---------------------------------------------------------------------------
# Case: urine24 callback -- about 100 hourly-binned urine rows per stay
# ---------------------------------------------------------------------------

ROWS_PER_PATIENT_URINE = 100


def _make_urine(n_patients: int) -> Any:
    from pricu.core.tables import TsTable

    n = n_patients * ROWS_PER_PATIENT_URINE
    i = pl.col("i")
    df = (
        pl.DataFrame({"i": pl.int_range(0, n, eager=True)})
        .with_columns(
            (i // ROWS_PER_PATIENT_URINE).alias("stay_id"),
            (1 + _hash(i, 8) % 2).alias("step"),  # 1 h or 2 h between observations
            (_hash(i // ROWS_PER_PATIENT_URINE, 9) % 6).alias("start"),
        )
        .with_columns(
            ((pl.col("start") + pl.col("step").cum_sum().over("stay_id")) * H_US)
            .cast(pl.Duration("us"))
            .alias("t"),
            pl.when(_hash(i, 11) % 10 < 8).then((_hash(i, 12) % 4000) / 10.0).alias("urine"),
        )
        .select("stay_id", "t", "urine")
    )
    return TsTable(df, id_vars=["stay_id"], index_var="t", interval=timedelta(hours=1))


def _run_urine(impl: str) -> Callable[[Any], Any]:
    if impl == "new":
        from pricu.data.callbacks.concept_callbacks import urine24

        return lambda tbl: urine24({"urine": tbl})
    from tests.data.test_urine24 import urine24_loop_oracle

    return lambda tbl: urine24_loop_oracle({"urine": tbl})


CASES: dict[str, tuple[Callable[[int], Any], Callable[[str], Callable[[Any], Any]], str]] = {
    "slide_locf": (_make_locf, _run_locf, f"{ROWS_PER_PATIENT_LOCF} rows/patient, 4 locf columns"),
    "merge_ranges": (_make_ranges, _run_ranges, f"{INTERVALS_PER_PATIENT} intervals/patient"),
    "urine24": (_make_urine, _run_urine, f"{ROWS_PER_PATIENT_URINE} urine rows/patient"),
}


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024  # bytes vs KiB


def _worker(case: str, impl: str, scale: int, repeats: int) -> None:
    make, run, _ = CASES[case]
    data = make(scale)
    fn = run(impl)
    baseline = _peak_rss_mb()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(data)
        times.append(time.perf_counter() - start)
    print(json.dumps({"times": times, "peak_rss_mb": _peak_rss_mb(), "baseline_rss_mb": baseline}))


def _cell(case: str, impl: str, scale: int, repeats: int) -> dict[str, Any]:
    cmd = [sys.executable, __file__, "--worker", case, impl, str(scale), str(repeats)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{case}/{impl}/{scale} failed:\n{proc.stderr[-2000:]}")
    result: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return result


def _fmt_s(seconds: float) -> str:
    return f"{seconds:.3f}" if seconds < 10 else f"{seconds:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--scales", nargs="+", type=int, default=[1_000, 10_000, 100_000])
    ap.add_argument("--repeats", type=int, default=5, help="runs per cell (median reported)")
    ap.add_argument("--old-max", type=int, default=10_000, help="skip old loops above N patients")
    ap.add_argument("--old-repeats", type=int, default=3, help="runs per cell for the slow loops")
    ap.add_argument("--worker", nargs=4, metavar=("CASE", "IMPL", "SCALE", "REPEATS"))
    args = ap.parse_args()

    if args.worker:
        case, impl, scale, repeats = args.worker
        _worker(case, impl, int(scale), int(repeats))
        return

    print(f"polars {pl.__version__}, python {sys.version.split()[0]}, repeats={args.repeats}")
    for case in args.cases:
        print(f"  {case}: {CASES[case][2]}")
    print()
    print("| case | patients | old median s | new median s | speedup | old peak MB | new peak MB |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for case in args.cases:
        for scale in args.scales:
            new = _cell(case, "new", scale, args.repeats)
            new_t = statistics.median(new["times"])
            if scale <= args.old_max:
                old = _cell(case, "old", scale, args.old_repeats)
                old_t = statistics.median(old["times"])
                old_cols = (_fmt_s(old_t), f"{old_t / new_t:.0f}x", f"{old['peak_rss_mb']:.0f}")
            else:
                old_cols = ("not run", "-", "-")
            print(
                f"| {case} | {scale:,} | {old_cols[0]} | {_fmt_s(new_t)} | {old_cols[1]} "
                f"| {old_cols[2]} | {new['peak_rss_mb']:.0f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
