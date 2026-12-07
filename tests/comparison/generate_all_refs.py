#!/usr/bin/env python3
"""Generate R reference data for all available sources in parallel.

Run this BEFORE pytest to pre-populate the R reference cache. The lazy
fixtures in conftest.py will then find the cache populated and skip
R generation, making test startup near-instant.

Usage:
    # Generate for all sources with default parallelism
    PRICU_TEST_DATA=/path/to/data python tests/comparison/generate_all_refs.py

    # Limit parallelism (R is memory-hungry)
    PRICU_TEST_DATA=/path/to/data python tests/comparison/generate_all_refs.py --max-workers 2

    # Generate for specific sources only
    PRICU_TEST_DATA=/path/to/data python tests/comparison/generate_all_refs.py hirid aumc

    # Custom cache directory
    PRICU_TEST_DATA=/path/to/data PRICU_TEST_CACHE=/tmp/cache python tests/comparison/generate_all_refs.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Add project root to path so we can import pricu
_PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))

from pricu.config.loader import list_available_sources, load_concept_dict  # noqa: E402
from tests.comparison.proc_utils import run_process_tree  # noqa: E402
from tests.comparison.r_commands import rscript_command  # noqa: E402

# ---------------------------------------------------------------------------
# Constants (mirrored from conftest.py)
# ---------------------------------------------------------------------------

_RICU_ENV_NAME = os.environ.get("PRICU_RICU_ENV", "pricu-cran063")
_GENERATE_SCRIPT = Path(__file__).parent / "r_scripts" / "generate_reference.R"
_BATCH_SIZE = int(os.environ.get("PRICU_R_BATCH_SIZE", "10"))
_R_TIMEOUT = int(os.environ.get("PRICU_R_TIMEOUT", "900"))

_SKIP_CONCEPTS = {"abx_duration"}


def _find_conda() -> str | None:
    for candidate in ["mamba", os.path.expanduser("~/miniconda3/bin/mamba"), "conda"]:
        try:
            subprocess.run([candidate, "--version"], capture_output=True, check=True, timeout=10)
            return candidate
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
    return None


def _discover_sources(data_dir: Path) -> list[str]:
    available_configs = list_available_sources()
    return [name for name in available_configs if (data_dir / name).is_dir()]


def _concepts_for_source(source_name: str) -> list[str]:
    concept_dict = load_concept_dict()
    return sorted(
        name
        for name, cfg in concept_dict.items()
        if source_name in cfg.source_names and name not in _SKIP_CONCEPTS
    )


def _generate_for_source(
    source_name: str,
    data_dir: Path,
    cache_dir: Path,
    conda_bin: str,
    interval_hours: float = 1.0,
) -> tuple[str, int, int, float]:
    """Generate R references for one source. Returns (source, generated, cached, elapsed)."""
    from tests.comparison.lock_utils import file_lock

    out_dir = cache_dir / "r_references"
    src_dir = out_dir / source_name / f"{interval_hours:g}h"
    meta_path = src_dir / "_metadata.json"
    r_import_dir = cache_dir / "r_import"

    concepts = _concepts_for_source(source_name)
    if not concepts:
        return source_name, 0, 0, 0.0

    # Check cache
    lock_path = cache_dir / ".locks" / f"r_ref_{source_name}_{interval_hours:g}h.lock"
    with file_lock(lock_path):
        if meta_path.exists():
            with open(meta_path) as f:
                existing = json.load(f)
            if isinstance(existing, list):
                existing = {}
            missing = [c for c in concepts if c not in existing]
        else:
            missing = list(concepts)

        if not missing:
            return source_name, 0, len(concepts), 0.0

        r_import_dir.mkdir(parents=True, exist_ok=True)

        # Symlink source data
        src_data = data_dir / source_name
        import_src_dir = r_import_dir / source_name
        import_src_dir.mkdir(parents=True, exist_ok=True)
        for item in src_data.iterdir():
            link = import_src_dir / item.name
            if not link.exists():
                link.symlink_to(item.resolve())

        start = time.time()
        generated = 0

        for i in range(0, len(missing), _BATCH_SIZE):
            batch = missing[i : i + _BATCH_SIZE]
            batch_num = i // _BATCH_SIZE + 1
            n_batches = (len(missing) + _BATCH_SIZE - 1) // _BATCH_SIZE

            print(f"  [{source_name}] batch {batch_num}/{n_batches} ({len(batch)} concepts)")

            cmd = rscript_command(
                conda_bin,
                _RICU_ENV_NAME,
                _GENERATE_SCRIPT,
                source_name,
                [
                    str(data_dir.resolve()),
                    source_name,
                    str(out_dir.resolve()),
                    str(interval_hours),
                    str(r_import_dir.resolve()),
                    *batch,
                ],
            )

            try:
                result = run_process_tree(cmd, timeout=_R_TIMEOUT)
                if result.returncode != 0:
                    print(f"  [{source_name}] batch {batch_num} failed:")
                    print(result.stderr[-500:] if len(result.stderr) > 500 else result.stderr)
                else:
                    generated += len(batch)
            except subprocess.TimeoutExpired:
                print(f"  [{source_name}] batch {batch_num} timed out")

        elapsed = time.time() - start
        cached = len(concepts) - len(missing)
        return source_name, generated, cached, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate R reference data in parallel")
    parser.add_argument("sources", nargs="*", help="Specific sources (default: all available)")
    parser.add_argument("--max-workers", type=int, default=None, help="Max parallel R processes")
    parser.add_argument("--interval", type=float, default=1.0, help="Interval in hours")
    args = parser.parse_args()

    data_dir_str = os.environ.get("PRICU_TEST_DATA")
    if not data_dir_str:
        print("ERROR: Set PRICU_TEST_DATA environment variable")
        sys.exit(1)
    data_dir = Path(data_dir_str)

    cache_dir = Path(os.environ.get("PRICU_TEST_CACHE", str(_PROJECT_ROOT / "dev" / "test_cache")))

    conda_bin = _find_conda()
    if conda_bin is None:
        print("ERROR: No conda/mamba binary found")
        sys.exit(1)

    available = _discover_sources(data_dir)
    sources = args.sources if args.sources else available
    sources = [s for s in sources if s in available]

    if not sources:
        print("No matching sources found")
        sys.exit(1)

    # Default: at most 4 workers, and no more than CPUs or sources. Kept low
    # because each R process uses a lot of memory.
    max_workers = args.max_workers or min(os.cpu_count() or 4, len(sources), 4)

    print(f"Generating R references for {len(sources)} sources (max {max_workers} parallel)")
    print(f"Data: {data_dir}")
    print(f"Cache: {cache_dir}")
    print(f"R timeout: {_R_TIMEOUT}s, batch size: {_BATCH_SIZE}")
    print()

    start = time.time()

    if max_workers == 1 or len(sources) == 1:
        # Sequential
        results = []
        for source in sources:
            print(f"[{source}] Starting...")
            r = _generate_for_source(source, data_dir, cache_dir, conda_bin, args.interval)
            results.append(r)
    else:
        # Parallel
        results = []
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    _generate_for_source, source, data_dir, cache_dir, conda_bin, args.interval
                ): source
                for source in sources
            }
            for future in as_completed(futures):
                source = futures[future]
                try:
                    r = future.result()
                    results.append(r)
                except Exception as exc:
                    print(f"[{source}] FAILED: {exc}")
                    results.append((source, 0, 0, 0.0))

    total_elapsed = time.time() - start

    # Summary
    print()
    print("=" * 60)
    print(f"{'Source':<20} {'Generated':>10} {'Cached':>10} {'Time':>10}")
    print("-" * 60)
    for source, generated, cached, elapsed in sorted(results):
        print(f"{source:<20} {generated:>10} {cached:>10} {elapsed:>9.1f}s")
    print("-" * 60)
    total_gen = sum(r[1] for r in results)
    total_cached = sum(r[2] for r in results)
    print(f"{'TOTAL':<20} {total_gen:>10} {total_cached:>10} {total_elapsed:>9.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
