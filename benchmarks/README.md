# Benchmarks

Wall time and peak memory of pricu's main stages, per source, written to one JSON file
together with a precise record of the machine. Meant for comparing pricu versions on the
same machine. Not part of the package; run from a checkout with pricu installed.

```bash
python benchmarks/run.py --id machine-a --data-dir "$DEMO_DATA_DIR"  # 3 demos, all workloads but import
python benchmarks/run.py --id machine-b --sources miiv eicu --threads 1 8 --repeats 3 \
    --data-dir "$DATA_DIR" --raw-dir "$RAW_DIR" --scratch-dir "$SCRATCH_DIR"
python benchmarks/compare.py bench_new.json bench_base.json      # two result files of run.py
```

`--id` is a short label you choose for the machine; no host name is stored. `--data-dir`
(or `PRICU_DATA_PATH`) is where the imported sources are; the demos are downloaded and
imported there on the first run. `--raw-dir` holds the raw files as `pricu download` writes
them, one folder per source and version (`<raw-dir>/miiv/v3_1/`).

## Workloads

Defined in `workloads.json` (JSON so that other tools can run the same set):

| id | stage | what |
|---|---|---|
| `import` | import | `import_src` of all tables from the raw files (needs `--raw-dir`) |
| `load_hr` | load | `load_concepts(["hr"])`, 1 h |
| `load_leaf20` | load | 20 common concepts (vitals, labs, blood gas), merged, 1 h |
| `load_sofa` | load | `load_concepts(["sofa"])`, 1 h |
| `grid` | grid | `extract_ts(leaf20 + ["sofa"], clip=True, static=["age", "sex"])`, 1 h |

All concepts are defined for the eight ricu sources (MIMIC-III, eICU, HiRID, AmsterdamUMCdb,
MIMIC-IV and the three demos).

## What is measured

- Each run is one fresh process: `stages.py` under `measure.py`. Interpreter start, package
  import and attach are inside the timing; the stage also reports its inner timings
  (`detail.import_pkg_s`, `attach_s`, `work_s`).
- Peak memory is `ru_maxrss` of the stage process (from `wait4`, in bytes). On macOS the
  peak memory footprint is recorded as well; it also counts compressed memory. Memory-mapped
  file pages count towards RSS.
- `POLARS_MAX_THREADS` is set per run (`--threads`), `n_workers` with `--n-workers`. The
  stage reports the thread-pool size Polars actually used.
- The input files of a source are read once before its first run (warm page cache);
  `--no-warm` skips this. Keep the first repeat in mind as the least warm one.
- The `import` stage symlinks the raw files into a scratch directory and imports there, so
  the raw directory is never written. Tables and rows are counted from the Parquet footers
  afterwards, outside the measurement. The scratch import is deleted after each repeat.
- Before each run, the CPU load (1 s sample over the CPUs the run may use, so a NUMA-bound
  run sees its node) and the free memory are recorded. A run is flagged `noisy` if more than
  10 % of those CPUs were busy or free memory was below 1.5 x the run's peak. Noisy runs are
  kept. Load that starts during a run is not detected.
- Limits: `--timeout-h` (default 12 h import, 4 h load, 8 h grid), `--mem-limit-gb`
  (needs psutil; best effort: the summed RSS of the process tree, sampled every 0.5 s). A
  run that hits one gets status `timeout` or `killed_memory`; a kill from outside (e.g. the
  OOM killer) gives `killed`.
- Output is timings, memory and row/column counts only. An error is recorded as its
  exception class, never its message.

On a multi-socket Linux machine, bind the run to one NUMA node if its peak fits there; the
binding is recorded:

```bash
numactl --cpunodebind=0 --membind=0 python benchmarks/run.py --id ...
```

Data and scratch directories on tmpfs are refused, network file systems give a warning.

## Result file (schema 1)

```
schema, created (UTC)
pricu      version, commit (git HEAD, or $PRICU_BENCH_COMMIT), dirty
deps       python, polars, pyarrow, numpy, polars distribution, runtime and build flags
machine    id
           hardware: model, cpu_model, sockets, physical_cores, core_types (Apple P/E),
                     logical_cpus, smt, max_mhz, l3_cache_bytes, numa_nodes, ram_bytes, firmware
           os: name, version, build, kernel, arch
           storage: per data/raw/scratch dir: fs_type, network, device_model, ssd, space
           load: start/end snapshots (load average, busy and usable CPUs, memory used and
                 available, swap)
           noisy
settings   threads, n_workers, repeats, page_cache, timeouts, memory limit,
           POLARS_MAX_THREADS, CPU governor, CPU/memory binding, numactl, macOS low power mode
workloads  the definitions used
runs       source, stage, workload, threads, n_workers, repeat, status, exit_code,
           wall_s, user_s, sys_s, peak_rss_bytes, peak_footprint_bytes, rows, cols,
           detail (stage output), load_before, noisy, limit
summary    per cell: n, n_ok, statuses, median/min/max of wall_s and peak_rss_bytes, rows
```

Baselines go to `results/`, one file per release and machine: `v<version>_<id>.json`.

## Timing other commands

`measure.py` knows nothing about pricu and can time any command the same way, e.g. an R
script that prints one JSON line with `rows` and `cols`:

```bash
python benchmarks/measure.py --timeout 3600 -- /path/to/Rscript bench_load.R mimic load_sofa
```

From Python: `measure.measure(cmd, env=..., timeout=..., mem_limit_bytes=...)`. Call the
interpreter binary directly: a wrapper such as `conda run` adds its own start-up time, and on
macOS the footprint is that of the direct child only.
