# Comparison tests against R ricu

These tests compare pricu's output with the R package
[ricu](https://github.com/eth-mds/ricu), version **0.6.3 from CRAN**, on the same raw
data. Each test runs ricu in a separate R process (through conda), stores ricu's
result as Parquet, loads the same concept with pricu and compares rows and values.

They need R, ricu and raw ICU data, so they are excluded from the default unit run
(markers `comparison` and `extensive`). The open demo datasets are enough to run them.

## Setup

1. Create the R environment (R 4.3 + CRAN ricu 0.6.3 + arrow), named `pricu-cran063`
   by default:

   ```bash
   bash tests/comparison/r_scripts/setup_ricu_env.sh            # or: ... setup_ricu_env.sh <env-name>
   ```

2. Download raw data, e.g. the open demo datasets:

   ```bash
   pricu download mimic_demo eicu_demo miiv_demo --data-dir /path/to/data
   ```

   `PRICU_TEST_DATA` points at that directory (one sub-directory per source). Sources
   are discovered automatically: every source with a config and a data directory is
   tested.

   CRAN ricu 0.6.3 has no MIMIC-IV demo source (`miiv_demo`), so ricu cannot produce
   references for it out of the box; those tests are skipped unless ricu is given a
   `miiv_demo` source configuration (`RICU_CONFIG_PATH`).

## Running

```bash
# Core concepts (12 concepts x 2 intervals) on one source
PRICU_TEST_DATA=/path/to/data pytest -m comparison tests/comparison/test_core_comparison.py -k mimic_demo --no-cov

# Every concept of one source, one test per concept
PRICU_TEST_DATA=/path/to/data pytest -m extensive tests/comparison/test_extensive_comparison.py -k mimic_demo --no-cov

# A single concept
PRICU_TEST_DATA=/path/to/data pytest -m extensive tests/comparison/test_extensive_comparison.py -k "mimic_demo-hr" --no-cov

# Full extensive comparison: every concept of every source in PRICU_TEST_DATA
PRICU_TEST_DATA=/path/to/data pytest -m extensive tests/comparison/test_extensive_comparison.py --no-cov

# Per-stay grids (extract_ts on stay-bounded grids), id windows / id origins
PRICU_TEST_DATA=/path/to/data pytest -m comparison tests/comparison/test_grid_comparison.py --no-cov
PRICU_TEST_DATA=/path/to/data pytest -m comparison tests/comparison/test_id_tables_comparison.py --no-cov
```

Run data-backed tests serially (no `pytest -n`): each test holds a whole dataset in
memory, and `tests/conftest.py` refuses `-n` when `PRICU_TEST_DATA` is set. The full
extensive run covers every concept and needs a lot of memory on the large sources (eICU
most of all). With less memory, compare a source's leaf concepts only (no composite scores,
rates or grids), e.g.
`-k "eicu and not (sofa or news or mews or qsofa or sirs or sep3 or susp_inf or supp_o2 or vent or rate or dobu60 or dopa60 or epi60 or norepi60 or equiv or gcs or avpu or urine24 or circ)"`.

**Patient data in logs.** On a failure, pytest's assertion rewriting can print
previews of DataFrames, which for credentialed data are patient-level values. Run
with `--assert=plain --tb=short --show-capture=no` and never with `-l` /
`--showlocals` / `-s` when the logs may be shared. Never paste such output into an
issue.

## Patched reference

ricu 0.6.3 has a few known bugs. The harness fixes them **in memory** inside each R
process before generating references (`r_scripts/ricu_patches.R`, plus source-scoped
`r_scripts/ricu_patch_*.R`, wired in per source by `r_scripts/source_overrides/<source>.R`);
the installed ricu package is never modified. Each patch checks the ricu version and the
function it replaces before applying. `r_scripts/test_ricu_patches.R` is a synthetic self-test
of the patches. Set `PRICU_RICU_PATCHES=0` to compare against stock ricu instead (with a
separate reference cache key).

## Caching

| Stage | What | Location (under `PRICU_TEST_CACHE`) |
|---|---|---|
| R import | raw CSV -> fst (ricu's format) | `r_import/` |
| R references | ricu concept -> Parquet | `r_references/`, `r_id_tables/` |
| pricu import | raw CSV -> Parquet | `py_import/` |
| comparison | load with pricu, compare | not cached |

R references are regenerated automatically when their inputs change: the concept
dictionary (without the `omop` metadata), the R generation scripts and the source's
patch files are hashed into a cache key stored next to the references.
`generate_all_refs.py` pre-generates references for several sources in parallel:

```bash
PRICU_TEST_DATA=/path/to/data python tests/comparison/generate_all_refs.py mimic_demo eicu_demo --max-workers 2
```

All cache writes use file locks (`lock_utils.py`).

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `PRICU_TEST_DATA` | (required) | directory with one raw-data sub-directory per source |
| `PRICU_TEST_CACHE` | `<repo>/dev/test_cache` | persistent cache directory |
| `PRICU_RICU_ENV` | `pricu-cran063` | conda environment with R + ricu |
| `PRICU_RICU_PATCHES` | `1` | `0` = stock ricu (no in-memory patches) |
| `PRICU_R_TIMEOUT` | `300` (per source overrides) | R subprocess timeout in seconds |
| `PRICU_R_BATCH_SIZE` | `10` | concepts per R process |
| `PRICU_GRID_CONCEPTS` | built-in list | comma-separated concepts for the per-stay grid tests |
| `PRICU_GRID_R_TIMEOUT` | built-in per source | R timeout of the grid reference script |
| `PRICU_N_WORKERS` | `1` | `n_workers` passed to pricu's loaders |

## Files

```
tests/comparison/
├── conftest.py                    # fixtures: R env check, reference generation, caching
├── compare_utils.py               # DataFrame comparison and tolerances
├── r_commands.py                  # Rscript command lines, per-source patch wrappers
├── proc_utils.py, lock_utils.py   # process-tree timeouts, file locks
├── generate_all_refs.py           # standalone parallel reference generation
├── test_core_comparison.py        # core concepts
├── test_extensive_comparison.py   # every concept, one test per concept and source
├── test_grid_comparison.py        # stay windows, per-stay grids, multivariate extraction
├── test_id_tables_comparison.py   # id_windows() / id_origin()
├── test_*_harness.py, test_*.py   # unit tests of the harness itself (no R needed)
└── r_scripts/
    ├── generate_reference.R, generate_grid_reference.R, generate_id_tables.R
    ├── ricu_patches.R, ricu_patch_*.R, source_overrides/, test_ricu_patches.R
    └── setup_ricu_env.sh          # creates the R environment
```
