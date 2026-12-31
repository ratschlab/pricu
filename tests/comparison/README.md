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

   `PRICU_TEST_DATA` points at that directory. It holds one version folder per source
   (`<source>/v<version>/`, as `pricu download` writes it), and a run tests the version it
   finds, e.g. `miiv@2.2` for `miiv/v2_2/`. Two version folders of one source are a
   collection error: comparing two versions takes two runs. Sources are discovered
   automatically: every source with a config and a version folder is tested.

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
extensive run covers every concept and needs a lot of memory on the large sources. With
less memory, compare a source's leaf concepts only, without composite scores, rates or
grids, e.g.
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
the installed ricu package is never modified. Where pricu defines a concept in another way than
ricu, the same files give ricu pricu's definition (`r_scripts/ricu_ext_config/`,
`r_scripts/ricu_patch_definitions.R`). Each patch checks the ricu version and the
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
patch files are hashed into a cache key stored next to the references. References with
another key, or without one, are made again.
`generate_all_refs.py` pre-generates references for several sources in parallel:

```bash
PRICU_TEST_DATA=/path/to/data python tests/comparison/generate_all_refs.py mimic_demo eicu_demo --max-workers 2
```

A grid that R cannot compute is noted in `_grid_errors.json` next to the grids and is not tried
again. Delete this file to try again.

All cache writes use file locks (`lock_utils.py`).

R reads its data flat: `r_src/<source>/` links the raw files of the version folder and is
refreshed before each R run. pricu links the same files into `py_import/<source>/v<version>/`.
Nothing is written through a link.

A cache root is bound to its inputs: `_source_inputs.json` records per source the version
and the raw input files (path, size, modification time) of the first run. A run with another
version or other inputs fails, so one cache root holds one version of a source. Contents are
not hashed. A cache root with imports or references but no binding fails, unless
`PRICU_ADOPT_CACHE=1` binds it to the current inputs (you vouch that they were made from
them). One session at a time: a second session on the same cache root stops at once.

## Comparison record

Each run that compares writes `comparison_record.json` (`PRICU_COMPARISON_RECORD`, default in
the cache root). Keys are sorted and no time is recorded, so two records compare with `diff`.
Per source it lists:

- pricu: the version, its markers and checks, the configuration digest, a digest of the bound
  inputs, pricu's version and commit, and every reference cache key with whether it was a hit.
- R: what a probe (`r_scripts/probe_ricu.R`) finds in the R environment after the source's
  patches: R and ricu versions, `PRICU_RICU_PATCHES`, `RICU_CONFIG_PATH` with the hash of
  each JSON file, the files sourced before the probe, and the hash of every ricu function
  that differs from the installed package. The probe reads no data: its data paths are an
  empty folder.
- the configuration check: ricu's configuration of the source against pricu's, field by
  field. `url` and row counts are listed. Any other difference fails the run unless
  `ricu_config_allow.json` names its exact path with a reason.
- ricu's row-count and parsing warnings of R imports during the run, as table names and
  counts.

With `PRICU_R_REFERENCES_READONLY=1`, a missing or stale reference fails the test instead of
being generated. A run that must reproduce earlier references uses it.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `PRICU_TEST_DATA` | (required) | directory with one version folder per source |
| `PRICU_TEST_CACHE` | `<repo>/dev/test_cache` | persistent cache directory |
| `PRICU_RICU_ENV` | `pricu-cran063` | conda environment with R + ricu |
| `PRICU_RICU_PATCHES` | `1` | `0` = stock ricu (no in-memory patches) |
| `PRICU_R_TIMEOUT` | `300` (per source overrides) | R subprocess timeout in seconds |
| `PRICU_R_BATCH_SIZE` | `10` | concepts per R process |
| `PRICU_GRID_CONCEPTS` | built-in list | comma-separated concepts for the per-stay grid tests |
| `PRICU_GRID_R_TIMEOUT` | built-in per source | R timeout of the grid reference script |
| `PRICU_N_WORKERS` | `1` | `n_workers` passed to pricu's loaders |
| `PRICU_R_REFERENCES_READONLY` | `0` | `1` = a missing or stale R reference fails instead of being generated |
| `PRICU_COMPARISON_RECORD` | `<cache>/comparison_record.json` | where the comparison record is written |
| `PRICU_ADOPT_CACHE` | `0` | `1` = bind a cache root with unbound imports or references to the current inputs |

## Files

```
tests/comparison/
├── conftest.py                    # fixtures: R env check, reference generation, caching
├── compare_utils.py               # DataFrame comparison and tolerances
├── r_commands.py                  # Rscript command lines, per-source patch wrappers
├── lane.py                        # cache roots bound to their inputs
├── lane_record.py                 # comparison record, R probe, configuration check
├── ricu_config_allow.json         # accepted configuration differences, with reasons
├── proc_utils.py, lock_utils.py   # process-tree timeouts, file locks
├── generate_all_refs.py           # standalone parallel reference generation
├── test_core_comparison.py        # core concepts
├── test_extensive_comparison.py   # every concept, one test per concept and source
├── test_grid_comparison.py        # stay windows, per-stay grids, multivariate extraction
├── test_id_tables_comparison.py   # id_windows() / id_origin()
├── test_*_harness.py, test_*.py   # unit tests of the harness itself (no R needed)
└── r_scripts/
    ├── generate_reference.R, generate_grid_reference.R, generate_id_tables.R
    ├── probe_ricu.R, probe_profile.R  # the R probe of the comparison record
    ├── ricu_patches.R, ricu_patch_*.R, source_overrides/, test_ricu_patches.R
    └── setup_ricu_env.sh          # creates the R environment
```
