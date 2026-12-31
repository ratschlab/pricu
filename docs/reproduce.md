# Reproduce the ricu comparison

The comparison harness in
[`tests/comparison/`](https://github.com/ratschlab/pricu/tree/main/tests/comparison)
runs CRAN ricu 0.6.3 and pricu on the same raw data and compares the results concept by
concept. The open demo datasets (MIMIC-III demo, eICU demo, MIMIC-IV demo) are enough to
run all of it. The full datasets need credentialed access (see {doc}`data`). The
{doc}`ricu` page reports the comparison results.

## What is compared

- **Concept loading** (`test_extensive_comparison.py`): every concept a source defines,
  except those listed below, is loaded with {func}`~pricu.load_concept` at a 1-hour
  interval and compared with ricu's `load_concepts()`, one concept and source per test. `test_core_comparison.py` does the
  same for a core set of vitals and labs at 1 hour and 15 minutes.
- **Per-stay grids** (`test_grid_comparison.py`): hourly grids clipped to each ICU stay,
  {func}`~pricu.extract_ts` against ricu's `stay_windows()`, `expand()` and
  `load_concepts()` merged onto that grid, one concept at a time. The same module also
  compares the stay windows, a merged multi-concept load and a multi-variable extraction.
- **Patient, admission and stay tables** (`test_id_tables_comparison.py`): `id_windows()`
  and `id_origin()`.

Two concepts are compared on the per-stay grids only, which end with the stay: `sofa` and
`sofa4`. Loaded on their own, they fill gaps over each stay's whole data span, which pricu
caps at one year by default and ricu does not (see the grid cap on the {doc}`ricu` page).

A concept that a source does not define is skipped. Where ricu returns no data, the test
checks that pricu returns none either (no source data) and fails otherwise.

## Reference: CRAN ricu 0.6.3, patched in memory

The reference is ricu 0.6.3 from CRAN. ricu 0.6.3 has ten bugs that pricu fixes, it handles
SICdb incorrectly, and pricu
corrects unit conversions of its dictionary (all listed on the {doc}`ricu` page). So that
these do not show up as differences, the harness patches them inside each R process before
it generates references
([`r_scripts/ricu_patches.R`](https://github.com/ratschlab/pricu/blob/main/tests/comparison/r_scripts/ricu_patches.R),
plus `r_scripts/ricu_patch_vaso_ind.R` for `vaso_ind`, `r_scripts/ricu_patch_mg_eicu.R` for
eICU, `r_scripts/ricu_patch_sic.R` and `r_scripts/ricu_patch_sic_windows.R` for SICdb, and
`r_scripts/ricu_patch_definitions.R` for the concepts that pricu defines in another way,
applied per source by the wrappers in
`r_scripts/source_overrides/`). The installed ricu package is never modified.

| Patch | Sources | What stock ricu 0.6.3 does |
|---|---|---|
| `trunc_time` | MIMIC-III, eICU, HiRID, MIMIC-III and eICU demos | computes the 6-hour cap on expanded infusion intervals but discards the result, so the cap is never applied |
| `create_intervals` | MIMIC-III, eICU, HiRID, MIMIC-III and eICU demos | lets the last recorded rate of an infusion last one hour and the others six hours at most; at a longer time step the end lies before the start, so the rate is lost. The patch lets each last at least one step |
| `aumc_origin` | AmsterdamUMCdb | counts times from the patient's first admission but labels rows with the admission, whose windows start at that admission |
| `merge_ranges` | all | merges overlapping windows only pairwise, so chains of overlapping windows stay split (e.g. in `vaso60`) |
| `fill_gaps` | all | takes the end of its default grid limits as a duration from the start, so grids end too early or too late |
| `urine24` | all | passes the same wrong grid limits to `fill_gaps` itself, so each stay's grid ends too early or too late and stays with a last observation below twice the first are dropped |
| `vaso_ind` | all | takes the duration of an administration as its end, so an administration ends at the wrong hour, or is missing if it starts later than it lasts. It also fails when one of the four vasopressor durations has no items (HiRID has no dopamine duration) and returns no data |
| `norepi_equiv` | all | takes the median of the drugs of a time step, so a second drug can lower the dose. The patch adds them up |
| `id_value` | all | loads a concept whose value is an ID of the dataset, such as `patient_id`, without the ID of the stay or without rows. The patch gives every stay its value |
| `sic_cfg`, `sic_dict` | SICdb | names columns as spelled in the files, but its import renames them, so no table loads; one column name does not exist in SICdb; the patch also uses the items of 1.0.8 when the raw files are of that version, and leaves out the items of `pt` and `rdw`. Where pricu's items for SICdb differ from ricu's, ricu gets pricu's (see {doc}`ricu`) |
| `sic_import` | SICdb | reads the packed per-minute column `rawdata` as a number and fails ([ricu issue #64](https://github.com/eth-mds/ricu/issues/64)); the patch skips it |
| `sic_win`, `sic_origin` | SICdb | starts stays at ICU admission but loads data from the first ward admission, adds the ICU offset twice at the patient level and ignores the offset that places a stay on the patient timeline |
| `sic_dur` | SICdb | computes one infusion duration per stay and drug instead of one per infusion |
| `qsofa_empty` | SICdb | fails when one qSOFA component has no data (the dictionary has no SICdb item for the Glasgow Coma Scale) |
| `mg_eicu` | eICU, eICU demo | divides magnesium values in mEq/L by 1.215 to get mg/dL instead of multiplying ([ricu issue #81](https://github.com/eth-mds/ricu/issues/81)) |
| `dict_replace` | all | no bug: lets a later dictionary only add datasets to a concept. The patch lets it replace the concept, so that ricu uses pricu's `age`, `egcs`, `hba1c`, `map`, `mgcs`, `o2sat`, `ptt`, `rass`, `supp_o2`, `susp_inf`, `tgcs`, `vent_ind`, `vgcs`, `wbc`, `weight`, `norepi60`, `epi60`, `dopa60`, `dobu60` and `sofa_cardio` (see {doc}`ricu`). Of the other concepts with items, units or limits of their own in pricu, ricu gets only the parts that differ |
| `sofa_resp` | all | no bug: expects ventilation windows in `vent_ind`. The patch reads pricu's `vent_ind`, which has one row per time step; the score is the same |
| `sofa_cardio` | all | no bug: has no rate per kg in stays without a weight. The patch reads the rates with pricu's assumed weight (see {doc}`ricu`); the score is the same |
| `rec_cncpt_init`, `rec_cncpt_load` | all | no bug: loads all inputs of a derived concept at the same time step. The patch lets a definition set the time step of a single input, and the longest one for the others |
| `vaso60` | all | no bug: loads the rate and the duration of a vasopressor by the minute. The patch works with pricu's hourly rate (see {doc}`ricu`); the rule of one hour is the same |

Each patch checks the ricu version and a fingerprint of the function it replaces, and
stops if either differs. The wrappers write the active patches, the ricu, data.table and R
versions next to the references (`_ricu_patches_*.json`). The `id_windows()` /
`id_origin()` references go through the source's override wrapper, so SICdb's window patch
applies there.
`r_scripts/test_ricu_patches.R` tests the patches on synthetic data.

A wrapper and the R files it loads are part of the cache key of the source's references. If
one of them changes, the references of this source are made again.

To compare against stock ricu, set `PRICU_RICU_PATCHES=0`. The references then get their
own cache key, so patched and stock references can share a cache directory.

The harness runs every R process with `TZ=UTC` (pricu works in UTC), so the reference does
not depend on the machine's time zone; see *Time zone* under [Differences](ricu.md#differences).

## Tolerances

**Concept loading.** Rows are matched on the identifier and, for time series, the time
column.

- Row counts: equal, or within 1 % of ricu's rows; rows without a partner are then counted
  and reported.
- Values: a numeric value matches if the absolute or the relative difference is at most
  10⁻⁴; durations must be equal to the microsecond, other types exactly.
- Values beyond these tolerances: at most 0.2 % of the compared rows per column (at least
  one), for every other concept.
- `patient_id`, `admission_id` and `hospital_id` hold IDs and have no tolerance: every
  identifier must be on both sides, with exactly the same value.

The core comparison uses the same value tolerances, the 0.2 % budget and the 1 % row
tolerance.

**Per-stay grids.**

- Row counts must be equal, with one row per stay and time step on both sides.
- Values on cells that both sides fill: a numeric value matches if
  `|ricu - pricu| <= 1e-4 + 1e-4 * |ricu|`, other types exactly; at most 0.1 % of these
  cells (at least 8) may differ.
- Cells filled on one side only: at most 2 % of the cells (at least 8).

The same rules apply to every dataset, and to every concept except the three with IDs.

Tolerances are defined in `compare_utils.py`, `test_extensive_comparison.py` and
`test_grid_comparison.py`.

## Set up

### pricu

The harness lives in the repository, not in the package. Clone it and install pricu with
its development dependencies:

```bash
git clone https://github.com/ratschlab/pricu.git && cd pricu
pip install -e ".[dev]"
```

### R and ricu 0.6.3

[`tests/comparison/r-environment.yml`](https://github.com/ratschlab/pricu/blob/main/tests/comparison/r-environment.yml)
is a conda environment with R 4.3.3 and ricu's dependencies at the versions of the
published comparison (conda-forge only). ricu is not on conda-forge, so install it from
CRAN's source tarball and check its SHA-256:

```bash
conda env create -f tests/comparison/r-environment.yml          # creates "pricu-cran063"
curl -fsSLO https://cran.r-project.org/src/contrib/Archive/ricu/ricu_0.6.3.tar.gz \
  || curl -fsSLO https://cran.r-project.org/src/contrib/ricu_0.6.3.tar.gz
echo "c2fb9a467f05c1c0bb39a1edcea2c02d399a837b7a750d720136bcb115b2ca23  ricu_0.6.3.tar.gz" \
  | sha256sum -c -                                              # macOS: shasum -a 256 -c -
conda run -n pricu-cran063 R CMD INSTALL ricu_0.6.3.tar.gz
```

The harness runs R as `conda run -n <env> Rscript` (it looks for `mamba`, then `conda`),
so the environment must have a name; a `-p <prefix>` environment is not found.
`pricu-cran063` is the default. For another name (`conda env create -f ... -n <name>`),
set `PRICU_RICU_ENV=<name>`. Check the environment and the patches:

```bash
conda run -n pricu-cran063 Rscript -e 'library(ricu); library(arrow); packageVersion("ricu")'
conda run -n pricu-cran063 Rscript tests/comparison/r_scripts/test_ricu_patches.R
```

`bash tests/comparison/r_scripts/setup_ricu_env.sh [<name>]` does the same in one step,
but pins only R, data.table and fst; the other packages resolve to current conda-forge
builds.

### Data

Download the raw files into one directory, one folder per source and version
(`<dir>/mimic_demo/v1_4/`, see {doc}`data`):

```bash
pricu download mimic_demo@1.4 eicu_demo@2.0.1 miiv_demo@2.2 --data-dir /path/to/data
```

`PRICU_TEST_DATA` points at that directory. Every source with a configuration and a
version folder is tested, at the version of that folder. The directory holds one
version folder per source: with two, for example `miiv/v2_2/` and `miiv/v3_1/`, the
test collection stops with an error. The full datasets go into the same layout (`mimic`,
`eicu`, `miiv`, `hirid`, `aumc`, `sic`). {doc}`data` lists how to get them.

The published comparison runs on MIMIC-IV 2.2 (`miiv/v2_2/`, key `miiv@2.2`). ricu 0.6.3
imports that version with the column fixes listed on the {doc}`ricu` page. To compare
MIMIC-IV 3.1 as well, give it its own data directory (`miiv/v3_1/`) and its own cache. The same
holds for SICdb: the published comparison runs on 1.0.6 (`sic/v1_0_6/`), and 1.0.8
(`sic/v1_0_8/`) needs its own data directory and cache.

### Lanes, caches and the record

A data directory and a cache directory form a lane. Each lane needs its own
`PRICU_TEST_CACHE`, and one test session at a time uses it: a second session on the
same cache stops at once. The cache records the key and the raw files (path, size,
modification time) each source was first run with, in `_source_inputs.json`. A run
with another version or changed raw files fails, because the cached imports and ricu
references would not match its data. Use a fresh cache then. pricu imports into
`py_import/<source>/v<version>/` in the cache, ricu into `r_import/<source>/`. Neither
writes into the data directory.

The file contents are not hashed, because hashing inputs of several gigabytes on every
run is too slow. A raw file replaced by one with the same path, size and modification
time therefore goes unnoticed. Replace raw files only together with a fresh cache.

A cache from before this binding holds imports and references but no record of the
raw files they were made from. The first run on it fails, unless `PRICU_ADOPT_CACHE=1`
asks to bind it to the current raw files. Whoever sets it vouches that the cache was
made from them: the harness cannot check it. The record notes the adoption.

Each run writes `comparison_record.json`, by default into the cache
(`PRICU_COMPARISON_RECORD` names another file). It holds no data and no time, so the
records of two lanes compare with `diff`. It lists, per source:

- the key, the version folder and its marker, pricu's version and commit, and the cache
  keys of the ricu references with whether each was reused.
- the R and ricu versions, the patch files that were loaded and the hash of every ricu
  function the patches replace, as found in the R process. The R process that finds
  them reads no data: every data path it gets is an empty folder.
- a field-by-field check of ricu's data-source configuration against pricu's. `url` and
  row counts are listed. Any other difference fails the run unless
  `tests/comparison/ricu_config_allow.json` accepts its exact field with a reason.
- ricu's row-count warnings from imports during the run: table names and counts only.

`PRICU_R_REFERENCES_READONLY=1` turns reference generation off: a missing or outdated
reference fails its test. A run that must reproduce earlier references uses it, so
every reference is shown to be a cache hit.

## Run

The harness generates the ricu references on first use and caches them, together with
both imports, in `PRICU_TEST_CACHE`. Run the data tests serially: each holds a whole
dataset in memory, and pytest refuses `-n` when `PRICU_TEST_DATA` is set.

When logs might be shared, add `--assert=plain --tb=short --show-capture=no` (as
`PYTEST_ADDOPTS` below does) and never use `-l`, `--showlocals` or `-s`: pytest could
otherwise print previews of data frames, which are patient-level values for credentialed
data. The comparison modules turn off pytest's assertion rewriting, and their failure
messages contain counts, column names and types only.

### Demos

```bash
export PRICU_TEST_DATA=/path/to/data PRICU_TEST_CACHE=/path/to/cache
export PYTEST_ADDOPTS="--no-cov --assert=plain --tb=short --show-capture=no"

# concept loading: every concept of the MIMIC-III and eICU demos
pytest -m extensive tests/comparison/test_extensive_comparison.py -k "mimic_demo or eicu_demo"

# per-stay grids, for all time-varying concepts (default: a core list, sofa,
# sofa4, pf_ratio and urine24)
export PRICU_GRID_CONCEPTS=$(python -c "from pricu import load_concept_dict; \
print(','.join(sorted(n for n, c in load_concept_dict().items() if c.target in ('ts_tbl', 'win_tbl'))))")
pytest -m comparison tests/comparison/test_grid_comparison.py -k "mimic_demo or eicu_demo"

# core concepts, id windows and origins
pytest -m comparison tests/comparison/test_core_comparison.py \
  tests/comparison/test_id_tables_comparison.py -k "mimic_demo or eicu_demo"
```

`-k` selects sources by name in the test IDs (`mimic_demo-hr`, ...), or a single concept
(`-k "mimic_demo-hr"`). Note that `-k mimic` also selects `mimic_demo`; use
`-k "mimic and not mimic_demo"`, or give each run a data directory with only the sources
it should test. `python tests/comparison/generate_all_refs.py <source> ...` generates the
concept-loading references of several sources in parallel ahead of a run.

### MIMIC-IV demo

ricu 0.6.3 has no `miiv_demo` source, so without extra configuration ricu returns no data
for it and its tests skip. `tests/comparison/make_miivdemo_ricu_config.py` writes a ricu
configuration directory that adds one, built the way ricu builds its own `mimic_demo`:
ricu's `miiv` source under the demo's name, unpartitioned, with the demo's row counts and
column spelling, and with every `miiv` concept item copied to `miiv_demo`. ricu reads it
from `RICU_CONFIG_PATH`:

```bash
python tests/comparison/make_miivdemo_ricu_config.py /path/to/ricu-miiv-demo
export RICU_CONFIG_PATH=/path/to/ricu-miiv-demo
pytest -m extensive tests/comparison/test_extensive_comparison.py -k miiv_demo
pytest -m comparison tests/comparison/test_grid_comparison.py -k miiv_demo
pytest -m comparison tests/comparison/test_core_comparison.py \
  tests/comparison/test_id_tables_comparison.py -k miiv_demo
```

The script reads ricu's configuration from the R environment (`PRICU_RICU_ENV`) and the
demo specifics from pricu's `miiv_demo` configuration; `--ricu-config` and
`--pricu-config` override both.

### A full dataset

The same commands run on the full data, here MIMIC-III. Generating ricu's references is the
slow part. The harness caches them, so later runs reuse them. The example sets longer R
timeouts and smaller R batches than the defaults:

```bash
export PRICU_TEST_DATA=/path/to/full-data PRICU_TEST_CACHE=/path/to/cache
export PRICU_R_TIMEOUT=14400 PRICU_R_BATCH_SIZE=4 PRICU_GRID_R_TIMEOUT=43200
pytest -m extensive tests/comparison/test_extensive_comparison.py -k "mimic and not mimic_demo"
pytest -m comparison tests/comparison/test_grid_comparison.py -k "mimic and not mimic_demo"
```

### Less memory: eICU

Concept loading and per-stay grids on the full eICU need a lot of memory.
`PRICU_N_WORKERS` above 1 needs more. With less memory, compare its leaf concepts only,
without composite scores, rates and grids:

```bash
pytest -m extensive tests/comparison/test_extensive_comparison.py \
  -k "eicu and not eicu_demo and not (sofa or news or mews or qsofa or sirs or sep3 or susp_inf or supp_o2 or vent or rate or dobu60 or dopa60 or epi60 or norepi60 or equiv or gcs or avpu or urine24 or circ)"
```

For the per-stay grids, a shorter `PRICU_GRID_CONCEPTS` list lowers both memory and time.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `PRICU_TEST_DATA` | (required) | directory with the raw data, one `<source>/v<version>/` per source |
| `PRICU_TEST_CACHE` | `dev/test_cache` in the repository | imports and ricu references of one lane |
| `PRICU_RICU_ENV` | `pricu-cran063` | conda environment with R and ricu |
| `PRICU_RICU_PATCHES` | `1` | `0`: stock ricu, without the in-memory patches |
| `PRICU_R_TIMEOUT` | `300` s (HiRID 5400 s; `generate_all_refs.py` 900 s) | timeout of each R process for concept and id-table references |
| `PRICU_R_BATCH_SIZE` | `10` | concepts per R process |
| `PRICU_GRID_CONCEPTS` | core list, `sofa`, `sofa4`, `pf_ratio`, `urine24` | comma-separated concepts for the per-stay grids (1-hour grids) |
| `PRICU_GRID_R_TIMEOUT` | 7200 s (MIMIC-IV, eICU 10800 s, HiRID 28800 s) | timeout of the R grid script |
| `PRICU_N_WORKERS` | `1` | `n_workers` of pricu's loaders; more is faster and uses more memory |
| `POLARS_MAX_THREADS` | `4` (set by the test suite) | Polars threads |
| `RICU_CONFIG_PATH` | unset | extra ricu configuration (the MIMIC-IV demo) |
| `PRICU_R_REFERENCES_READONLY` | `0` | `1`: a missing or outdated ricu reference fails instead of being generated |
| `PRICU_ADOPT_CACHE` | `0` | `1`: bind a cache with imports and references but no record of its raw files to the current ones |
| `PRICU_COMPARISON_RECORD` | `comparison_record.json` in `PRICU_TEST_CACHE` | file of the comparison record |

## What is published

- Only aggregate outcomes: per concept and source, pass or fail, row counts and counts of
  differing values. The {doc}`ricu` page summarizes them.
- No data. The full datasets need credentialed access, and their users must follow the
  data use agreements. The caches in `PRICU_TEST_CACHE` (imports and ricu references) hold
  patient-level data: treat them like the raw files and do not share them.
- Anyone can rerun the demo comparison with the steps above; credentialed users can rerun
  it on the full datasets.
