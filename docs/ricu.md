# ricu: differences and validation

## Same as ricu

- **Configuration:** ricu 0.6.3's concept dictionary and dataset configurations, with small
  fixes so that every table imports (columns missing from MIMIC-IV 2.2, AmsterdamUMCdb
  height columns and text encoding, SICdb column names), and one corrected unit conversion (see below).
- **Semantics:** item loading, unit handling, aggregation, interval binning and the
  callbacks of derived concepts are ported from ricu.

| ricu | pricu |
|---|---|
| `download_src()`, `import_src()`, `attach_src()` | {func}`~pricu.download_src`, {func}`~pricu.import_src`, {func}`~pricu.attach_src` |
| `load_concepts()` | {func}`~pricu.load_concept`, {func}`~pricu.load_concepts` |
| `load_dictionary()` | {func}`~pricu.load_concept_dict` |
| `id_tbl`, `ts_tbl`, `win_tbl` | {class}`~pricu.IdTable`, {class}`~pricu.TsTable`, {class}`~pricu.WinTable` |
| `stay_windows()`, `expand()`, `fill_gaps()` | {func}`~pricu.stay_windows`, {meth}`WinTable.expand() <pricu.WinTable.expand>`, {meth}`TsTable.fill_gaps() <pricu.TsTable.fill_gaps>` |

## Differences

- **MIMIC-IV demo:** ricu 0.6.3 has no `miiv_demo` source. pricu adds its dataset
  configuration and gives every concept with `miiv` items the same items for `miiv_demo`,
  as ricu does for its other demos.
- **Column names:** concept tables name the time column `time` and the window length
  `duration`; ricu keeps the source's names.
- **Grid cap:** derived concepts such as `sofa` fill gaps over at most one year per stay
  by default ({meth}`TsTable.fill_gaps() <pricu.TsTable.fill_gaps>`); `max_grid_span=None`
  gives ricu's unbounded grid.
- **ricu bugs:** pricu fixes six bugs of ricu 0.6.3. In ricu, the 6-hour cap on expanded
  infusion rates is ignored (`trunc_time`); AmsterdamUMCdb times count from the patient's
  first admission instead of the stay; overlapping windows are merged only pairwise, not
  transitively (`merge_ranges`); `fill_gaps` computes wrong default grid limits; `urine24`
  passes such wrong limits to `fill_gaps` itself, so its per-stay grid ends too early or
  too late (stays whose last observation is less than twice their first are dropped); and
  `vaso_ind` returns nothing on HiRID, which lacks a dopamine duration.
- **SICdb:** ricu 0.6.3 cannot import SICdb 1.0.6 (column names, and the packed
  per-minute column `rawdata`, [ricu issue #64](https://github.com/eth-mds/ricu/issues/64)).
  It also loads data in a different time frame than the stay windows, which start at ICU
  admission; adds the ICU offset twice at the patient level; computes one infusion
  duration per stay instead of one per infusion; and fails on `qsofa`, because the dictionary has no
  SICdb item for its Glasgow Coma Scale component. In pricu, times count from ICU admission and a stay ends at its
  recorded end; the patient timeline starts at the first admission and places each stay
  by its offset; rate segments that touch or overlap form one infusion; and `qsofa` leaves
  an empty component out. SICdb's vital signs are read at hourly resolution (see {doc}`data`).
- **Magnesium on eICU:** ricu 0.6.3 divides eICU magnesium values in mEq/L by 1.215 to get
  mg/dL. pricu multiplies, because 1 mEq/L of magnesium is 1.215 mg/dL
  ([ricu issue #81](https://github.com/eth-mds/ricu/issues/81)).
- **Time zone:** pricu works in UTC throughout. ricu builds the MIMIC-IV patient-level time
  origin as a date in the R session's local time zone (admission and ICU stay origins are
  UTC), so outside UTC it shifts every patient origin by the local offset.
- **Concepts beyond ricu:** pricu adds 87 concepts that ricu 0.6.3's dictionary lacks. They
  come from the harmonization work done in the development of ICareFM, an intensive care
  foundation model ([Burger et al., 2026](https://doi.org/10.1101/2025.07.25.25331635)). If
  you use them, please also cite this preprint (listed in `CITATION.cff`). Most of them
  extend the support for laboratory values, hemodynamic monitoring, ventilator settings,
  drug rates and treatments, including indicators for drug classes and blood products. Five
  follow the ricu extensions of the benchmark YAIB
  ([YAIB-cohorts](https://github.com/rvandewater/YAIB-cohorts)): ICU and hospital mortality
  (`death_icu`, `death_hosp`), `ethnic`, `hospital_id` and `urine_rate`. Not every dataset
  has items for each of them.
- **Not in ricu,** and so covered by pricu's own tests only: `n_workers`, the MEDS export,
  OMOP links and the exclusion helpers ({func}`~pricu.apply_exclusions`).

## Validation

The harness in
[`tests/comparison/`](https://github.com/ratschlab/pricu/blob/main/tests/comparison/README.md)
compares pricu with CRAN ricu 0.6.3 on the same raw data. It patches the six ricu bugs,
the SICdb handling and the magnesium conversion above in memory in the R process and can also compare against
stock ricu. It runs every R process with `TZ=UTC`, so the reference does not depend on the
machine's time zone (see *Time zone* above).

ricu has one `miiv` source and no notion of dataset versions. For the comparison this does
not matter. pricu's data-source configurations for MIMIC-IV 2.2 and 3.1 differ only in the
download address and the expected row counts. ricu uses these two only to download the
files and to warn after an import, not to load concepts. The concept dictionary has no
version-specific entries either. Some item lists of the concepts beyond ricu were widened
for MIMIC-IV 3.1, such as the insurance categories and the items of a fluid indicator, and
they work on 2.2 as well. So the same ricu configuration reads both versions, and the
harness needs no patch for either. Each comparison lane holds one version, and the harness
patches ricu in memory for that lane. The comparison covers both versions.

Every run writes a comparison record: the dataset version and its checks, the ricu
version and package origin, the patch files and the hash of every patched ricu
function as found in the R process, ricu's data-source configuration checked field by
field against pricu's, and the cache keys of the references (see {doc}`reproduce`).

- **Concept loading** (`load_concept`, one concept and dataset at a time): every compared
  concept/dataset pair passes, each with exactly ricu's set of rows.
- **Per-stay grids** (`extract_ts`, hourly grids clipped to each ICU stay, one concept at
  a time): every time-varying concept passes, with no failure on any dataset.
- **Concepts beyond ricu:** compared in the same way, with their R definitions added to
  ricu in memory. They need three small extensions of ricu functions, added the same way:
  `list` and `concat` aggregation, a `per_hour` argument for eICU rate units and
  Perl-compatible regular expressions in regex items. ricu's own concepts give the same
  results with these extensions. The added concepts pass on every dataset that defines them.
- **Tolerances:** at most 0.2 % of the values of any concept may differ beyond the numeric
  tolerances; the same rules apply to every concept and dataset.
- **Accepted residuals:** a few `mews` values on MIMIC-III and MIMIC-IV flip at a temperature
  threshold because of floating-point rounding. On AmsterdamUMCdb, isolated `mech_vent` and
  `vent_ind` values differ because a stop time is rounded differently. In the grids, the
  `first` value of overlapping `mech_vent` windows with the same start can differ (tie order).

Concepts that a dataset does not define are skipped. Where ricu returns no data for a
concept, the harness checks that pricu returns none either (no source data) and fails
otherwise.

To run the comparison yourself, on the open demos or on the full datasets, see
{doc}`reproduce`.
