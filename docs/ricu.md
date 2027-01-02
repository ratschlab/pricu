# ricu: differences and validation

## Same as ricu

- **Configuration:** ricu 0.6.3's concept dictionary and dataset configurations, with small
  fixes so that every table imports (columns missing from MIMIC-IV 2.2, AmsterdamUMCdb
  height columns and text encoding, SICdb column names), and corrected unit conversions (see below).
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
- **Derived concepts without aggregation:** with `aggregate=FALSE`, ricu gives a row for every
  combination of the values that the inputs have in a time step. pricu gives one row per stay and
  time step. It combines the values of each input first.
- **Windows with the same start:** `win_tbl` puts the shorter one first. A
  {class}`~pricu.WinTable` keeps the order of the rows. Concepts are loaded in ricu's order.
- **ricu bugs:** pricu fixes ten bugs of ricu 0.6.3. In ricu, the 6-hour cap on expanded
  infusion rates is ignored (`trunc_time`); a recorded rate is lost at time steps longer than it
  lasts, which is one hour for the last record of an infusion (`create_intervals`); AmsterdamUMCdb
  times count from the patient's first admission instead of the stay; overlapping windows are
  merged only pairwise, not transitively (`merge_ranges`); `fill_gaps` computes wrong default grid
  limits; `urine24` passes such wrong limits to `fill_gaps` itself, so its per-stay grid ends too
  early or too late (stays whose last observation is less than twice their first are dropped);
  `vaso_ind` takes the duration of an administration as its end, so an administration ends at the
  wrong hour, or is missing if it starts later than it lasts; `vaso_ind` returns nothing on
  HiRID, which lacks a dopamine duration; `norepi_equiv` takes the median of the drugs, so a
  second drug can lower the dose, pricu adds the drugs up; and a concept whose value is an ID of
  the dataset, such as `patient_id`, loses the ID of the stay or all its rows. ricu 0.6.3 defines
  no such concept, but a dictionary of your own can.
- **SICdb:** ricu 0.6.3 cannot import SICdb (column names, and the packed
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
- **Hemoglobin concentration on HiRID:** HiRID gives `mchc` in g/L. ricu multiplies by 0.16114,
  which is no factor between two units of mass per volume. pricu multiplies by 0.1. This gives g/dL,
  which is the same number as the % that `mchc` has as its unit.
- **Alarm limits on MIMIC:** ricu reads item 226253 ("SpO2 Desat Limit") for `spo2` and `o2sat`.
  MIMIC's item table lists it in the category "Alarms", so it is a setting of the monitor and no
  measurement. pricu leaves it out, and the alarm limits of `cvp` and `icp` as well.
- **Oxygen saturation:** ricu aggregates pulse oximetry and arterial blood values together in
  `o2sat`. pricu takes the value from arterial blood (`sao2`) and, in time steps without one, pulse
  oximetry (`spo2`). `safi` and `news` use `o2sat`.
- **Blood pressure on eICU:** ricu reads `sbp` and `dbp` from the arterial line only. pricu also
  reads the non-invasive measurements, as `map` does.
- **Blood pressure on AmsterdamUMCdb:** ricu reads `sbp`, `dbp` and `map` from one arterial line.
  pricu also reads the second arterial line and the non-invasive measurements.
- **Blood pressure on HiRID:** ricu reads `sbp` and `dbp` from the arterial line only. pricu also
  reads the non-invasive measurements, as `map` does.
- **Temperature on eICU:** ricu reads the monitor only. pricu also reads the temperature that the
  nurses charted.
- **Temperature on AmsterdamUMCdb:** ricu reads the temperature in the blood, the bladder and the
  esophagus. pricu also reads the rectal, axillary, oral and ear temperature, and the one of the
  skin and the groin. The peripheral temperature stays out.
- **Temperature on MIMIC:** pricu also reads the temperature from the cardiac output monitor, the
  cooling device and, on MIMIC-IV, in the brain. On MIMIC-III, it also reads the axillary, rectal
  and skin temperature of the newborns. There, the unit in the name of an item counts ("Temp Skin
  [C]").
- **Respiratory rate on eICU:** ricu reads the monitor only. pricu also reads the rate that the
  nurses charted.
- **Respiratory rate on AmsterdamUMCdb:** pricu also reads the rate that comes from the ventilator.
- **Mean arterial pressure:** ricu's `map` holds measured values only. pricu fills time steps
  without one from the systolic and diastolic pressure, as (`sbp` + 2 × `dbp`) / 3. `map_raw`
  holds the measured values. `sofa_cardio` and the SOFA scores use `map`.
- **Mean arterial pressure on MIMIC-III:** ricu's `map` lists item 6072, which MIMIC's item table
  calls "vision fields". pricu reads 6702 ("Arterial BP Mean #2") instead.
- **Dopamine on MIMIC-III:** ricu's `dopa_rate` and `dopa_dur` list item 30125, which MIMIC's item
  table calls "Milrinone". pricu leaves it out, so `dopa60`, `vaso_ind`, `norepi_equiv` and
  `sofa_cardio` do without it as well.
- **Norepinephrine and epinephrine on MIMIC-III:** items 30047 ("Levophed") and 30044
  ("Epinephrine") are recorded per minute, the other items of these drugs per kg and minute. ricu's
  `norepi_rate` and `epi_rate` read all of them as rates per kg. pricu divides these two by the
  weight.
- **Norepinephrine on eICU:** ricu's `norepi_rate` and `norepi_dur` look for infusion names that
  start with "norepi". pricu also takes the brand name Levophed.
- **Age on MIMIC-IV:** MIMIC-IV gives the age of a patient in one year, the anchor year. ricu uses
  it for every admission. pricu adds the years from the anchor year to the admission.
- **Age limit:** ricu leaves out ages above 100, pricu those above 120.
- **Troponin T on HiRID:** ricu reads the high-sensitivity assay only. pricu also reads the other
  assay.
- **Urine output on AmsterdamUMCdb:** ricu reads the urine from the bladder catheter only. pricu also
  reads the suprapubic catheter, spontaneous urine, incontinence, the item "UrineUP", and the drains
  and splints of the kidneys.
- **Urine output on MIMIC:** ricu's `urine` lists an item that MIMIC's item table calls "TF
  Residual", the residual volume of tube feeding. On MIMIC-III, it also lists "Drain Out #2
  Pigtail". pricu leaves both out.
- **Limits of urine output and oxygen pressure:** ricu leaves out values of `urine` above 2000 mL
  and of `po2` below 40 mmHg, pricu those above 7000 mL and below 30 mmHg.
- **Ionized calcium on eICU:** eICU gives the unit with each value. ricu reads all values of `cai`
  as mmol/L. pricu converts those in mg/dL.
- **Height on MIMIC-III:** the items "Length in cm" and "Length Calc Inches" are recorded with the
  unit of the other one. pricu goes by the unit in their names.
- **Lactate on HiRID:** ricu reads the arterial blood only. pricu also reads the venous blood.
- **Fibrinogen on SICdb:** ricu reads one of the two assays, pricu reads both.
- **Laboratory items on MIMIC-IV:** `alb`, `alp`, `bili` and `methb` also read the second item of
  the same name.
- **Neutrophils on HiRID:** ricu reads item 24000550 as a percentage. pricu reads it as an
  absolute count and gives `neut` as a share of `wbc`.
- **White blood cells:** pricu leaves out values of `wbc` above 1000. ricu has no upper limit.
- **Partial thromboplastin time:** pricu leaves out values of `ptt` above 250 seconds. ricu has no
  upper limit.
- **Scores of consciousness and sedation:** if a time step has several values of `egcs`, `mgcs`,
  `vgcs`, `tgcs` or `rass`, ricu takes the median. For an even number of values, this can be a score
  that does not exist, such as 4.5. pricu takes the lower of the two middle values (`median_low`).
  `gcs` takes the lowest value of each component, as in ricu.
- **HbA1c on AmsterdamUMCdb:** `hba1c` has one item in % and one in mmol/mol. ricu reads both as %.
  pricu converts the second one with % = 0.0915 × mmol/mol + 2.15.
- **End-tidal carbon dioxide on eICU:** ricu has no item for `etco2` on eICU. pricu reads it from
  the monitor, the nursing and the respiratory charts.
- **Admission type on HiRID:** ricu has no item for `adm` on HiRID. pricu reads it from the
  diagnostic group of the APACHE II or IV score, which names surgical and medical groups.
- **Ventilation:** ricu's `vent_ind` holds the windows from the recorded start to the recorded end
  of ventilation. In pricu, this is `vent_window`, and `vent_ind` says for each time step if there
  is a sign of ventilation: an airway is recorded, `tv`, `peep`, `peak`, `ps`, `plateau` or `etco2`
  is above 0, or `fio2` is at least 22 %. `sofa_resp` gives 3 or 4 points only in time steps with
  ventilation, and it uses `vent_ind` for this. So it differs from ricu, and so do the SOFA scores.
  `supp_o2` is the same as in ricu.
- **Airway on MIMIC:** `airway` is new in pricu. A charted airway comes first. The record "Invasive
  Ventilation" does not say which airway the patient has. A time step that only has this record
  takes the tube that was charted last since this ventilation started, or `other` if there is none.
- **Weight:** ricu's `weight` is the median of the weights recorded in the stay, on MIMIC-IV of the
  admission weight only. pricu takes the mean, and on MIMIC-IV it also reads the daily weights. On
  MIMIC-III it also reads two items for the weight of newborns. ricu leaves out a weight below 1 kg,
  pricu one below 0.3 kg.
- **Length of stay with several stays:** if an admission or a patient has several stays, ricu's
  `los_icu` and `los_hosp` are the length of one of them. pricu adds them up, for `los_hosp` the
  admissions with an ICU stay. Per ICU stay, both give the same.
- **Vasopressors without a weight:** `sofa_cardio` needs the rates of the vasopressors per kg of
  body weight. In ricu, a drug does not count in stays without a weight if the dataset does not give
  the rate per kg. pricu assumes a weight there, only for the score: 70 kg for female, 80 kg for
  male, 75 kg for another or unknown sex, and 3 kg for a newborn, a patient younger than one month.
  Only the MIMIC-III data give the age exactly enough for this. An age of 0, as one in whole years,
  does not count as a newborn. A known weight is always used. On eICU,
  this can be the weight recorded with another infusion of the stay. The rates themselves, such as
  `norepi_rate`, stay missing.
- **Vasopressors given for at least one hour:** `norepi60`, `epi60`, `dopa60` and `dobu60` take the
  highest rate by the minute in ricu. pricu takes the rate at the time step asked for, or the hourly
  one if the step is longer. `sofa_cardio` uses the highest rate of the infusions in the time step,
  as in ricu. On HiRID, it uses the one rate of the step that is described in the next entry.
- **Rates of infusions on HiRID:** a dose on HiRID is the amount since the previous record of the
  same infusion. ricu divides it by the time step, so rates get higher as the step gets shorter, and
  keeps the rate until the next record. pricu divides the dose by the time since the previous record
  and applies the rate to this time, at every time step. Infusions that run at the same time are
  added up, and a step gets the mean over the time in which the drug runs. So for a step that is
  covered in part, rate times step is not the dose.
- **Single doses on HiRID:** a dose given at once is divided by the time step and counts in this step
  only. ricu keeps its rate until the next dose with the same infusion ID. A dose is given at once if
  its `recordstatus` says so (544 or 780), if it has no infusion ID, if it is the only record of its
  infusion, or if the infusion lasts for one minute at most.
- **Times that are not rounded:** ricu always rounds times to the time step. With
  `BinMode.IRREGULAR`, a rate on HiRID has one row for each record of an infusion. It applies until
  the next row and is 0 once nothing runs. A dose given at once lasts for one interval. On the other
  databases, rates are repeated at every interval. Load indicators such as `norepi_ind`,
  `norepi_equiv` and scores with a time step: indicators have no row for the end, and the others
  only combine values of the exact same time.
- **Time zone:** pricu works in UTC throughout. ricu builds the MIMIC-IV patient-level time
  origin as a date in the R session's local time zone (admission and ICU stay origins are
  UTC), so outside UTC it shifts every patient origin by the local offset.
- **Upper limit of C-reactive protein:** pricu leaves out values of `crp` above 2000 mg/L. ricu has
  no upper limit.
- **Wider limits:** ricu leaves out sodium outside 110 to 165 mEq/L and hematocrit outside 15 to
  60 %. The APACHE II score gives points beyond these values. pricu takes 90 to 200 mEq/L and 10
  to 80 %.
- **Limits of temperature:** ricu leaves out temperature outside 32 to 42 °C, pricu outside 28 to
  44 °C. The APACHE II score gives points beyond ricu's limits.
- **Limit of height:** ricu leaves out heights above 230 cm, pricu those above 250 cm.
- **Limits that ricu lacks:** pricu has an upper limit for `alp`, `alt`, `ast`, `ck`, `tnt`, `tri`
  and `pt`, and both limits for `inr_pt`, `hbco` and `bnd`.
- **Antibiotics:** ricu's `abx` is `abx_ind` in pricu, and `susp_inf` and `sep3` use it. `abx_ind`
  reads all types of antibiotics, also ointments, eye, ear and nose drops, and it has many names
  that ricu's lists lack, such as ceftriaxone, meropenem and linezolid on MIMIC. On eICU, it also
  reads the drugs that the patient took before the admission. The pastes and drinks for the
  decontamination of the gut on AmsterdamUMCdb stay out.
- **Drugs that are no antibiotics:** ricu's `abx` also reads infusions such as acyclovir and
  fluconazole on MIMIC, and Salofalk (mesalazine) and Topamax (topiramate) on HiRID. `abx_ind`
  leaves them out.
- **Time of the antibiotics:** a prescription on MIMIC-III has a day, but no time. ricu's `abx`
  takes noon, `abx_ind` the start of the day. On eICU and SICdb, `abx_ind` holds from the start of
  an order to its stop, ricu's `abx` only at the start.
- **Concepts beyond ricu:** pricu adds 88 concepts that ricu 0.6.3's dictionary lacks. They
  come from the harmonization work done in the development of ICareFM, an intensive care
  foundation model ([Burger et al., 2026](https://doi.org/10.1101/2025.07.25.25331635)).
  Please also cite this preprint (listed in `CITATION.cff`). Most of them
  extend the support for laboratory values, hemodynamic monitoring, ventilator settings,
  drug rates and treatments, including indicators for drug classes and blood products. Five
  follow the ricu extensions of the benchmark YAIB
  ([YAIB-cohorts](https://github.com/rvandewater/YAIB-cohorts)): ICU and hospital mortality
  (`death_icu`, `death_hosp`), `ethnic`, `hospital_id` and `urine_rate`. Not every dataset
  has items for each of them. On MIMIC-III, `cvp` and `icp` read the items of both charting
  systems, CareVue and MetaVision.
- **Year of admission:** `year` is one of these concepts. It is exact for SICdb, and for eICU it
  is the year of the hospital discharge. MIMIC-IV gives each patient a group of three years and
  AmsterdamUMCdb a group of seven. `year` is the middle of the group, for MIMIC-IV plus the
  years up to the admission. MIMIC-III and HiRID do not give the year.
- **SICdb items that ricu lacks:** `adm` (from the referring unit), `los_icu`, `death`, `crp`,
  `etco2`, `hbco`, `methb`, `hba1c` and `cort`, and, from SICdb 1.0.8 on, `rass`, `inr_pt` and
  high-flow oxygen in `fio2`. As ricu does for AmsterdamUMCdb, `death` counts a death less
  than 72 hours after the ICU stay. For SICdb, `death_icu` is the same as `death`.
  Only stays with a time of death have a row. At the patient level, `death` is true if it is for
  any of the patient's stays.
- **More SICdb items than ricu:** `hr` also reads the heart rate from the arterial line. `lact`,
  `cai` and `be` also read the central laboratory. `basos`, `eos`, `lymph` and `neut` also use the
  absolute counts, as a share of `wbc`.
- **SICdb items that pricu leaves out:** ricu reads `pt` from item 598. SICdb 1.0.6 labels it as
  the thrombin time ("Thrombinzeit"). 1.0.8 labels it PT, but with the LOINC code of the thrombin
  time (3243-3). ricu reads `rdw` from item 3319, which is not in SICdb's reference table. Neither
  concept is available for SICdb in pricu. `bicar` does without item 667, the standard bicarbonate.
- **Not in ricu,** and so covered by pricu's own tests only: `n_workers`, the MEDS export,
  OMOP links and the exclusion helpers ({func}`~pricu.apply_exclusions`).

## Validation

The harness in
[`tests/comparison/`](https://github.com/ratschlab/pricu/blob/main/tests/comparison/README.md)
compares pricu with CRAN ricu 0.6.3 on the same raw data. It patches the ten ricu bugs,
the SICdb handling and the magnesium conversion above in memory in the R process and can also compare against
stock ricu. Where pricu defines a concept or its items in another way (see above), the harness
gives ricu pricu's definition, and `median_low` as an aggregate. For these concepts the comparison
tests how they are computed, not the choice of the definition. It runs every R process with `TZ=UTC`, so the reference does not depend on the
machine's time zone (see *Time zone* above).

ricu has no notion of dataset versions. pricu's data-source configurations for MIMIC-IV 2.2 and
3.1 differ only in the download address and the expected row counts. ricu uses these two only to
download the files and to warn after an import, not to load concepts. The concept dictionary has
no entries for one MIMIC-IV version either. Some item lists of the concepts beyond ricu were
widened for MIMIC-IV 3.1, such as the insurance categories and the items of a fluid indicator,
and they work on 2.2 as well. So the same ricu configuration reads both versions, and the
harness needs no patch for either. SICdb 1.0.8 adds columns and items to 1.0.6 and corrects some
values. The harness gives ricu the new items when the raw files are of 1.0.8. Each comparison
lane holds one version, and the harness patches ricu in memory for that lane. The comparison
covers both versions of both datasets.

Every run writes a comparison record: the dataset version and its checks, the ricu
version and package origin, the patch files and the hash of every patched ricu
function as found in the R process, ricu's data-source configuration checked field by
field against pricu's, and the cache keys of the references (see {doc}`reproduce`).

- **Concept loading** (`load_concept`, one concept and dataset at a time): every compared
  concept/dataset pair passes, each with exactly ricu's set of rows, apart from the grid cap
  (see *Accepted residuals*).
- **Per-stay grids** (`extract_ts`, hourly grids clipped to each ICU stay, one concept at
  a time): every time-varying concept passes, with no failure on any dataset.
- **Concepts beyond ricu:** compared in the same way, with their R definitions added to
  ricu in memory. They need three small extensions of ricu functions, added the same way:
  `list` and `concat` aggregation, a `per_hour` argument for eICU rate units and
  Perl-compatible regular expressions in regex items. ricu's own concepts give the same
  results with these extensions. The added concepts pass on every dataset that defines them.
- **Tolerances:** at most 0.2 % of the values of a concept (at least one) may differ beyond the
  numeric tolerances, on every dataset. IDs (`patient_id`, `admission_id`, `hospital_id`) must be
  equal.
- **Accepted residuals:** `sep3` needs the SOFA score, so it can lack an onset of ricu's that is
  beyond the grid cap (see above). With `max_grid_span=None`, the rows are the same. A few `mews`
  values on MIMIC-III and MIMIC-IV flip at a temperature threshold because of floating-point
  rounding. On AmsterdamUMCdb, isolated `mech_vent` and `vent_window` values differ because a stop
  time is rounded differently.

Concepts that a dataset does not define are skipped. Where ricu returns no data for a
concept, the harness checks that pricu returns none either (no source data) and fails
otherwise.

To run the comparison yourself, on the open demos or on the full datasets, see
{doc}`reproduce`.
