# MEDS export

`export_meds` writes concepts as a [MEDS](https://github.com/Medical-Event-Data-Standard/meds)
0.4 dataset (`data/*.parquet`, `metadata/codes.parquet`, `metadata/dataset.json`).

Install the `meds` extra (`pip install "pricu[meds]"`) for `validate_meds(strict=True)`,
which checks the output against the MEDS schema. The example continues the {doc}`quickstart`.

```python
report = pricu.export_meds(["hr", "map", "sofa", "age", "sex", "death"], src, "out/meds")
report.n_events, report.n_subjects, report.skipped
pricu.validate_meds("out/meds", strict=True)
```

- **Codes** are `PRICU//<concept>` by default; `codes.parquet` lists their units.
  Factor values become part of the code (`PRICU//sex//Male`), and logical concepts are
  written only where TRUE (see `code_prefix`, `max_categories` and `logical`). Windows
  (infusions, ventilation) become a start event with the value and an end event
  `PRICU//<concept>//END`; the start event also carries the window end in `end_time`.
- **Static concepts** are stamped at ICU admission. By default, `sex` gets one null-time
  row per subject (`subject_static`) and `PRICU//ICU_ADMISSION` / `PRICU//ICU_DISCHARGE`
  mark each stay (`stay_events`). `los_icu` is stamped at ICU discharge and `los_hosp` at
  hospital discharge. Every row carries the source's stay id in `stay_id`.
- **Death** (`death`, in-hospital mortality; for AmsterdamUMCdb and SICdb, death less than 72
  hours after the ICU stay) is one event per subject, also written as the reserved code
  `MEDS_DEATH`. It is stamped at the source's death time (eICU: hospital discharge), but never
  before the subject's last ICU admission or discharge.
- **Subjects** are `subject_id` (MIMIC-III, MIMIC-IV), `patientid` (HiRID,
  AmsterdamUMCdb, SICdb) and, on eICU, the hospital stay `patienthealthsystemstayid` (eICU has
  no patient level).
- **Time**: MIMIC-III, MIMIC-IV and HiRID use date-shifted timestamps. eICU,
  AmsterdamUMCdb and SICdb place binned offsets on a synthetic calendar. `dataset.json` (key
  `pricu`) records which applies, with the export parameters. Times are binned in steps of
  `interval` from ICU admission.
- **Dataset version**: `dataset.json` records the version of the attached source as
  `dataset_version` (e.g. `3.1` for `miiv@3.1`). Passing another `dataset_version` raises a
  `ValueError`; a source without versions records the value passed, if any.
- **OMOP**: `codes.parquet` writes each concept's OMOP link: `exact` and `broader` links
  become `parent_codes` (`LOINC/8867-4`); every link is in `omop_concept_id` /
  `omop_match`. ricu's own `omopid` is kept as shipped.
- **Splits**: `splits={"train": 0.8, "tuning": 0.1, "held_out": 0.1}` also writes
  `metadata/subject_splits.parquet`.
- **Values**: numeric values are stored as float32 in `numeric_value`, as MEDS requires. The IDs
  `patient_id`, `admission_id` and `hospital_id` are in the extra int64 column `integer_value`
  instead, because float32 rounds large whole numbers. `codes.parquet` marks them with
  `value_type` = `integer`. pricu 0.1.0 wrote them to `numeric_value`.
- **Memory**: concepts are loaded in batches (`concept_batch_size`).
