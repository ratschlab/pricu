# Getting the data

pricu ships no data. It reads these datasets:

<!-- pricu-generated: sources -->

## Access to the full datasets

PhysioNet grants access to each person, in three steps:

1. Create a PhysioNet account and apply for credentialing under Settings. The PhysioNet team
   reviews the application and may contact a reference. An institutional email address or an
   ORCID profile with your affiliation helps.
2. Complete the free CITI course "Data or Specimens Only Research" (affiliation "Massachusetts
   Institute of Technology Affiliates"). Upload the training report under Settings → Training.
3. Sign the data use agreement on the page of each dataset. Some datasets add their own
   requirements, listed in the "Files" section of the project page.

The review typically takes one to two weeks. Access is personal: each team member needs their
own. See PhysioNet's [CITI course page](https://physionet.org/about/citi-course/) and
[FAQ](https://physionet.org/about/faqs/). The pricu maintainers are not involved in these
procedures and cannot grant access.

## Download

`pricu.download_src(source)`, or `pricu download <source>` on the command line, downloads a
PhysioNet source into its version folder, `<data_dir>/<source>/v<version>/` (see
[Versions](#versions)).

| Source | Access |
|---|---|
| `mimic_demo`, `eicu_demo`, `miiv_demo` | open (ODbL), no account |
| `mimic`, `eicu`, `miiv` | credentialed PhysioNet access and a signed data use agreement for the project |
| `hirid` | as above, plus a separate approval on the HiRID project page |
| `sic` | as above, plus a review of each study by the data contributor (SICdb project page) |
| `aumc` | manual download (see below) |

Credentials are read from `PHYSIONET_USER` / `PHYSIONET_PASSWORD` (or ricu's
`RICU_PHYSIONET_USER` / `RICU_PHYSIONET_PASS`), or prompted for in a terminal.
AmsterdamUMCdb is not on PhysioNet: request access from the data provider
(<https://amsterdammedicaldatascience.nl/>), unzip the CSV files into
`<data_dir>/aumc/v1_0_2/` and run `pricu mark aumc@1.0.2`.

`<data_dir>` is `PRICU_DATA_PATH` or a platform default; see {func}`~pricu.attach_src`.

## Versions

pricu supports one or more versions of each dataset. A **key** names a dataset and a
version: `miiv@3.1`, `miiv@2.2`. `pricu.list_src_versions("miiv")` lists the supported
versions, oldest first. MIMIC-IV is supported in 3.1 and 2.2, SICdb in 1.0.8 and 1.0.6, and
every other dataset in one version, shown in the table above.

`download_src`, `import_src` and `attach_src` take a key (`check_src_fingerprint` and
`mark_src_dir` need one with a version). Concepts and MEDS exports use the version of the
attached source. A plain name such as `"miiv"` means:

| Entry point | Plain name uses |
|---|---|
| `download_src`, `pricu download` | the latest supported version |
| `import_src` | the latest version that is downloaded or partly imported, else the latest imported one |
| `attach_src` | the latest imported version; a {class}`~pricu.SourceVersionWarning` if several are |

One version of a dataset is attached at a time: attaching another version replaces it, once
its folder has passed the checks below. `get_src("miiv@2.2")` raises a `KeyError` if another
version is attached.

A concept can differ between versions. Its items for one version are listed under the key
(`"miiv@3.1": [...]`) and replace those of the plain name for that version; an empty list
means the concept is not available in that version.

**SICdb 1.0.8 and 1.0.6.** Plain `"sic"` stands for 1.0.8, the latest version, once it is
imported. To stay on 1.0.6, use the key `"sic@1.0.6"` in every call. The key chooses the version
of the dataset. The items of a concept come from the installed pricu release, so another release
can also change results on 1.0.6. Besides new content, 1.0.8 corrects invalid values of the time
between the admissions of a patient (`OffsetAfterFirstAdmission`), see the [release
notes](https://physionet.org/content/sicdb/1.0.8/#release-notes) of the provider. The correction
matters for results at the patient level and MEDS exports by patient, not for those at the level
of the ICU stay.

Two more changes do affect the level of the ICU stay. 1.0.8 leaves out invalid cases, and it has
other values for the length of stay (`TimeOfStay`), which pricu uses as the end of the ICU stay.
So `los_icu`, `death`, `death_icu` and the last hours of a grid can differ from 1.0.6.

`rass`, `inr_pt` and `supp_o2_vent` are available for SICdb from 1.0.8 on, and `fio2` then also
covers high-flow oxygen.

### Folders

Each version has its own folder, named after the version with `_` for `.`:

```text
<data_dir>/
  miiv/
    v2_2/    raw files, Parquet files and .pricu_source.json
    v3_1/
  mimic_demo/
    v1_4/
```

Raw files and the imported Parquet files sit side by side in the version folder. Its marker
file, `.pricu_source.json`, names the dataset and version and records the folder's state:

| State | Meaning | Next step |
|---|---|---|
| `downloading` | a download started and has not finished | run the download again (it resumes) |
| `raw` | the raw files are complete | `import_src` |
| `importing` | an import started, or only some tables are imported; finished tables are recorded | `import_src` again (it resumes) |
| `complete` | every table is imported, except those imported only on request | `attach_src` |

A folder with files but no marker, or with a marker pricu cannot read, is not used: pricu
asks you to check it and run `pricu mark` (below). For each imported table the marker keeps
the configured row count, the input rows counted on import, the rows written, the raw files
read (path, size, modification time) and a digest of the table's configuration. The marker
is replaced in one step, never written in part. One download or import runs in a folder at
a time; a second one stops with an error naming the process that holds the lock. The lock
is held by the operating system and ends with its process, so a lock file left by a crashed
import does not block the next one.

pricu never moves, links or deletes your files. The one exception is a link where it writes a
Parquet file or a partition folder: the link is replaced by a real file or folder, and what it
pointed to is not written to.

### Checks

The versions of a dataset share file names, so pricu checks the files against the
configuration of the version:

- **Structure.** Before a table is imported, the header of each raw CSV file (or the schema
  of a raw Parquet file) must hold every configured column, under its name in the raw
  files. Only the header is read. A missing table or column stops the import and cannot be
  overridden. `download_src` runs the same check on the files it fetched.
- **Row counts.** Each table with a configured row count is counted as it is read, before any
  import step changes the number of rows, and before anything is written. A different count
  stops the import: the folder may hold another version. Tables are imported smallest
  first, so this shows early.
- **On attach.** The imported Parquet files must be there, with their columns and the row
  counts the import wrote (read from the file footers).

An import that stops resumes where it stopped. A table counts as done while its raw files,
its configuration and its Parquet files are as recorded; anything else is imported again.

HiRID: entries of one variable with the same time keep the order of the raw files, which
matters for `mech_vent`. pricu 0.1.0 did not ensure this for the import from Parquet files. To
be sure, import this table again: `import_src("hirid", tables=["observations"], force=True)`.

If you know your data is right although a row count differs (for example a corrected
release), accept the counts with `import_src(..., allow_row_count_mismatch=True)` or
`pricu mark KEY --allow-row-count-mismatch`. A {class}`~pricu.SourceVersionWarning` lists
the tables, and the marker records them as accepted for exactly these raw files and this
configuration: new raw files or a changed table configuration are checked again.

Two versions that agree in every column and every counted table cannot be told apart by
these checks; {func}`~pricu.check_src_fingerprint` lists the tables without a count.

### Data outside a version folder, and files placed by hand

Data that sits directly in `<data_dir>/<source>/` is not in a version folder. It may have been
copied there by hand, or written by a pricu before dataset versions. pricu then stops with a
{class}`~pricu.SourceVersionError` that prints the shell commands to move the files into the
version folder and mark it, e.g. for the MIMIC-III demo (`mimic_demo`, version 1.4):

```sh
mkdir <data_dir>/mimic_demo/v1_4
find <data_dir>/mimic_demo -mindepth 1 -maxdepth 1 ! -name 'v[0-9]*' -exec mv {} <data_dir>/mimic_demo/v1_4/ \;
pricu mark mimic_demo@1.4 --data-dir <data_dir>
```

For MIMIC-IV the message lists the commands for 3.1 and for 2.2: the two versions have the
same file names, so check which one you downloaded (the PhysioNet page of the download)
before you move it. If the files are moved into the wrong folder, the row count check of the
import stops it.

Files you placed in a version folder yourself (a manual download, a copy from another
machine) need a marker too: `pricu mark miiv@3.1` (or {func}`~pricu.mark_src_dir`) checks the
folder as above, without reading data rows, and writes the marker with state `raw`,
`importing` or `complete`, depending on which tables are imported. Raw CSV tables are
counted when they are imported. {func}`~pricu.check_src_fingerprint` runs the same checks
and writes nothing.

Files left in `<data_dir>/<source>/` beside version folders are ignored, with a warning.

### Errors

| Message starts with | Cause | What to do |
|---|---|---|
| `The data of '<source>' in ... is not in a version folder` | data outside a version folder | run the printed commands for the right version |
| `... has no marker` / `has a marker pricu cannot read` | files placed by hand, or a damaged marker | check the folder, then `pricu mark KEY` |
| `No imported version of ...` / `... is not imported in ...` | nothing to attach yet | the listed next step per version |
| `Table '...' of KEY has N input rows, the configuration expects M` | another version, or changed data | check the version; else `allow_row_count_mismatch=True` |
| `... does not match the configuration of KEY` | missing tables or columns | check the version and the files |
| `... changed since it was imported` | Parquet files changed after the import | `import_src(KEY, force=True)` |
| `... is being imported by another process` | a running import or download in that folder | wait until it ends |

All of these are {class}`~pricu.SourceVersionError`, a `ValueError`.

### Own configurations

A source configuration of your own, either a single JSON file in a `config_dir` or a
`SourceConfig` without `version`, has no versions. Its data lives
directly in `<data_dir>/<source>/`; the structure and row count checks still run on import.

## Data import

Importing a large table needs temporary disk space in the version folder: up to the size
of the Parquet output, plus that of the CSV for tables not in UTF-8 (AmsterdamUMCdb).

SICdb stores its vital signs as hourly values in `data_float_h` and packs the per-minute
values into one more column, `rawdata`. The concepts use the hourly values, as ricu does.
pricu can also import the per-minute values as a separate table, `data_float_m`, with one
row per minute and the columns `caseid`, `dataid`, `offset` and `val`. It unpacks them as
the data provider's [unpack script](https://github.com/nrodemund/sicdb) does. That script
treats a value stored as zero as no measurement, so a measured zero is dropped as well.
To limit import size, pricu imports this table only on request:

```python
import pricu

pricu.import_src("sic@1.0.8", tables=["data_float_m"])
minutes = pricu.attach_src("sic@1.0.8")["data_float_m"].lazy()
```

## Data use

- Follow the data use agreements of the full datasets and the providers' guidance, e.g. on
  sending data to online services such as AI chat tools. Share raw or imported data (CSV or
  Parquet files) and patient-level results only with people who have approved access.
- **Never paste patient data into GitHub issues, pull requests or discussions.** Describe
  problems with counts, column names, schemas or synthetic examples.
