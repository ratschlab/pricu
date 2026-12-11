# Getting the data

pricu ships no data. It reads these datasets:

<!-- pricu-generated: sources -->

## Download

`pricu.download_src(source)`, or `pricu download <source>` on the command line, downloads a
PhysioNet source.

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
(<https://amsterdammedicaldatascience.nl/>) and unzip the CSV files into `<data_dir>/aumc/`.

`<data_dir>` is `PRICU_DATA_PATH` or a platform default; see {func}`~pricu.attach_src`.

## Data import

Importing a large table needs temporary disk space in the source directory: up to the size
of the Parquet output, plus that of the CSV for tables not in UTF-8 (AmsterdamUMCdb).

SICdb stores its vital signs as hourly values in `data_float_h` and packs the per-minute
values into one more column, `rawdata`. The concepts use the hourly values, as ricu does.
pricu can also import the per-minute values as a separate table, `data_float_m`, with one
row per minute and the columns `caseid`, `dataid`, `offset` and `val`. It unpacks them as
the data provider's [unpack script](https://github.com/nrodemund/sicdb) does. That script
treats a value stored as zero as no measurement, so a measured zero is dropped as well.
The table is large, so it is imported only on request:

```python
import pricu

pricu.import_src("sic", tables=["data_float_m"])
minutes = pricu.attach_src("sic")["data_float_m"].lazy()
```

## Data use

- Follow the data use agreements of the full datasets and the providers' guidance, e.g. on
  sending data to online services such as AI chat tools. Share raw or imported data (CSV or
  Parquet files) and patient-level results only with people who have approved access.
- **Never paste patient data into GitHub issues, pull requests or discussions.** Describe
  problems with counts, column names, schemas or synthetic examples.
