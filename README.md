<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo/pricu-wordmark-dark.svg">
    <img src="docs/_static/logo/pricu-wordmark.svg" alt="pricu" height="72">
  </picture>
</h1>

<!-- docs:intro:start -->
Harmonized intensive care unit (ICU) data in Python: a port of the R package
[ricu](https://github.com/eth-mds/ricu).

pricu loads clinical concepts (vital signs, laboratory values, medications, outcomes and
scores such as SOFA) from MIMIC-III, MIMIC-IV, eICU (each with an open demo), HiRID,
AmsterdamUMCdb and SICdb, with consistent names, units and time handling. It is validated against
ricu 0.6.3 ([details](https://pricu.readthedocs.io/en/stable/ricu.html)) and built on
[Polars](https://pola.rs).
<!-- docs:intro:end -->

**Documentation:** <https://pricu.readthedocs.io>

## Data

pricu ships no data. The three demos are open on [PhysioNet](https://physionet.org) and need no
account. The full MIMIC-III, MIMIC-IV, eICU, HiRID and SICdb datasets are on PhysioNet with
credentialed access. AmsterdamUMCdb is requested from
[Amsterdam Medical Data Science](https://amsterdammedicaldatascience.nl/).
[Getting the data](https://pricu.readthedocs.io/en/stable/data.html) links each dataset and
explains access, download and data use.

## Installation

<!-- docs:install:start -->
```bash
pip install pricu
```

pricu needs Python 3.11 or newer and runs on Linux and macOS.
<!-- docs:install:end -->

## Quick start

<!-- docs:quickstart:start -->
Try pricu on the open MIMIC-III demo:

```python
import pricu

pricu.download_src("mimic_demo")
pricu.import_src("mimic_demo")        # CSV -> Parquet, once
src = pricu.attach_src("mimic_demo")

hr = pricu.load_concept("hr", src)    # columns: icustay_id, time, hr
dyn, sta = pricu.extract_ts(["hr", "map", "lact"], src, static=["age", "sex"])
```

More in the [example notebooks](https://github.com/ratschlab/pricu/tree/main/examples/).
<!-- docs:quickstart:end -->

## Citation

<!-- docs:citation:start -->
Please cite pricu: see [`CITATION.cff`](https://github.com/ratschlab/pricu/blob/main/CITATION.cff), or use GitHub's "Cite this repository".
<!-- docs:citation:end -->

## License

<!-- docs:license:start -->
pricu is free software, licensed under the GNU General Public License, version 3
(GPL-3.0); see the `LICENSE` file.
<!-- docs:license:end -->
