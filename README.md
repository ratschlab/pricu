# pricu

<!-- docs:intro:start -->
Harmonized intensive care unit (ICU) data in Python: a port of the R package
[ricu](https://github.com/eth-mds/ricu).

pricu loads clinical concepts (vital signs, laboratory values, medications, outcomes and
scores such as SOFA) from MIMIC-III, MIMIC-IV, eICU (each with an open demo), HiRID and
AmsterdamUMCdb, with consistent names, units and time handling. It is validated against
ricu 0.6.3 ([details](https://pricu.readthedocs.io/en/stable/ricu.html)) and built on
[Polars](https://pola.rs).
<!-- docs:intro:end -->

**Documentation:** <https://pricu.readthedocs.io>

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

pricu.download_src("mimic_demo")      # ~100 MB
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

pricu includes the concept dictionary and dataset configurations of ricu 0.6.3
(© the ricu authors, GPL-3).
<!-- docs:license:end -->
