<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo/pricu-wordmark-dark.svg">
    <img src="docs/_static/logo/pricu-wordmark.svg" alt="pricu" height="72">
  </picture>
</h1>

[![CI](https://github.com/ratschlab/pricu/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/ratschlab/pricu/actions/workflows/ci.yaml)
[![Docs](https://readthedocs.org/projects/pricu/badge/?version=latest)](https://pricu.readthedocs.io)
[![PyPI](https://img.shields.io/pypi/v/pricu)](https://pypi.org/project/pricu/)
[![Python](https://img.shields.io/pypi/pyversions/pricu)](https://pypi.org/project/pricu/)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](https://github.com/ratschlab/pricu/blob/main/LICENSE)

<!-- docs:intro:start -->
Harmonized intensive care unit (ICU) data in Python.

pricu loads clinical concepts (vital signs, laboratory values, medications, outcomes and
scores such as SOFA) from MIMIC-III, MIMIC-IV, eICU (each with an open demo), HiRID,
AmsterdamUMCdb and SICdb, with consistent names, units and time handling. It is built on
[Polars](https://pola.rs). pricu ports the R package [ricu](https://github.com/eth-mds/ricu)
and is validated against ricu 0.6.3 ([details](https://pricu.readthedocs.io/en/stable/ricu.html)).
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
If you use pricu, please cite the paper:

> Manuel Burger and Gunnar Rätsch. pricu: a Python interface to harmonized intensive care data. arXiv:2612.31738,
> 2026. https://arxiv.org/abs/2612.31738

```bibtex
@misc{burger2026pricu,
  title         = {pricu: a Python interface to harmonized intensive care data},
  author        = {Burger, Manuel and R{\"a}tsch, Gunnar},
  year          = {2026},
  eprint        = {2612.31738},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DB},
  url           = {https://arxiv.org/abs/2612.31738}
}
```

Please also cite both works that pricu builds on:

- **ricu**, for the concept engine and the original concepts: [Bennett et al., 2023](https://doi.org/10.1093/gigascience/giad041)
- **ICareFM**, for the added concepts: [Burger et al., 2026](https://doi.org/10.1101/2025.07.25.25331635)

[`CITATION.cff`](https://github.com/ratschlab/pricu/blob/main/CITATION.cff) has the full references.
<!-- docs:citation:end -->

## License

<!-- docs:license:start -->
pricu is free software, licensed under the GNU General Public License, version 3
(GPL-3.0); see the `LICENSE` file.
<!-- docs:license:end -->
