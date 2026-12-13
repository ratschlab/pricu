# Examples

Notebooks on the open demo datasets (no account needed):

- [`01_mimic_iv_demo.ipynb`](01_mimic_iv_demo.ipynb): download the MIMIC-IV demo, then plot one
  patient, a distribution, a multivariate time series and a two-concept density.
- [`02_concept_across_demos.ipynb`](02_concept_across_demos.ipynb): one concept in the
  MIMIC-III, MIMIC-IV and eICU demos.

Each notebook starts with a short setup: install `pricu[examples]`, then download and import the
demos it uses (first run only). Each demo goes to a folder of its own version, such as
`miiv_demo/v2_2/`, in the pricu data folder: `$PRICU_DATA_PATH` if it is set, otherwise
`~/.local/share/pricu` (Linux) or `~/Library/Application Support/pricu` (macOS).

For maintainers: the notebooks are built from the scripts in [`src/`](src/) (jupytext percent
format). After editing one, `make examples` rebuilds and runs the notebooks; it needs the `dev`
and `examples` extras.
