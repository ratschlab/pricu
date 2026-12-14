# Contributing

Bug reports, fixes, new concepts and new datasets are welcome.

**Never post patient data.** Issues, pull requests, logs and screenshots must not contain
rows or values from MIMIC, eICU, HiRID, AmsterdamUMCdb or any other credentialed dataset,
including the demos. Describe problems with counts, column names and synthetic examples.

## Setup

```bash
git clone https://github.com/ratschlab/pricu.git
cd pricu
pip install -e ".[dev]" pre-commit
pre-commit install
```

## Checks

```bash
pre-commit run --all-files                                   # ruff, mypy, spelling
pytest -m "not (comparison or integration or extensive)"     # unit tests
```

Integration tests run on the open demo datasets:

```bash
pricu download mimic_demo eicu_demo miiv_demo --data-dir ~/pricu_demo_data
PRICU_TEST_DATA=~/pricu_demo_data pytest -m integration
```

The comparison against R ricu needs ricu 0.6.3; see `tests/comparison/README.md`.

## Pull requests

- One topic per pull request, with tests for new behaviour.
- Concepts follow ricu's dictionary format (`src/pricu/config/concept_dict/`). For a new
  concept, state its sources and, if possible, its OMOP concept id.
- A new dataset needs a source configuration (`src/pricu/config/data_sources/<name>/<name>.json`) and item
  mappings for the concepts it covers. Open an issue first to discuss scope and data access.
- Keep docstrings short; the API reference is generated from them.
