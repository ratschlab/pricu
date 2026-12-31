"""Sources with synthetic tables, for tests that load concepts without a dataset."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import polars as pl

from pricu.config.loader import load_src_cfg
from pricu.config.models import ColSpec
from pricu.data.env import clear_env_caches


def _dtype(spec: ColSpec) -> pl.DataType | None:
    # times are read as text and parsed at the import
    return pl.Datetime("us") if spec is ColSpec.DATETIME else spec.to_polars_type()


class _Table:
    def __init__(self, df: pl.DataFrame) -> None:
        self.df = df
        self.schema = dict(df.schema)
        self.columns = df.columns

    def lazy(self) -> pl.LazyFrame:
        return self.df.lazy()


def synthetic_source(name: str, **tables: dict[str, list[Any]]) -> Any:
    """A ``SourceEnv`` stand-in with the config of source *name*.

    Each table has all columns of the config with their types. Those that are not
    given are null.
    """
    # The caches know a source by its folder, and all stand-ins have the same.
    clear_env_caches(name)

    class _Env:
        config = load_src_cfg(name)

        def __getitem__(self, table: str) -> _Table:
            given = tables[table]
            n = len(next(iter(given.values())))
            cols = self.config.tables[table].cols
            schema = {c: _dtype(cfg.spec) for c, cfg in cols.items()}
            return _Table(
                pl.DataFrame({c: given.get(c, [None] * n) for c in schema}, schema=schema)
            )

    return _Env()


ADMIT = datetime(2150, 1, 1)
_HOUR = timedelta(hours=1)
# The table that holds the stays of a source, with one stay of 90 hours.
_STAY: dict[str, dict[str, dict[str, Any]]] = {
    "eicu_demo": {
        "patient": {
            "patientunitstayid": 1,
            "patienthealthsystemstayid": 1,
            "hospitaladmitoffset": 0,
            "unitdischargeoffset": 90 * 60,
            "hospitaldischargeoffset": 90 * 60,
        }
    },
    "hirid": {"general": {"patientid": 1, "admissiontime": ADMIT}},
    "aumc": {
        "admissions": {
            "patientid": 1,
            "admissionid": 1,
            "firstadmittedat": 0,
            "admittedat": 0,
            "dischargedat": 90 * 3_600_000,
        }
    },
    "sic": {
        "cases": {
            "caseid": 1,
            "patientid": 1,
            "icuoffset": 0,
            "timeofstay": 90 * 3600,
            "offsetafterfirstadmission": 0,
        }
    },
    "mimic_demo": {
        "patients": {"subject_id": 1},
        "admissions": {
            "subject_id": 1,
            "hadm_id": 1,
            "admittime": ADMIT,
            "dischtime": ADMIT + 90 * _HOUR,
        },
        "icustays": {
            "subject_id": 1,
            "hadm_id": 1,
            "icustay_id": 1,
            "intime": ADMIT,
            "outtime": ADMIT + 90 * _HOUR,
        },
    },
    "miiv_demo": {
        "patients": {"subject_id": 1},
        "admissions": {
            "subject_id": 1,
            "hadm_id": 1,
            "admittime": ADMIT,
            "dischtime": ADMIT + 90 * _HOUR,
        },
        "icustays": {
            "subject_id": 1,
            "hadm_id": 1,
            "stay_id": 1,
            "intime": ADMIT,
            "outtime": ADMIT + 90 * _HOUR,
        },
    },
}


def one_stay(name: str, **tables: dict[str, list[Any]]) -> Any:
    """A :func:`synthetic_source` with one stay of 90 hours that starts at ``ADMIT``.

    The rows of the tables belong to it, so they need no ids.
    """
    stay = _STAY[name]
    ids = {k: v for table in stay.values() for k, v in table.items() if k.endswith("id")}
    env = synthetic_source(name)
    filled = {table: {k: [v] for k, v in row.items()} for table, row in stay.items()}
    for table, cols in tables.items():
        n = len(next(iter(cols.values())))
        known = env.config.tables[table].cols
        filled[table] = {**{k: [v] * n for k, v in ids.items() if k in known}, **cols}
    return synthetic_source(name, **filled)
