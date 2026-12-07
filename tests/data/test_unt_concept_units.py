"""A ``unt_cncpt`` concept converts its values to the concept's unit.

R's ``load_concepts.unt_cncpt()`` (``concept-load.R``) runs
``align_units(res, units(x))`` and then ``filter_bounds()``: every row is
converted from its ``unit_var`` to the concept unit with the *units* package,
and rows whose unit is missing or cannot be converted become ``NA`` and are
removed. ``dex`` (``ml/hr``) is the only ``unt_cncpt`` in the dictionary.
Treated as a ``num_cncpt`` it would not be converted: the rates that
``grp_mount_to_rate`` gives per minute (MIMIC CareVue, HiRID) and the AUMC
``ml/min`` rows would be 1/60 of ricu's, and rows R removes for their unit kept.

All cases run ``load_concept("dex", ...)`` at 1 h on in-memory tables of the
CRAN 0.6.3 sources (admission at 00:00, so offsets are clock minutes).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

import pricu.data.concepts as concepts_mod
from pricu.config.loader import load_concept_cfg, load_src_cfg
from pricu.config.models import ConceptClass
from pricu.core.tables import TsTable
from pricu.data.callbacks.eicu import eicu_dex_med
from pricu.data.concepts import load_concept

H = timedelta(hours=1)
M = timedelta(minutes=1)
ADMIT = datetime(2023, 1, 1)
CV_CALLBACK_DUR = 90  # two chartings 30 min apart: 30 + 60 min (grp_mount_to_rate)


def _mock_env(src: str, tables: dict[str, pl.DataFrame]) -> Any:
    """A SourceEnv stand-in serving in-memory frames (as in test_concepts.py)."""
    cfg = load_src_cfg(src)

    class _Tbl:
        def __init__(self, df: pl.DataFrame) -> None:
            self.df = df

        def lazy(self) -> pl.LazyFrame:
            return self.df.lazy()

    class _Env:
        config = cfg

        def __getitem__(self, key: str) -> _Tbl:
            return _Tbl(tables[key])

    return _Env()


def _table(src: str, name: str, rows: dict[str, list]) -> pl.DataFrame:
    """Frame with every column of the source table; unspecified ones are null."""
    n = len(next(iter(rows.values())))
    cols = load_src_cfg(src).tables[name].ricu_col_names
    return pl.DataFrame({c: rows.get(c, [None] * n) for c in cols})


def _rows(out: TsTable, id_var: str) -> list[tuple[int, int, int, float]]:
    """(id, time minutes, duration minutes, dex) per row, sorted (public names)."""
    df = out.df
    return sorted(
        zip(
            df[id_var].to_list(),
            (df["time"].dt.total_microseconds() // 60_000_000).to_list(),
            (df["duration"].dt.total_microseconds() // 60_000_000).to_list(),
            df["dex"].to_list(),
            strict=True,
        )
    )


def _values(out: TsTable, id_var: str) -> list[float]:
    return [r[3] for r in _rows(out, id_var)]


# ---------------------------------------------------------------------------
# MIMIC-III (mimic_demo): CareVue via grp_mount_to_rate, MetaVision via mimv_rate
# ---------------------------------------------------------------------------


def _icustays() -> pl.DataFrame:
    return pl.DataFrame(
        {"icustay_id": [1, 2, 3], "intime": [ADMIT] * 3, "outtime": [ADMIT + 4 * 24 * H] * 3}
    )


def _cv(rows: Sequence[tuple[int, int, int, int, float, str | None]]) -> pl.DataFrame:
    """CareVue rows (stay, itemid, linkorderid, minute, amount, amountuom)."""
    times = [ADMIT + r[3] * M for r in rows]
    return _table(
        "mimic_demo",
        "inputevents_cv",
        {
            "icustay_id": [r[0] for r in rows],
            "itemid": [r[1] for r in rows],
            "linkorderid": [r[2] for r in rows],
            "charttime": times,
            "storetime": times,
            "amount": [r[4] for r in rows],
            "amountuom": [r[5] for r in rows],
        },
    )


def _mv(
    rows: Sequence[tuple[int, int, int, float | None, str | None, float | None, str | None]],
) -> pl.DataFrame:
    """MetaVision rows (stay, start minute, end minute, rate, rateuom, amount, amountuom)."""
    start = [ADMIT + r[1] * M for r in rows]
    return _table(
        "mimic_demo",
        "inputevents_mv",
        {
            "icustay_id": [r[0] for r in rows],
            "itemid": [220950] * len(rows),
            "starttime": start,
            "endtime": [ADMIT + r[2] * M for r in rows],
            "storetime": start,
            "comments_date": start,
            "rate": [r[3] for r in rows],
            "rateuom": [r[4] for r in rows],
            "amount": [r[5] for r in rows],
            "amountuom": [r[6] for r in rows],
        },
    )


_NO_MV = [(1, 600, 660, 1.0, "mL/hour", 1.0, "ml")]  # filtered out below (itemid 999)


def _load_mimic(cv: pl.DataFrame, mv: pl.DataFrame | None = None) -> TsTable:
    if mv is None:
        mv = _mv(_NO_MV).with_columns(pl.lit(999).alias("itemid"))
    env = _mock_env(
        "mimic_demo", {"inputevents_cv": cv, "inputevents_mv": mv, "icustays": _icustays()}
    )
    out = load_concept("dex", env, interval=H)
    assert isinstance(out, TsTable)
    return out


def test_carevue_rate_converted_to_ml_per_hr() -> None:
    """grp_mount_to_rate gives ml/min at the item's 1 min interval; dex is ml/hr.

    Order 7: 30 + 30 ml charted at 01:10 and 01:40 -> 60 ml over 90 min.
    Order 8: 5 ml charted once -> 1 min. Its itemid 30017 has dex_to_10 factor
    2, but as in R the factor is not applied: grp_mount_to_rate groups by
    (id, linkorderid), so the itemid column is gone when dex_to_10 runs.
    """
    cv = _cv(
        [
            (1, 30016, 7, 70, 30.0, "ml"),
            (1, 30016, 7, 100, 30.0, "ml"),
            (1, 30017, 8, 185, 5.0, "ml"),
        ]
    )
    out = _load_mimic(cv)

    assert _rows(out, "icustay_id") == [
        (1, 60, CV_CALLBACK_DUR, pytest.approx(60.0 / 90.0 * 60.0)),
        (1, 180, 1, pytest.approx(5.0 * 60.0)),
    ]


def test_metavision_rates_unchanged() -> None:
    """Control: MetaVision rates are already per hour (``mL/hour``, ``ml/hour``)."""
    mv = _mv(
        [
            (2, 120, 240, 25.0, "mL/hour", 50.0, "ml"),
            # no rate: mimv_rate gives amount / duration in ml/hour
            (2, 300, 420, None, None, 50.0, "ml"),
        ]
    )
    out = _load_mimic(_cv([(1, 999, 7, 70, 1.0, "ml")]), mv)

    assert _rows(out, "icustay_id") == [
        (2, 120, 120, pytest.approx(25.0)),
        (2, 300, 120, pytest.approx(25.0)),
    ]


def test_row_without_convertible_unit_removed() -> None:
    """R: a missing unit cannot be converted, the value becomes NA, the row is removed.

    MetaVision: a rate without ``rateuom``. CareVue: an order charted in two
    units, where R's ``get_one_unique()`` gives NA (``"NA/min"``).
    """
    mv = _mv(
        [
            (3, 120, 240, 10.0, None, 20.0, "ml"),
            (3, 300, 360, 12.0, "mL/hour", 12.0, "ml"),
        ]
    )
    cv = _cv(
        [
            (3, 30016, 9, 70, 10.0, "ml"),
            (3, 30016, 9, 100, 10.0, "cc"),
        ]
    )
    out = _load_mimic(cv, mv)

    assert _rows(out, "icustay_id") == [(3, 300, 60, pytest.approx(12.0))]


def test_num_cncpt_not_converted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: only a ``unt_cncpt`` converts; a ``num_cncpt`` keeps the item unit.

    R's ``load_concepts.num_cncpt()`` only reports units (``report_set_unit``).
    """
    num_dex = load_concept_cfg("dex").model_copy(update={"class_": ConceptClass.NUM})
    monkeypatch.setattr(concepts_mod, "load_concept_cfg", lambda name, *a, **k: num_dex)
    cv = _cv([(1, 30016, 7, 70, 30.0, "ml"), (1, 30016, 7, 100, 30.0, "ml")])
    out = _load_mimic(cv)

    assert _values(out, "icustay_id") == [pytest.approx(60.0 / 90.0)]


# ---------------------------------------------------------------------------
# HiRID: pharma via grp_mount_to_rate
# ---------------------------------------------------------------------------


def test_hirid_pharma_rate_converted_to_ml_per_hr() -> None:
    """Infusion 5: 30 + 30 ml at 01:10 and 01:40. Infusion 6: 2 ml given once
    (1 min); as on CareVue, its dex_to_10 factor (pharmaid 1000060: 3) is not
    applied after grp_mount_to_rate, in R or in pricu."""
    rows = [(5, 1000022, 70, 30.0), (5, 1000022, 100, 30.0), (6, 1000060, 185, 2.0)]
    times = [ADMIT + r[2] * M for r in rows]
    pharma = _table(
        "hirid",
        "pharma",
        {
            "patientid": [1] * len(rows),
            "infusionid": [r[0] for r in rows],
            "pharmaid": [r[1] for r in rows],
            "givenat": times,
            "enteredentryat": times,
            "givendose": [r[3] for r in rows],
            "doseunit": ["ml"] * len(rows),
        },
    )
    general = _table("hirid", "general", {"patientid": [1], "admissiontime": [ADMIT]})
    env = _mock_env("hirid", {"pharma": pharma, "general": general})
    out = load_concept("dex", env, interval=H)
    assert isinstance(out, TsTable)

    assert _rows(out, "patientid") == [
        (1, 60, CV_CALLBACK_DUR, pytest.approx(60.0 / 90.0 * 60.0)),
        (1, 180, 1, pytest.approx(2.0 * 60.0)),
    ]


# ---------------------------------------------------------------------------
# AUMC: drugitems via aumc_rate (unit = doseunit/doserateunit)
# ---------------------------------------------------------------------------


def test_aumc_rate_units_converted() -> None:
    """``uur`` (hour) and ``dag`` (day) come from the source's ``unit_mapping``.

    ml/uur is unchanged, ml/min x 60, ml/dag / 24; drops per hour
    (``druppel/uur``) and a missing rate unit (``ml/NA`` in R) are removed.
    """
    rows = [
        (60, 10.0, "ml", "uur"),
        (180, 0.5, "ml", "min"),
        (300, 48.0, "ml", "dag"),
        (420, 5.0, "druppel", "uur"),
        (540, 5.0, "ml", None),
    ]
    ms = 60_000
    drugitems = _table(
        "aumc",
        "drugitems",
        {
            "admissionid": [1] * len(rows),
            "itemid": [7254] * len(rows),
            "start": [r[0] * ms for r in rows],
            "stop": [(r[0] + 60) * ms for r in rows],
            "dose": [r[1] for r in rows],
            "doseunit": [r[2] for r in rows],
            "doserateunit": [r[3] for r in rows],
        },
    )
    admissions = _table(
        "aumc", "admissions", {"patientid": [1], "admissionid": [1], "admittedat": [0]}
    )
    env = _mock_env("aumc", {"drugitems": drugitems, "admissions": admissions})
    out = load_concept("dex", env, interval=H)
    assert isinstance(out, TsTable)

    assert _rows(out, "admissionid") == [
        (1, 60, 60, pytest.approx(10.0)),
        (1, 180, 60, pytest.approx(30.0)),
        (1, 300, 60, pytest.approx(2.0)),
    ]


# ---------------------------------------------------------------------------
# eICU: eicu_dex_med (ml/min) and eicu_dex_inf (ml/hr)
# ---------------------------------------------------------------------------


def _eicu_env() -> Any:
    medication = _table(
        "eicu_demo",
        "medication",
        {
            "patientunitstayid": [1],
            "drugname": ["dextrose 50% inj"],
            "dosage": ["25 ml"],
            "drugorderoffset": [60],
            "drugstartoffset": [60],
            "drugstopoffset": [90],
        },
    )
    infusiondrug = _table(
        "eicu_demo",
        "infusiondrug",
        {
            "patientunitstayid": [2],
            "infusionoffset": [120],
            "drugname": ["dextrose 10% (ml/hr)"],
            "drugrate": ["50"],
        },
    )
    return _mock_env("eicu_demo", {"medication": medication, "infusiondrug": infusiondrug})


def test_eicu_dex_values_in_ml_per_hr() -> None:
    """Control: the eICU values are already in ml/hr and stay the same.

    Medication: 25 ml over 30 min -> 25 / 30 * 5 ml/min (R's eicu_dex_med) =
    250 ml/hr. Infusion: 50 ml/hr.
    """
    out = load_concept("dex", _eicu_env(), interval=H)
    assert isinstance(out, TsTable)

    assert _rows(out, "patientunitstayid") == [
        (1, 60, 30, pytest.approx(250.0)),
        (2, 120, 60, pytest.approx(50.0)),
    ]


def test_eicu_dex_med_rate_per_minute() -> None:
    """R's eicu_dex_med: ``val / as.double(dur_var) * 5`` with dur_var in minutes,
    labelled ``ml/min``; the concept converts it to ml/hr. A per-hour value
    under the ``ml/min`` label would be converted a second time."""
    df = pl.DataFrame(
        {
            "dosage": ["25 ml", "1 g"],
            "drugstopoffset": [timedelta(minutes=30), timedelta(minutes=60)],
        }
    )
    out = eicu_dex_med(df, val_var="dosage", dur_var="drugstopoffset")
    assert out is not None

    assert out["unit_var"].to_list() == ["ml/min", "ml/min"]
    assert out["dosage"].to_list() == pytest.approx([25.0 / 30.0 * 5, 1.0 * 2 / 60.0 * 5])
