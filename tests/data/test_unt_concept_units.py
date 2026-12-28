"""Convert ``unt_cncpt`` values to the concept's unit before filtering bounds.

R's ``load_concepts.unt_cncpt()`` in ``concept-load.R`` calls
``align_units(res, units(x))`` before ``filter_bounds()``. Every row is converted
from its ``unit_var`` to the concept unit. Rows whose unit is missing or cannot be
converted become ``NA`` and are removed. Without this step, per-minute rates such as
those from ``grp_mount_to_rate`` would stay 1/60 of ricu's ``ml/hr`` values for ``dex``.

The tests load ``dex`` at 1 h from in-memory source tables. Admission is at 00:00,
so offsets are clock minutes.
"""

from __future__ import annotations

import logging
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
CV_CALLBACK_DUR = 90  # 30 min charting span plus a trailing hour (grp_mount_to_rate)


def _mock_env(src: str, tables: dict[str, pl.DataFrame]) -> Any:
    """Serve in-memory frames through a SourceEnv stand-in."""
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


_NO_MV = [(1, 600, 660, 1.0, "mL/hour", 1.0, "ml")]  # fixture item outside the dex filter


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
    """Convert CareVue's ``ml/min`` rates to ``ml/hr`` for ``dex``.

    ``grp_mount_to_rate`` uses the item interval for a single charting.
    It groups by ``(id, linkorderid)``, dropping ``itemid`` so
    ``dex_to_10`` skips item-specific scaling, as in ricu.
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
    """MetaVision's ``mL/hour`` and ``ml/hour`` rates are in the target unit."""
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
    """Drop rates with missing units, as ricu does.

    MetaVision can lack ``rateuom``. For mixed CareVue units,
    ``get_one_unique()`` yields ``NA``, giving ``"NA/min"``.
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
    """A ``num_cncpt`` keeps the item unit. Only a ``unt_cncpt`` converts.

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
    """Convert HiRID rates to ``ml/hr`` for single and repeated chartings.

    As in ricu, ``grp_mount_to_rate`` drops ``pharmaid`` during grouping,
    so ``dex_to_10`` skips item-specific scaling.
    """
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


@pytest.mark.parametrize(("unit", "warns"), [("mmol/l", False), ("mg/dl", True)])
def test_hirid_units_of_the_variable_table_are_checked(
    unit: str, warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    observations = _table(
        "hirid",
        "observations",
        {
            "patientid": [1],
            "datetime": [ADMIT + H],
            "entertime": [ADMIT + H],
            "variableid": [24000524],
            "value": [2.0],
        },
    )
    variables = _table("hirid", "variables", {"id": [24000524], "unit": [unit]})
    general = _table("hirid", "general", {"patientid": [1], "admissiontime": [ADMIT]})
    env = _mock_env(
        "hirid", {"observations": observations, "variables": variables, "general": general}
    )
    with caplog.at_level(logging.WARNING, logger="pricu"):
        out = load_concept("lact", env, interval=H).df
    assert out.columns == ["patientid", "time", "lact"]
    assert out["lact"].to_list() == [2.0]
    assert any("not all units" in r.getMessage() for r in caplog.records) is warns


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
    """Return both eICU ``dex`` rate paths in ``ml/hr``.

    The per-minute rate from ``eicu_dex_med`` is converted. The hourly rate from
    ``eicu_dex_inf`` stays the same.
    """
    out = load_concept("dex", _eicu_env(), interval=H)
    assert isinstance(out, TsTable)

    assert _rows(out, "patientunitstayid") == [
        (1, 60, 30, pytest.approx(250.0)),
        (2, 120, 60, pytest.approx(50.0)),
    ]


def test_eicu_dex_med_rate_per_minute() -> None:
    """Label ``eicu_dex_med`` rates in ``ml/min`` for concept-level conversion.

    R computes ``val / as.double(dur_var) * 5`` with ``dur_var`` in minutes.
    The concept converts the resulting per-minute rate to ``ml/hr``. A per-hour
    value under the ``ml/min`` label would be converted a second time.
    """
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
