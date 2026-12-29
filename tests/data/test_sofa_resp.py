"""Synthetic unit tests for ``sofa_resp`` with an hourly ``vent_ind``."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import polars as pl

from pricu.core.tables import TsTable
from pricu.data.concepts import _resolve_concept_callback

H = timedelta(hours=1)


def _ts(name: str, rows: list[tuple[int, int, Any]], dtype: Any = pl.Float64) -> TsTable:
    df = pl.DataFrame(
        {
            "stay_id": [r[0] for r in rows],
            "charttime": [r[1] * H for r in rows],
            name: [r[2] for r in rows],
        },
        schema={"stay_id": pl.Int64, "charttime": pl.Duration("us"), name: dtype},
    )
    return TsTable(df, id_vars=["stay_id"], index_var="charttime", interval=H)


def _score(pafi: TsTable, vent_ind: TsTable) -> list[tuple[float, int]]:
    out = _resolve_concept_callback("sofa_resp")({"pafi": pafi, "vent_ind": vent_ind})
    df = out.df.sort("stay_id", "charttime")
    hours = (df["charttime"] / H).to_list()
    return list(zip(hours, df["sofa_resp"].to_list(), strict=True))


def test_three_and_four_points_need_ventilation() -> None:
    pafi = _ts("pafi", [(1, 0, 80.0), (1, 1, 80.0), (1, 2, 150.0), (1, 3, 350.0)])
    vent = _ts("vent_ind", [(1, 0, True), (1, 1, False), (1, 3, True), (1, 4, True)], pl.Boolean)
    # hour 2 has no vent_ind row and counts as not ventilated; hour 4 has no pafi
    assert _score(pafi, vent) == [(0.0, 4), (1.0, 2), (2.0, 2), (3.0, 1), (4.0, 0)]


def test_no_ventilation_data() -> None:
    pafi = _ts("pafi", [(1, 0, 80.0), (1, 1, 250.0)])
    assert _score(pafi, _ts("vent_ind", [], pl.Boolean)) == [(0.0, 2), (1.0, 2)]
