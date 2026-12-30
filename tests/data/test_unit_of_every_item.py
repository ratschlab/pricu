"""The unit check of a numeric concept covers every item, whatever its unit column is called."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest

from pricu import load_concept, load_concept_cfg
from pricu.config import list_concepts
from pricu.config.models import ConceptConfig
from pricu.data import concepts
from tests.data.synthetic import synthetic_source

ADMIT = datetime(2150, 1, 1)
H = timedelta(hours=1)


def _source(rate_unit: str, amount_unit: str) -> Any:
    """MIMIC-IV with a rate of drug 1 in the first hour and an amount of drug 2 in the second."""
    return synthetic_source(
        "miiv",
        icustays={
            "subject_id": [1],
            "hadm_id": [1],
            "stay_id": [1],
            "intime": [ADMIT],
            "outtime": [ADMIT + 24 * H],
        },
        inputevents={
            "stay_id": [1, 1],
            "starttime": [ADMIT, ADMIT + H],
            "itemid": [1, 2],
            "rate": [2.0, None],
            "rateuom": [rate_unit, None],
            "amount": [None, 3.0],
            "amountuom": [None, amount_unit],
        },
    )


def _load(
    monkeypatch: pytest.MonkeyPatch, env: Any, callback: str | None = None, **fields: Any
) -> Any:
    item = {"table": "inputevents", "sub_var": "itemid", "index_var": "starttime"}
    cfg = ConceptConfig.model_validate(
        {
            "name": "dose",
            "description": "dose",
            "unit": "mg",
            "sources": {
                "miiv": [
                    {**item, "ids": 1, "val_var": "rate", "unit_var": "rateuom"},
                    {
                        **item,
                        "ids": 2,
                        "val_var": "amount",
                        "unit_var": "amountuom",
                        "callback": callback,
                    },
                ]
            },
            **fields,
        }
    )
    monkeypatch.setattr(concepts, "load_concept_cfg", lambda name, *a, **k: cfg)
    return load_concept("dose", env)


@pytest.mark.parametrize(
    ("rate_unit", "amount_unit", "unexpected"),
    [("mg", "mg", None), ("mcg", "mg", "mcg"), ("mg", "units", "units")],
)
def test_a_wrong_unit_of_any_item_warns(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    rate_unit: str,
    amount_unit: str,
    unexpected: str | None,
) -> None:
    with caplog.at_level("WARNING"):
        out = _load(monkeypatch, _source(rate_unit, amount_unit))
    warnings = [r.getMessage() for r in caplog.records if "not all units" in r.getMessage()]
    assert len(warnings) == (unexpected is not None)
    assert all(f"unexpected: {unexpected} (50.0%)" in w for w in warnings)
    assert out.columns == ["stay_id", "time", "dose"]
    assert out.df["dose"].to_list() == [2.0, 3.0]


def test_the_unit_after_a_conversion_counts(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        out = _load(
            monkeypatch,
            _source("mg", "g"),
            callback="convert_unit(binary_op(`*`, 1000), 'mg', 'g')",
        )
    assert "not all units" not in caplog.text
    assert out.df["dose"].to_list() == [2.0, 3000.0]


@pytest.mark.parametrize("dropped", [[], ["amountuom"]])
def test_a_unit_that_a_callback_sets_is_checked(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, dropped: list[str]
) -> None:
    def add_unit(df: Any, **kwargs: Any) -> Any:
        return df.df.drop(dropped).with_columns(pl.lit("units").alias("unit_var"))

    monkeypatch.setattr("pricu.data.callbacks.parse_callback", lambda text: add_unit)
    with caplog.at_level("WARNING"):
        out = _load(monkeypatch, _source("mg", "mg"), callback="add_unit")
    assert "unexpected: units" in caplog.text
    assert out.columns == ["stay_id", "time", "dose"]


def test_no_unit_column_in_a_concept_without_a_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _load(monkeypatch, _source("mg", "g"), unit=None, **{"class": "lgl_cncpt"})
    assert out.columns == ["stay_id", "time", "dose"]


def test_fixed_units_are_units_of_their_concept() -> None:
    """The unit that an item states in ``unit_val`` is not checked again on loading."""
    for name in list_concepts():
        cfg = load_concept_cfg(name)
        fixed = {i.unit_val for items in (cfg.sources or {}).values() for i in items} - {None}
        assert fixed <= set(concepts._normalize_expected_units(cfg.unit) or fixed), name
