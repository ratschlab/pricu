"""Item unit conversions of the concept dictionary that pricu corrects relative to ricu."""

from __future__ import annotations

import polars as pl
import pytest

from pricu.config.loader import load_concept_cfg
from pricu.data.callbacks.registry import parse_callback


@pytest.mark.parametrize("source", ["eicu", "eicu_demo"])
def test_eicu_magnesium_meq_per_l_to_mg_per_dl(source: str) -> None:
    # Magnesium is divalent (24.305 g/mol): 1 mEq/L = 0.5 mmol/L = 1.215 mg/dL, so
    # rows in mEq/L are multiplied by 1.215. ricu divides instead
    # (https://github.com/eth-mds/ricu/issues/81).
    (item,) = load_concept_cfg("mg").items_for_source(source)
    cb = parse_callback(item.callback)
    assert cb is not None
    df = pl.DataFrame({"val": [2.0, 1.6, 2.0], "unit": ["mEq/L", "mEq/L", "mg/dL"]})
    out = cb(df, val_var="val", unit_var="unit")
    assert out is not None
    assert out["val"].to_list() == pytest.approx([2.43, 1.944, 2.0])
    assert out["unit"].to_list() == ["mg/dL", "mg/dL", "mg/dL"]
