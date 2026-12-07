"""Unit tests for the clipped-grid harness's R error reporting.

Synthetic, no data, no R. Not marked ``comparison``: they run in the default
unit gate. A requested clipped concept that R failed to produce must skip with
R's per-concept error message, not silently.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.comparison import test_grid_comparison as tgrid

# What generate_grid_reference.R prints when two concepts fail (one line per
# concept, then the section's OK line).
_R_STDOUT = (
    "stay_windows ... OK (12 rows)\n"
    "clipped grids ... \n"
    "  clipped__dex ERROR: `win_tbl` objects should be converted to `ts_tbl` "
    "objects using `expand()` before merging\n"
    "\n"
    "  clipped__mech_vent ERROR: " + "x" * 500 + "\n"
    "OK (grid=12 rows)\n"
    "Done.\n"
)


def test_parse_clipped_errors() -> None:
    errors = tgrid._parse_clipped_errors(_R_STDOUT)
    assert set(errors) == {"dex", "mech_vent"}
    assert errors["dex"].startswith("`win_tbl` objects should be converted")
    assert errors["dex"].endswith("before merging")
    assert len(errors["mech_vent"]) == tgrid._CLIPPED_ERROR_MAX_CHARS  # truncated
    assert tgrid._parse_clipped_errors("") == {}
    assert tgrid._parse_clipped_errors(None) == {}


def _skip_reason(tmp_path: Path, concept: str) -> str:
    """Run the clipped test against a reference dir without *concept*."""
    (tmp_path / "_grid_metadata.json").write_text(json.dumps({"stay_windows": {}}))
    with pytest.raises(pytest.skip.Exception) as exc:
        tgrid.test_clipped_grid_matches_r(
            "src",
            concept,
            1.0,
            grid_r_reference=lambda source, interval_h: tmp_path,
            import_source_for_comparison=lambda source: None,
        )
    return str(exc.value)


def test_skip_reason_carries_r_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(tgrid._R_CLIPPED_ERRORS, ("src", 1.0), {"dex": "boom"})
    assert _skip_reason(tmp_path, "dex").endswith("R error: boom")
    assert _skip_reason(tmp_path, "hr").endswith("(no R error reported)")


def test_skip_reason_without_r_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(tgrid._R_CLIPPED_ERRORS, ("src", 1.0), raising=False)
    assert _skip_reason(tmp_path, "dex").endswith("(R grid script not run this session)")


def test_skip_reason_on_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tgrid, "_R_GRID_TIMED_OUT", {("src", 1.0)})
    assert _skip_reason(tmp_path, "dex").endswith("(R grid script timed out)")


def test_grid_agreement_recorded_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every grid comparison records its counts (also when it fails) for the report."""
    import polars as pl

    from tests.comparison import compare_utils as cu
    from tests.comparison import conftest as cconf

    monkeypatch.setattr(cu, "GRID_AGREEMENT", [])
    monkeypatch.setattr(tgrid, "GRID_AGREEMENT", cu.GRID_AGREEMENT)
    monkeypatch.setattr(cconf, "GRID_AGREEMENT", cu.GRID_AGREEMENT)
    keys = {"stay_id": [1] * 10, "t": list(range(10))}
    r = pl.DataFrame(keys | {"hr": [float(v) for v in range(10)]})
    py = pl.DataFrame(keys | {"hr": [0.0, 1.0, 2.5, *[float(v) for v in range(3, 9)], None]})
    tgrid._assert_clipped_match(
        r,
        py,
        concept="hr",
        id_vars=["stay_id"],
        index_var="t",
        source="src",
        interval_h=1.0,
        null_tol=0.5,
        value_tol=0.5,
    )
    with pytest.raises(AssertionError):  # strict tolerances: fails, but is still recorded
        tgrid._assert_clipped_match(
            r,
            py.with_columns(pl.lit(None, dtype=pl.Float64).alias("hr")),
            concept="hr",
            id_vars=["stay_id"],
            index_var="t",
            source="src",
            interval_h=0.5,
            null_tol=0.0,
            value_tol=0.0,
            test="multivariate",
        )
    first, second = cu.GRID_AGREEMENT
    assert (first.cells, first.overlap, first.value_disagree, first.null_disagree) == (10, 9, 1, 1)
    assert (second.test, second.overlap, second.null_disagree) == ("multivariate", 0, 10)
    lines = cconf.grid_agreement_lines()
    assert lines[0].startswith(
        "  [GRID] clipped src/hr @ 1h  cells=10  overlap=9  value_disagree=1"
    )
    assert "multivariate src/hr @ 0.5h" in lines[1]
