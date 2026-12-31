"""Test clipped-grid error reporting with synthetic inputs in the default suite.

If R fails to produce a requested concept, the skip must report R's error
for that concept.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import pytest

from tests.comparison import test_grid_comparison as tgrid

# Synthetic generate_grid_reference.R output: an error line per failed concept,
# then the section's OK line.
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


def test_grid_concepts_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRICU_GRID_CONCEPTS", raising=False)
    assert tgrid._clipped_concepts_for(1.0) == tgrid._CLIPPED_CONCEPTS
    monkeypatch.setenv("PRICU_GRID_CONCEPTS", "mech_vent, dex")
    assert tgrid._clipped_concepts_for(1.0) == ["mech_vent", "dex"]
    assert tgrid._clipped_concepts_for(0.5) == tgrid._CLIPPED_30MIN


def test_grid_key_follows_the_r_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = tgrid._grid_cache_key("mimic_demo")
    script = tmp_path / "grid.R"
    script.write_text(tgrid._GRID_SCRIPT.read_text() + "# changed\n")
    monkeypatch.setattr(tgrid, "_GRID_SCRIPT", script)
    assert tgrid._grid_cache_key("mimic_demo") != before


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


@pytest.mark.parametrize("filled", [0, 1])
def test_grid_without_common_values(filled: int) -> None:
    """Equal rows alone are no comparison: skip without values, fail with values on one side."""
    import polars as pl

    keys = {"stay_id": [1] * 10, "t": list(range(10))}
    values = pl.Series("etco2", [30.0] * filled + [None] * (10 - filled), pl.Float64)
    r = pl.DataFrame(keys).with_columns(pl.lit(None, pl.Float64).alias("etco2"))
    expected = AssertionError if filled else pytest.skip.Exception
    with pytest.raises(expected, match="one side only" if filled else "on either side"):
        tgrid._assert_clipped_match(
            r,
            r.with_columns(values),
            concept="etco2",
            id_vars=["stay_id"],
            index_var="t",
            source="src",
            interval_h=1.0,
            null_tol=0.1,
        )


@pytest.mark.parametrize(
    ("r_map", "py_map", "static", "outcome"),
    [
        (80.0, 80.0, False, None),
        (80.0, None, False, AssertionError),
        (None, None, True, AssertionError),
        (None, None, False, pytest.skip.Exception),
    ],
)
def test_multivariate_continues_after_an_empty_concept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    r_map: float | None,
    py_map: float | None,
    static: bool,
    outcome: type[BaseException] | None,
) -> None:
    """``hr`` has no value. ``map`` and the static table, which differs, are still compared."""
    import polars as pl

    from pricu.core.tables import IdTable, TsTable

    def grid(value: float | None) -> pl.DataFrame:
        schema = {"stay_id": pl.Int64, "t": pl.Int64, "hr": pl.Float64, "map": pl.Float64}
        return pl.DataFrame([[1, 0, None, value], [1, 60, None, value]], schema, orient="row")

    files = {"mv_dyn": grid(r_map)}
    if static:
        files["mv_sta"] = pl.DataFrame({"stay_id": [1], "age": [50.0]})
    meta = {k: {"file": f"{k}.parquet", "id_var": "stay_id", "index_var": "t"} for k in files}
    (tmp_path / "_grid_metadata.json").write_text(json.dumps(meta))
    for key, df in files.items():
        df.write_parquet(tmp_path / f"{key}.parquet")

    dyn = TsTable(
        tgrid._minutes_to_duration(grid(py_map), ["t"]),
        id_vars=["stay_id"],
        index_var="t",
        interval=timedelta(hours=1),
    )
    sta = IdTable(pl.DataFrame({"stay_id": [1], "age": [60.0]}), id_vars=["stay_id"])
    monkeypatch.setattr(tgrid, "GRID_AGREEMENT", [])
    monkeypatch.setattr(tgrid, "attach_src", lambda *args, **kwargs: None)
    monkeypatch.setattr(tgrid, "extract_ts", lambda *args, **kwargs: (dyn, sta))

    with pytest.raises(outcome) if outcome else nullcontext():
        tgrid.test_extract_ts_multivariate_matches_r(
            "mimic_demo",
            grid_r_reference=lambda source, interval_h: tmp_path,
            import_source_for_comparison=lambda source: tmp_path,
        )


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
