"""Tests for the comparison of concepts between sources (``pricu distributions``)."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from pricu import __main__ as cli
from pricu.config import changes
from pricu.config.loader import load_concept_dict, load_src_cfg
from pricu.core.tables import IdTable
from pricu.data import distributions, paths
from pricu.data import env as env_mod
from pricu.data.concepts import _filter_bounds, load_concept
from pricu.data.distributions import (
    MAX_LENGTH,
    MIN_STAYS,
    Report,
    Summary,
    _is_available,
    _number,
    _reminder,
    _report,
    _share_outside_limits,
    find_losses,
    find_marks,
    find_sources,
    warnings_for_github,
)
from pricu.data.importer import table_parquet_paths
from pricu.data.marker import new_marker, write_marker

_PACKAGE = Path(distributions.__file__).parents[1]
_N_STAYS = 40


def _numeric(low: float, median: float, high: float, **fields: float | str) -> Summary:
    return Summary("numeric", {"missing": 0.5}, quartiles=[low, median, high], **fields)  # type: ignore[arg-type]


def _shares(kind: str, **shares: float) -> Summary:
    return Summary(kind, shares)


class TestNumericMarks:
    def test_median_outside_all_others(self) -> None:
        summaries = {
            "eicu": _numeric(3, 4, 5),
            "hirid": _numeric(2, 3.5, 6),
            "aumc": _numeric(30, 40, 50),
        }
        assert find_marks("numeric", summaries) == {
            "aumc": {"": "median outside the quartiles of the other databases"}
        }

    def test_median_inside_the_quartiles_of_one(self) -> None:
        summaries = {
            "eicu": _numeric(3, 4, 5),
            "hirid": _numeric(2, 3.5, 6),
            "aumc": _numeric(4, 5.5, 7),
        }
        assert find_marks("numeric", summaries) == {}

    def test_one_of_four_others_may_be_off_in_the_same_way(self) -> None:
        summaries = {
            "eicu": _numeric(3, 4, 5),
            "hirid": _numeric(3, 4, 5),
            "sic@1.0.8": _numeric(3, 4, 5),
            "miiv": _numeric(30, 41, 50),
            "aumc": _numeric(30, 42, 50),
        }
        found = find_marks("numeric", summaries)
        assert found["aumc"] == {"": "median outside the quartiles of 3 of 4 other databases"}
        del summaries["sic@1.0.8"]
        assert find_marks("numeric", summaries) == {}

    def test_median_between_the_others(self) -> None:
        summaries = {
            "eicu": _numeric(1, 1, 1),
            "hirid": _numeric(9, 9, 9),
            "aumc": _numeric(5, 5, 5),
        }
        assert "aumc" not in find_marks("numeric", summaries)

    def test_two_sources_are_not_compared(self) -> None:
        summaries = {"eicu": _numeric(3, 4, 5), "aumc": _numeric(30, 40, 50)}
        assert find_marks("numeric", summaries) == {}

    def test_versions_and_demos_are_no_other_databases(self) -> None:
        summaries = {
            "sic@1.0.6": _numeric(3, 4, 5),
            "sic@1.0.8": _numeric(3, 4, 5),
            "eicu": _numeric(3, 4, 5),
            "eicu_demo": _numeric(30, 40, 50),
        }
        assert find_marks("numeric", summaries) == {}

    def test_error_in_both_mimic_databases(self) -> None:
        summaries = {
            "mimic": _numeric(30, 40, 50),
            "miiv@3.1": _numeric(30, 40, 50),
            "eicu": _numeric(3, 4, 5),
            "hirid": _numeric(3, 4, 5),
        }
        assert find_marks("numeric", summaries).keys() == {"mimic", "miiv@3.1"}

    def test_mimic_demos_are_compared_if_little_else_is_there(self) -> None:
        summaries = {
            "mimic_demo": _numeric(3, 4, 5),
            "miiv_demo": _numeric(30, 40, 50),
            "eicu_demo": _numeric(3, 4, 5),
        }
        assert find_marks("numeric", summaries).keys() == {"miiv_demo"}

    def test_values_outside_the_limits(self) -> None:
        summaries = {
            "eicu": _numeric(3, 4, 5, outside=0.3),
            "hirid": _numeric(3, 4, 5, outside=0.2),
        }
        assert find_marks("numeric", summaries) == {
            "eicu": {"": "30% of the values outside the limits"}
        }

    def test_too_few_stays_are_not_compared(self) -> None:
        few = Summary("numeric", {"missing": 0.99})
        summaries = {"eicu": few, "hirid": _numeric(3, 4, 5), "aumc": _numeric(30, 40, 50)}
        assert find_marks("numeric", summaries) == {}

    def test_a_database_has_one_vote(self) -> None:
        summaries = {
            "sic@1.0.6": _numeric(3, 4, 5),
            "sic@1.0.8": _numeric(3, 4, 5),
            "eicu": _numeric(3, 4, 5),
            "hirid": _numeric(30, 41, 50),
            "aumc": _numeric(30, 42, 50),
        }
        assert find_marks("numeric", summaries) == {}

    def test_newest_version_and_full_database_vote(self) -> None:
        summaries = {
            "sic@1.0.10": _numeric(3, 4, 5),
            "sic@1.0.9": _numeric(30, 40, 50),
            "eicu": _numeric(3, 4, 5),
            "eicu_demo": _numeric(30, 40, 50),
            "aumc": _numeric(30, 40, 50),
        }
        assert "aumc" in find_marks("numeric", summaries)

    @pytest.mark.parametrize(
        ("others", "marked"),
        [
            pytest.param([0.5, 0.2], True, id="the others have values"),
            pytest.param([0.5, 0.2, 0.0], True, id="one of the others is empty, too"),
            pytest.param([0.5, 0.01], False, id="rare in one of the others"),
            pytest.param([0.5, 0.0], False, id="only one other has values"),
        ],
    )
    def test_no_values(self, others: list[float], marked: bool) -> None:
        valued = [Summary("numeric", {"missing": 1 - share}, [3, 4, 5]) for share in others]
        empty = Summary("numeric", {"missing": 1.0}, stays=100)
        summaries = {"aumc": empty, **dict(zip(["eicu", "hirid", "sic"], valued, strict=False))}
        reason = {"aumc": {"": "no values, others for 20–50% of the stays"}}
        assert find_marks("numeric", summaries) == (reason if marked else {})


class TestLosses:
    @staticmethod
    def _of(share: float, stays: int = 100) -> Summary:
        return Summary("numeric", {"missing": 1 - share}, stays=stays)

    def test_clear_fall(self) -> None:
        before = {"eicu": self._of(0.8), "aumc": self._of(0.8), "sic": self._of(0.8)}
        after = {"eicu": self._of(0.0), "aumc": self._of(0.61)}
        assert find_losses(before, after) == {
            "eicu": "values for 0% of the stays, 80% before",
            "sic": "values for 0% of the stays, 80% before",
        }

    def test_few_stays_and_failures(self) -> None:
        before = {"eicu": self._of(0.8, 10), "aumc": self._of(0.8), "sic": Summary("failed")}
        after = {"eicu": self._of(0.0), "aumc": Summary("failed"), "sic": self._of(0.0)}
        assert find_losses(before, after) == {}


class TestShareMarks:
    def test_yes_no(self) -> None:
        summaries = {
            "eicu": _shares("yes/no", missing=0.8, yes=0.2, no=0),
            "hirid": _shares("yes/no", missing=0.7, yes=0.3, no=0),
            "aumc": _shares("yes/no", missing=0, yes=0.3, no=0.7),
        }
        assert find_marks("yes/no", summaries) == {
            "aumc": {"": "no value for 0% of the stays, others 70–80%"}
        }

    def test_difference_up_to_the_threshold(self) -> None:
        summaries = {
            "eicu": _shares("yes/no", missing=0.8, yes=0.2, no=0),
            "hirid": _shares("yes/no", missing=0.7, yes=0.3, no=0),
            "aumc": _shares("yes/no", missing=0.5, yes=0.5, no=0),
        }
        assert find_marks("yes/no", summaries) == {}

    def test_difference_of_exactly_the_threshold(self) -> None:
        summaries = {
            "eicu": _shares("yes/no", missing=0, yes=0.3, no=0.7),
            "hirid": _shares("yes/no", missing=0, yes=0.3, no=0.7),
            "aumc": _shares("yes/no", missing=0, yes=0.55, no=0.45),
        }
        assert find_marks("yes/no", summaries) == {}

    def test_category(self) -> None:
        summaries = {
            "eicu": _shares("category", missing=0, med=0.6, surg=0.4),
            "hirid": _shares("category", missing=0, med=0.5, surg=0.5),
            "aumc": _shares("category", missing=0, med=0.5, other=0.5),
        }
        assert find_marks("category", summaries) == {
            "aumc": {
                "surg": "`surg` for 0% of the stays, others 40–50%",
                "other": "`other` for 50% of the stays, others 0%",
            }
        }

    def test_source_without_any_value(self) -> None:
        summaries = {
            "eicu": _shares("yes/no", missing=0.6, yes=0.4, no=0),
            "hirid": _shares("yes/no", missing=0.7, yes=0.3, no=0),
            "aumc": Summary("numeric", {"missing": 1.0}),  # the kind is unknown without values
        }
        assert find_marks("yes/no", summaries).keys() == {"aumc"}


class TestReminder:
    def test_source_without_a_demo(self) -> None:
        affected = {"hirid@1.1.1", "sic@1.0.8", "eicu@2.0", "eicu_demo@2.0.1"}
        text = _reminder([affected], {"eicu_demo@2.0.1"})
        assert text is not None
        assert "`hirid`, `sic`" in text
        assert "eicu" not in text

    def test_change_that_the_demo_does_not_have(self) -> None:
        text = _reminder([{"eicu@2.0"}], {"eicu_demo@2.0.1"})
        assert text is not None
        assert "`eicu`" in text

    def test_compared_source(self) -> None:
        assert _reminder([{"sic@1.0.6", "sic@1.0.8"}], {"sic@1.0.8"}) is None

    def test_other_version_is_compared(self) -> None:
        text = _reminder([{"sic@1.0.8"}], {"sic@1.0.6"})
        assert text is not None
        assert "`sic@1.0.8`" in text


class TestWarningsForGithub:
    @staticmethod
    def _of(n_marks: int, reminder: str | None = None) -> list[str]:
        marks = [(f"c{i}", f"mark {i}") for i in range(n_marks)]
        return warnings_for_github(Report("", marks, reminder, {}, False))

    def test_format_and_escaping(self) -> None:
        report = Report("", [("hr", "a: 50%\r\nb, c")], None, {"hr": ("a:b,c%/x.json", 7)}, False)
        assert warnings_for_github(report) == [
            "::warning file=a%3Ab%2Cc%25/x.json,line=7,title=Closer look::a: 50%25%0D%0Ab, c"
        ]

    def test_without_a_place(self) -> None:
        assert self._of(1) == ["::warning title=Closer look::mark 0"]

    def test_limit(self) -> None:
        assert len(self._of(10)) == 10
        assert "more" not in self._of(10)[-1]
        lines = self._of(11)
        assert len(lines) == 10
        assert lines[-1].endswith("::2 more marks, see the job summary")

    def test_limit_includes_the_reminder(self) -> None:
        lines = self._of(10, "please")
        assert len(lines) == 10
        assert lines[0] == "::warning title=Not compared here::please"
        assert lines[-1].endswith("::2 more marks, see the job summary")
        assert not self._of(0)


class TestReport:
    def test_too_long_for_a_comment(self) -> None:
        names = [f"concept_{i}" for i in range(2000)]
        usual = dict.fromkeys(names, _numeric(3, 4, 5))
        after = {"eicu": usual, "hirid": usual, "aumc": {**usual, "concept_7": _numeric(8, 9, 10)}}
        text = _report(names, after, None, [], None, {}).markdown
        assert len(text) <= MAX_LENGTH
        assert "Shortened to fit into one comment: the tables only hold marked concepts." in text
        assert "|`concept_7`|" in text
        assert "|`concept_8`|" not in text
        # More marks than fit into the tables
        after["aumc"] = dict.fromkeys(names[:700], _numeric(8, 9, 10))
        text = _report(names, after, None, [], None, {}).markdown
        assert len(text) <= MAX_LENGTH
        assert text.endswith(
            "Shortened to fit into one comment: without tables, the first 100 of 700 marks."
        )
        assert text.count("⚠️") == 100

    def test_long_table_is_collapsed_except_for_marks(self) -> None:
        names = [f"concept_{i}" for i in range(30)]
        usual = dict.fromkeys(names, _numeric(3, 4, 5))
        after = {"eicu": usual, "hirid": usual, "aumc": {**usual, "concept_7": _numeric(8, 9, 10)}}
        text = _report(names, after, None, [], None, {}).markdown
        shown, collapsed = text.split("<details>")
        assert "|`concept_7`|" in shown
        assert "|`concept_8`|" not in shown
        assert "29 numeric concepts without a mark" in collapsed
        assert "|`concept_8`|" in collapsed

    def test_new_mark_and_unchanged_concept(self) -> None:
        good, bad = _numeric(3, 4, 5), _numeric(30, 40, 50)
        before = {key: {"alb": good, "crea": good} for key in ("eicu", "hirid", "aumc")}
        before["eicu"] = {"alb": good, "crea": bad}
        after = {**before, "aumc": {"alb": bad, "crea": good}}
        report = _report(["alb", "crea"], after, before, [], None, {})
        assert report.marks == [
            ("alb", "`alb` in `aumc`: median outside the quartiles of the other databases (new)"),
            ("crea", "`crea` in `eicu`: median outside the quartiles of the other databases"),
        ]
        rows = [line for line in report.markdown.splitlines() if line.startswith("|`")]
        assert [row.split("|")[1:3] for row in rows] == [
            ["`alb`", "before"],
            ["`alb`", "after"],
            ["`crea`", "same"],
        ]

    def test_loss_of_values(self) -> None:
        many, few = (Summary("numeric", {"missing": m}, [3, 4, 5], stays=100) for m in (0.2, 0.9))
        before = {"eicu": {"alb": many}, "aumc": {"alb": many}}
        report = _report(["alb"], {**before, "aumc": {"alb": few}}, before, [], None, {})
        text = "`alb` in `aumc`: values for 10% of the stays, 80% before (new)"
        assert report.marks == [("alb", text)]
        assert "|`alb`|after|4 (3–5), 80%|⚠️ 4 (3–5), 10%|" in report.markdown

    def test_loss_beside_an_old_mark(self) -> None:
        good, bad = _numeric(3, 4, 5, stays=100), _numeric(30, 40, 50, stays=100)
        fewer = Summary("numeric", {"missing": 0.9}, [30, 40, 50], stays=100)
        before = {"eicu": {"alb": good}, "hirid": {"alb": good}, "aumc": {"alb": bad}}
        report = _report(["alb"], {**before, "aumc": {"alb": fewer}}, before, [], None, {})
        assert report.marks[0][1] == (
            "`alb` in `aumc`: values for 10% of the stays, 50% before; "
            "median outside the quartiles of the other databases (new)"
        )

    def test_loss_in_a_category_concept(self) -> None:
        before = {"aumc": {"sex": Summary("category", {"missing": 0, "Male": 1}, stays=100)}}
        after = {"aumc": {"sex": Summary("numeric", {"missing": 1.0}, stays=100)}}
        text = _report(["sex"], after, before, [], None, {}).markdown
        assert "|`sex` missing|after|⚠️ 100|" in text

    def test_removed_concept_is_no_loss(self) -> None:
        before = {"aumc": {"old_name": Summary("numeric", {"missing": 0}, [3, 4, 5], stays=100)}}
        assert _report(["old_name"], {"aumc": {}}, before, [], None, {}).marks == []

    def test_changed_unit(self) -> None:
        old, new = _numeric(3, 4, 5, unit="g/dL"), _numeric(3, 4, 5, unit="g/L")
        before = {"eicu": {"alb": old}, "aumc": {"alb": old}}
        after = {"eicu": {"alb": new}, "aumc": {"alb": new}}
        lines = _report(["alb"], after, before, [], None, {}).markdown.splitlines()
        assert "|`alb`|before|4 (3–5) g/dL, 50%|4 (3–5) g/dL, 50%|" in lines
        assert "|`alb`|after|4 (3–5) g/L, 50%|4 (3–5) g/L, 50%|" in lines

    def test_different_units_of_databases(self) -> None:
        after = {
            "eicu": {"alb": _numeric(3, 4, 5, unit="g/dL")},
            "aumc": {"alb": _numeric(30, 40, 50, unit="g/L")},
            "hirid": {"alb": Summary("numeric", {"missing": 1.0})},
        }
        text = _report(["alb"], after, None, [], None, {}).markdown
        assert "|`alb`|4 (3–5) g/dL, 50%|40 (30–50) g/L, 50%|no values|" in text
        after["aumc"] = {"alb": _numeric(30, 40, 50)}
        text = _report(["alb"], after, None, [], None, {}).markdown
        assert "|`alb`|4 (3–5) g/dL, 50%|40 (30–50), 50%|no values|" in text

    def test_solved_mark_gives_no_warning(self) -> None:
        good, bad = {"alb": _numeric(3, 4, 5)}, {"alb": _numeric(30, 40, 50)}
        before = {"eicu": good, "hirid": good, "aumc": bad}
        report = _report(["alb"], {**before, "aumc": good}, before, [], None, {})
        assert report.marks == []
        assert report.markdown.startswith("**1 concept checked, 0 marked for a closer look.**")
        assert "⚠️ 40 (30–50)" in report.markdown

    def test_first_source_has_no_values(self) -> None:
        after = {
            "aumc": {"sex": Summary("numeric", {"missing": 1.0})},
            "eicu": {"sex": _shares("category", missing=0, Male=1)},
        }
        assert "|`sex` Male|0|100|" in _report(["sex"], after, None, [], None, {}).markdown

    def test_only_a_new_failure_counts(self) -> None:
        good, failed = {"alb": _numeric(3, 4, 5)}, {"alb": Summary("failed")}
        assert _report(["alb"], {"eicu": failed}, None, [], None, {}).failed
        assert _report(["alb"], {"eicu": failed}, {"eicu": good}, [], None, {}).failed
        assert not _report(["alb"], {"eicu": failed}, {"eicu": failed}, [], None, {}).failed


# ---------------------------------------------------------------------------
# With synthetic imports of the three demos
# ---------------------------------------------------------------------------


def _import(root: Path, key: str, filled: dict[str, pl.DataFrame]) -> None:
    """Write a synthetic import: the given columns of some tables, all other tables empty."""
    cfg = load_src_cfg(key)
    assert cfg.version is not None
    folder = paths.version_data_dir(cfg.name, cfg.version, root)
    marker = new_marker(cfg, "complete")
    for name, table in cfg.tables.items():
        if table.import_on_request:
            continue
        data = filled.get(name, pl.DataFrame({c: [] for c in table.ricu_col_names}))
        data = data.select(c for c in table.ricu_col_names if c in data.columns)
        absent = [pl.lit(None).alias(c) for c in table.ricu_col_names if c not in data.columns]
        for i, path in enumerate(table_parquet_paths(folder, table)):
            path.parent.mkdir(parents=True, exist_ok=True)
            data.with_columns(absent).head(0 if i else len(data)).write_parquet(path)
        marker["tables"][name] = {
            "expected": table.num_rows, "observed": len(data), "written": len(data), "accepted": False,
            "inputs": [], "config_digest": "synthetic",
        }  # fmt: skip
    write_marker(folder, marker)


def _import_mimic(root: Path, key: str, stay: str, albumin: list[float], sexes: list[str]) -> None:
    ids = pl.Series(range(1, _N_STAYS + 1))
    day = datetime(2100, 1, 1)
    stays = pl.DataFrame({"subject_id": ids, "hadm_id": ids, stay: ids}).with_columns(
        *(pl.lit(None, pl.Datetime).alias(c) for c in ("dod", "dod_hosp", "dod_ssn", "storetime")),
        *(pl.lit(day).alias(c) for c in ("intime", "admittime")),
        *(pl.lit(day + timedelta(days=2)).alias(c) for c in ("outtime", "dischtime")),
        dob=day - timedelta(days=9999),
        anchor_age=27,
        anchor_year=2100,
        gender=pl.Series(sexes),
    )
    labs = stays.head(len(albumin)).with_columns(
        itemid=50862,
        charttime=day + timedelta(hours=1),
        valuenum=pl.Series(albumin),
        valueuom=pl.lit("g/dL"),
    )
    tables = {"patients": stays, "admissions": stays, "icustays": stays, "labevents": labs}
    _import(root, key, tables)


def _import_eicu(root: Path, albumin: list[float], sexes: list[str]) -> None:
    ids = pl.Series(range(1, _N_STAYS + 1))
    stays = pl.DataFrame({"patientunitstayid": ids, "patienthealthsystemstayid": ids}).with_columns(
        uniquepid=ids.cast(pl.String),
        gender=pl.Series(sexes),
        hospitaladmitoffset=0,
        hospitaldischargeoffset=2880,
        unitdischargeoffset=2880,
    )
    labs = stays.head(len(albumin)).with_columns(
        labname=pl.lit("albumin"),
        labresultoffset=60,
        labresult=pl.Series(albumin),
        labmeasurenamesystem=pl.lit("g/dL"),
    )
    _import(root, "eicu_demo", {"patient": stays, "lab": labs})


@pytest.fixture
def _registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(paths, "_warned", set())
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    saved = dict(env_mod._registry)
    yield
    env_mod._registry.clear()
    env_mod._registry.update(saved)


_USUAL = [3.0, 3.6, 4.0, 4.4] * 5


@pytest.fixture
def data(tmp_path: Path, _registry: None) -> list[str]:
    """Two data directories: the MIMIC demos in one, the eICU demo in the other."""
    a, b = tmp_path / "secret_a", tmp_path / "secret_b"
    mixed = ["F", "M"] * (_N_STAYS // 2)
    _import_mimic(a, "mimic_demo", "icustay_id", _USUAL, mixed)
    _import_mimic(a, "miiv_demo", "stay_id", _USUAL, mixed)
    # Higher values, some of them above the limit of the concept, and one woman.
    _import_eicu(b, [5.0] * 20 + [50.0] * 10, ["Female"] + ["Male"] * (_N_STAYS - 1))
    return [str(a), str(b)]


class TestCommand:
    def test_report(self, data: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        assert cli.main(["distributions", "--data-dir", *data, "--concepts", "alb", "sex"]) == 0
        out, err = capsys.readouterr()
        lines = out.splitlines()
        assert lines[0] == "**2 concepts checked, 2 marked for a closer look.**"
        assert lines[2].startswith(
            "Sources: eicu_demo 2.0.1, miiv_demo 2.2, mimic_demo 1.4. Not found:"
        )
        assert "`hirid`" in lines[2]
        assert (
            "|`alb` g/dL|⚠️ 5 (5–5), 50%, 33% outside limits"
            "|3.8 (3.45–4.1), 50%|3.8 (3.45–4.1), 50%|" in lines
        )
        assert "|`sex` Female|⚠️ 2|50|50|" in lines
        assert "|`sex` Male|⚠️ 98|50|50|" in lines
        assert "Where it compares with the other databases, the error can also be in those." in out
        assert "secret" not in out
        assert "::warning" not in out + err

    def test_warnings_only_on_github(
        self, data: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        assert cli.main(["distributions", "--data-dir", *data, "--concepts", "alb"]) == 0
        out, err = capsys.readouterr()
        assert "::warning" not in out
        assert (
            "::warning title=Closer look::`alb` in `eicu_demo`: 33%25 of the values outside the limits"
            in err.splitlines()
        )

    def test_no_quartiles_of_few_stays(self, tmp_path: Path, _registry: None) -> None:
        _import_eicu(tmp_path, [4.0] * (MIN_STAYS - 1), ["Male"] * _N_STAYS)
        text = distributions.compare(["eicu_demo"], [str(tmp_path)], ["alb"]).markdown
        assert "|`alb` g/dL|few values|" in text

    @pytest.mark.parametrize(
        ("name", "values", "expected"),
        [
            pytest.param("sex", ["F"] * 41, {"missing": 0, "F": 1}, id="stay without a window"),
            pytest.param("alb", [1.0] * 9 + [float("nan")], {"missing": 1 - 9 / 40}, id="nan"),
        ],
    )
    def test_shares_of_the_stays_with_a_window(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        values: list[object],
        expected: dict[str, float],
    ) -> None:
        table = IdTable(pl.DataFrame({"id": range(len(values)), name: values}), id_vars=["id"])
        monkeypatch.setattr(distributions, "load_concept", lambda *_: table)
        stays = pl.DataFrame({"stay": range(40)})
        found = distributions._summarize(name, None, stays)  # type: ignore[arg-type]
        assert found.shares == pytest.approx(expected)
        assert found.quartiles is None

    def test_source_without_stays(self, tmp_path: Path, _registry: None) -> None:
        _import(tmp_path, "eicu_demo", {})
        with pytest.raises(ValueError, match="fewer than 10 stays"):
            distributions.compare(["eicu_demo"], [str(tmp_path)], ["alb"])

    def test_earlier_attachment_is_kept(self, data: list[str]) -> None:
        env = env_mod.attach_src("eicu_demo", data[1])
        distributions.compare([], data, ["alb"])
        assert env_mod.attached_srcs() == {**env_mod.attached_srcs(), "eicu_demo": env}
        assert "miiv_demo" not in env_mod.attached_srcs()
        assert "alb" in load_concept("alb", env).columns

    def test_rows_without_a_value_are_not_within_the_limits(self) -> None:
        values = pl.DataFrame({"alb": [4.0] * 12 + [50.0] * 12 + [None] * 76})
        with _share_outside_limits() as found:
            _filter_bounds(values, "alb", 0, 6)
        assert found == {"alb": 0.5}

    def test_limits_in_older_versions(self) -> None:
        message = "removed %d (%.1f%%) rows due to out-of-range entries in '%s'"
        with _share_outside_limits() as found:
            logging.getLogger("pricu.data.concepts").info(message, 12, 40.0, "alb")
        assert found == {"alb": pytest.approx(0.4)}

    def test_derived_concept_without_any_input(
        self, data: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        known = load_concept_dict()
        assert _is_available("avpu", "eicu_demo@2.0.1", known)
        assert not _is_available("avpu", "sic@1.0.8", known)
        monkeypatch.setattr(distributions, "_is_available", lambda *_: False)
        text = distributions.compare([], data, ["avpu"]).markdown
        assert "Not available in these sources: `avpu`." in text

    def test_concept_that_a_source_lacks(self, data: list[str]) -> None:
        text = distributions.compare([], data, ["hba1c", "levo"]).markdown
        assert "|`hba1c` %|–|no values|no values|" in text
        assert "Not available in these sources: `levo`." in text

    def test_concept_that_fails(
        self, data: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def load(name: str, env: object) -> object:
            raise RuntimeError("a value that must not be shown")

        monkeypatch.setattr(distributions, "load_concept", load)
        assert cli.main(["distributions", "--data-dir", *data, "--concepts", "alb"]) == 1
        out, err = capsys.readouterr()
        assert "Could not be loaded: `alb` (eicu_demo, miiv_demo, mimic_demo)." in out
        assert "must not be shown" not in out + err

    def test_unknown_names(self, data: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        assert cli.main(["distributions", "--data-dir", *data, "--concepts", "nothing"]) == 1
        assert cli.main(["distributions", "hirid", "--data-dir", *data]) == 1
        assert "hirid is not imported" in capsys.readouterr().err
        assert cli.main(["distributions", "--data-dir", *data, "eicu_demo"]) == 1
        assert "no such data directory: eicu_demo" in capsys.readouterr().err

    def test_text_and_identifiers_are_left_out(self, data: list[str]) -> None:
        with pytest.raises(ValueError, match="patient_id"):
            distributions.compare([], data, ["patient_id"])
        tasks = [("eicu_demo@2.0.1", data[1], ["patient_id"])]
        assert distributions.summarize(tasks) == {"eicu_demo@2.0.1": {}}


class TestFindSources:
    def test_newest_version_and_no_demo_beside_its_database(
        self, data: list[str], tmp_path: Path
    ) -> None:
        for key in ("miiv@3.1", "miiv@2.2"):
            _import(tmp_path / key, key, {})
        dirs = [*data, str(tmp_path / "miiv@3.1"), str(tmp_path / "miiv@2.2")]
        found, missing = find_sources([], dirs)
        assert ("miiv@3.1", str(tmp_path / "miiv@3.1")) in found
        assert [key.split("@")[0] for key, _ in found] == ["eicu_demo", "miiv", "mimic_demo"]
        assert "hirid" in missing
        assert "miiv" not in missing
        found, missing = find_sources(["miiv@2.2", "miiv_demo"], dirs)
        assert [key for key, _ in found] == ["miiv@2.2", "miiv_demo@2.2"]
        assert missing == []

    def test_unfinished_import_is_not_used(
        self, tmp_path: Path, _registry: None, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cfg = load_src_cfg("eicu_demo")
        assert cfg.version is not None
        folder = paths.version_data_dir("eicu_demo", cfg.version, tmp_path)
        folder.mkdir(parents=True)
        write_marker(folder, new_marker(cfg, "importing"))
        with pytest.raises(ValueError, match="no source is imported"):
            find_sources([], [str(tmp_path)])
        assert "eicu_demo" in capsys.readouterr().err

    def test_folder_without_an_import(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A configuration without versions resolves to its folder in any state."""
        cfg = load_src_cfg("eicu_demo")
        resolved = paths.ResolvedSrc(cfg, tmp_path, "absent")
        monkeypatch.setattr(distributions, "resolve_src_dir", lambda *_: resolved)
        with pytest.raises(ValueError, match="eicu_demo is not imported"):
            find_sources(["eicu_demo"], [None])


class TestSince:
    def test_source_that_is_new(self, data: list[str]) -> None:
        tasks = [(key, data[1], ["alb"]) for key in ("eicu_demo@2.0.1", "eicu_demo@9", "new")]
        found = distributions._summarize_with(_PACKAGE, tasks)
        assert found.keys() == {"eicu_demo@2.0.1", "eicu_demo@9", "new"}
        assert found["eicu_demo@2.0.1"].keys() == {"alb"}
        assert found["eicu_demo@9"] == found["new"] == {}

    def test_source_that_cannot_be_attached_is_not_new(
        self, tmp_path: Path, capfd: pytest.CaptureFixture[str]
    ) -> None:
        tasks = [("eicu_demo@2.0.1", str(tmp_path), ["alb", "levo"])]
        found = distributions._summarize_with(_PACKAGE, tasks)
        assert found == {"eicu_demo@2.0.1": {"alb": Summary("failed")}}
        assert "eicu_demo@2.0.1 before the change" in capfd.readouterr().err

    def test_failure_of_a_source_that_the_change_leaves_alone(
        self, data: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Whether a failure is old shows only in the earlier revision."""

        def load(name: str, env: env_mod.SourceEnv) -> object:
            raise RuntimeError

        monkeypatch.setattr(distributions, "load_concept", load)
        monkeypatch.setattr(changes, "branch_point", lambda _: "abc")
        monkeypatch.setattr(changes, "export_package", lambda *_: _PACKAGE)
        monkeypatch.setattr(changes, "changed_concepts", lambda *_: {"alb": {"sic@1.0.8"}})
        monkeypatch.setattr(changes, "changed_tables", lambda *_: {"eicu_demo@2.0.1", "sic@1.0.8"})
        report = distributions.compare(["eicu_demo"], data, since="main")
        assert report.failed
        assert "Could not be loaded: `alb` (eicu_demo)." in report.markdown
        assert "before the change" not in report.markdown
        assert "configuration of tables changed for `eicu_demo@2.0.1`. Both" in report.markdown

    def test_change_of_a_unit_conversion(self, data: list[str], tmp_path: Path) -> None:
        """Change a copy of pricu in a git repository and run its command."""
        package = tmp_path / "repo" / "src" / "pricu"
        shutil.copytree(_PACKAGE, package, ignore=shutil.ignore_patterns("__pycache__"))
        path = next(
            p
            for p in (package / "config" / "concept_dict").glob("*.json")
            if '\n    "alb": {' in p.read_text()
        )
        entries = json.loads(path.read_text())
        path.write_text(json.dumps(entries, indent=4))

        def git(*args: str) -> None:
            identity = ["-c", "user.name=test", "-c", "user.email=test"]
            subprocess.run(["git", *identity, *args], cwd=package.parents[1], check=True)

        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "state")
        for source in ("miiv_demo", "sic"):
            entries["alb"]["sources"][source][0]["callback"] = (
                "convert_unit(binary_op(`*`, 0.1), 'g/dL')"
            )
        path.write_text(json.dumps(entries, indent=4))
        done = subprocess.run(
            [sys.executable, "-m", "pricu", "distributions", "--since", "HEAD", "--data-dir", *data],
            env={"PYTHONPATH": str(package.parent), "GITHUB_ACTIONS": "true", "PATH": _path()},
            capture_output=True,
            text=True,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        lines = done.stdout.splitlines()
        assert lines[0] == "**1 concept checked, 1 marked for a closer look.**"
        assert "Before: commit " in done.stdout
        eicu, mimic = "⚠️ 5 (5–5), 50%, 33% outside limits", "3.8 (3.45–4.1), 50%"
        assert f"|`alb` g/dL|before|{eicu}|{mimic}|{mimic}|" in lines
        assert f"|`alb` g/dL|after|{eicu}|⚠️ 0.38 (0.345–0.41), 50%|{mimic}|" in lines
        warnings = [line for line in done.stderr.splitlines() if line.startswith("::")]
        assert len(warnings) == 3
        assert warnings[0].startswith(
            "::warning title=Not compared here::The change also affects `sic`"
        )
        assert warnings[1].startswith("::warning file=src/pricu/config/concept_dict/")
        assert "`miiv_demo`" in warnings[1]
        assert warnings[1].endswith("(new)")
        assert not warnings[2].endswith("(new)")


def test_years_are_shown_in_full() -> None:
    assert [_number(x) for x in (2015, 98.76, 0.01234)] == ["2015", "98.8", "0.0123"]


def _path() -> str:
    git = shutil.which("git")
    assert git is not None
    return str(Path(git).parent)
