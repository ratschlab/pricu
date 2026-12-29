"""Compare the values of concepts between sources (``pricu distributions``).

Every concept is reduced to a few aggregates per source: quartiles for numbers, shares of
stays for yes/no and category concepts. A value that differs clearly from those of the other
databases gets a mark. The mark asks for a closer look and is no error, as patients and care
differ between hospitals. The result is Markdown that fits into a comment on GitHub.

The values before a change are computed by the code of that time, in a second process that
runs this file as a script. It therefore only uses names that older versions of pricu have.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from pricu import __version__
from pricu.config.loader import (
    SourceVersionError,
    list_available_sources,
    list_src_versions,
    load_concept_dict,
    parse_src_key,
    version_tuple,
)
from pricu.config.models import ConceptClass, ConceptConfig
from pricu.data.cohort import stay_windows
from pricu.data.concepts import ConceptUnavailableError, load_concept
from pricu.data.env import SourceEnv, _registry, attach_src, detach_src
from pricu.data.paths import resolve_src_dir, src_data_dir

MIN_STAYS = 10
"""Quartiles and marks need this many stays, or values outside the limits. Fewer say little."""

MIN_OTHERS = 2
"""A comparison needs this many other sources. With one, it is open which of the two is off."""

MAX_OUTSIDE = 0.25
"""Mark a source if the limits of the concept remove more than this share of its values."""

MAX_GAP = 0.25
"""Mark a share of stays that is further than this from the shares of all other databases."""

MAX_LOSS = 0.25
"""Mark a source if a change takes the values from more than this share of its stays with one."""

MAX_ROWS = 20
"""In a longer table, the concepts without a mark are collapsed."""

MAX_MARKS = 100
"""Marks listed in a text that is too long otherwise."""

MAX_LENGTH = 65_536
"""Characters that fit into a comment on GitHub."""

MAX_WARNINGS = 10
"""Warnings that GitHub shows per step of a workflow."""

# Text and identifiers have no distribution to compare.
_SKIPPED = {ConceptClass.CHR, ConceptClass.INTEGER}

_KINDS = {
    "numeric": "Median (quartiles) of the hourly values, and the share of stays with a value.",
    "yes/no": "Share of the stays in %: missing / yes / no.",
    "category": "Share of the stays in %. Over time, a stay can have several categories.",
}
_MARK = "⚠️"


@dataclass
class Summary:
    """Aggregates of one concept in one source."""

    kind: str  # one of _KINDS, or "failed"
    shares: dict[str, float] = field(default_factory=dict)  # of all stays, by category
    quartiles: list[float] | None = None
    outside: float = 0.0  # share of the values that the limits of the concept remove
    unit: str = ""
    stays: int = 0  # all stays of the source


@dataclass
class Report:
    """The result of :func:`compare`."""

    markdown: str
    marks: list[tuple[str, str]]  # concept and message, new marks first
    reminder: str | None
    places: dict[str, tuple[str, int]]  # file and line of each concept
    failed: bool  # whether a concept cannot be loaded that the earlier revision could load


Source = tuple[str, str | None]  # key and data directory
_Task = tuple[str, str | None, Sequence[str]]  # the same and concepts
_Results = dict[str, dict[str, Summary]]  # by source key and concept
_Marks = dict[str, dict[str, str]]  # by source key and row of the table: the reason


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------


def find_sources(
    keys: Sequence[str], data_dirs: Sequence[str | None]
) -> tuple[list[Source], list[str]]:
    """The imported sources in some data directories, each in its newest version.

    Args:
        keys: Source keys. If empty: every database, or its demo if only that is there.
        data_dirs: Data directories. ``None`` stands for the default one.

    Returns:
        The sources, each with its key and data directory, and the databases that are missing.

    Raises:
        SourceVersionError: If a source in *keys* is not imported, or none is.
        ValueError: If a data directory does not exist.
    """
    # On the command line, a source after --data-dir is taken for a directory.
    if absent := [folder for folder in data_dirs if folder and not Path(folder).is_dir()]:
        raise ValueError(f"no such data directory: {', '.join(absent)}")
    found: dict[str, Source] = {}
    missing = []
    for key in keys or list_available_sources():
        hits = []
        for folder in data_dirs:
            try:
                resolved = resolve_src_dir(key, folder, "attach")
            except SourceVersionError as exc:
                if src_data_dir(parse_src_key(key)[0], folder).exists():
                    print(f"pricu: {exc}", file=sys.stderr)
                continue
            if resolved.state == "complete":
                hits.append((version_tuple(resolved.cfg.version or "0"), resolved.cfg.key, folder))
        if hits:
            found[key] = max(hits, key=lambda hit: hit[0])[1:]
        elif keys:
            raise SourceVersionError(f"{key} is not imported in the data directory")
        elif not key.endswith("_demo"):
            missing.append(key)
    if not keys:
        for key in [k for k in found if k.endswith("_demo") and k.removesuffix("_demo") in found]:
            del found[key]
    if not found:
        raise SourceVersionError("no source is imported in the data directory")
    return list(found.values()), missing


def summarize(tasks: Iterable[_Task]) -> _Results:
    """Aggregates of the concepts that each source has.

    Only one concept of one source is in memory at a time.

    Args:
        tasks: For each source its key, its data directory and the names of the concepts.

    Raises:
        ValueError: If a source cannot be attached or has too few stays.
    """
    known = load_concept_dict()
    results: _Results = {}
    for key, data_dir, concepts in tasks:
        found = results[key] = {}
        names = [
            name
            for name in concepts
            if _is_available(name, key, known) and known[name].primary_class not in _SKIPPED
        ]
        if not names:
            continue
        print(f"pricu: reading {key}", file=sys.stderr)
        with _attached(key, data_dir) as env:
            windows = stay_windows(env, id_type=None)
            stays = windows.df.select(stay=windows.id_vars[0]).unique()
            if len(stays) < MIN_STAYS:
                raise ValueError(f"{key} has fewer than {MIN_STAYS} stays")
            for name in names:
                try:
                    found[name] = _summarize(name, env, stays)
                except ConceptUnavailableError:
                    continue
                except Exception as exc:  # the other concepts are still worth showing
                    # The message of an error can hold values.
                    print(f"pricu: {name} of {key}: {type(exc).__name__}", file=sys.stderr)
                    found[name] = Summary("failed")
    return results


def _summarize_earlier(tasks: Iterable[_Task]) -> _Results:
    """:func:`summarize` for the state before a change, which may not have a source yet."""
    results: _Results = {}
    for key, data_dir, concepts in tasks:
        name, version = parse_src_key(key)
        exists = name in list_available_sources()
        if not exists or (version is not None and version not in list_src_versions(name)):
            print(f"pricu: {key} is new", file=sys.stderr)
            results[key] = {}
            continue
        try:
            results |= summarize([(key, data_dir, concepts)])
        except Exception as exc:
            # Messages of pricu itself say what is wrong with the import, others can hold values.
            reason = exc if isinstance(exc, (ValueError, OSError)) else type(exc).__name__
            print(f"pricu: {key} before the change: {reason}", file=sys.stderr)
            known = load_concept_dict()
            names = [n for n in concepts if _is_available(n, key, known)]
            results[key] = {n: Summary("failed") for n in names}
    return results


def _is_available(name: str, key: str, known: dict[str, ConceptConfig]) -> bool:
    """Whether a source has items for a concept or for a part of it."""
    if name not in known:
        return False
    parts = known[name].concepts or []
    return known[name].has_items(*parse_src_key(key)) or any(
        _is_available(part, key, known) for part in parts
    )


@contextmanager
def _attached(key: str, data_dir: str | None) -> Iterator[SourceEnv]:
    """Attach a source, and put back what the caller had attached under its name."""
    name = parse_src_key(key)[0]
    previous = _registry.get(name)
    env = attach_src(key, data_dir)
    try:
        yield env
    finally:
        detach_src(name)
        if previous is not None:
            _registry[name] = previous


def _summarize(name: str, env: SourceEnv, stays: pl.DataFrame) -> Summary:
    with _share_outside_limits() as outside:
        table = load_concept(name, env)
    result = Summary("numeric", {"missing": 1.0}, stays=len(stays))
    if name not in table.columns:
        return result
    # Shares refer to the stays with a time window, as a few others can have values too.
    values = table.df.select(stay=table.id_vars[0], value=name).drop_nulls()
    values = values.join(stays, on="stay", how="semi")
    if values.schema["value"].is_float():
        values = values.filter(pl.col("value").is_finite())
    n_valued = values["stay"].n_unique()
    result.shares["missing"] = 1 - n_valued / len(stays)
    if values.schema["value"] == pl.Boolean:
        result.kind = "yes/no"
        yes = values.filter("value")["stay"].n_unique()
        result.shares |= {"yes": yes / len(stays), "no": (n_valued - yes) / len(stays)}
    elif values.schema["value"] == pl.String:
        result.kind = "category"
        by_category = values.group_by("value").agg(pl.col("stay").n_unique() / len(stays))
        result.shares |= dict(by_category.sort("value").iter_rows())
    else:
        result.outside = outside.get(name, 0.0)
        result.unit = (table.units or {}).get(name, "")
        if n_valued >= MIN_STAYS:
            quartiles = [values["value"].quantile(q, "linear") for q in (0.25, 0.5, 0.75)]
            result.quartiles = [float(q) for q in quartiles if q is not None]
    return result


@contextmanager
def _share_outside_limits() -> Iterator[dict[str, float]]:
    """Collect, by concept, the share of values that the loader removes as out of range."""
    shares: dict[str, float] = {}

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            args: Any = record.args
            if "out-of-range" in str(record.msg):
                n_removed, percent, concept = args
                # Older versions only log the share of all rows, also of those without a value.
                n_values = getattr(record, "n_values", 100 * n_removed / percent)
                if n_removed >= MIN_STAYS:
                    shares[concept] = n_removed / n_values

    logger = logging.getLogger("pricu.data.concepts")
    handler, level = Handler(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield shares
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


# ---------------------------------------------------------------------------
# Marks
# ---------------------------------------------------------------------------


def find_marks(kind: str, summaries: dict[str, Summary]) -> _Marks:
    """Why the values of a source need a closer look, compared with the other sources.

    Args:
        kind: Kind of the concept: ``"numeric"``, ``"yes/no"`` or ``"category"``.
        summaries: The aggregates of the concept by source key.

    Returns:
        Source key to row of the table to reason. A row is a category, or ``""``.
    """
    usable = {key: s for key, s in summaries.items() if s.kind != "failed"}
    valued = {key: s for key, s in usable.items() if s.shares["missing"] < 1}
    medians = {key: s.quartiles for key, s in usable.items() if s.quartiles}
    marks: _Marks = {}
    for key, summary in usable.items():
        if kind != "numeric":
            reasons = _share_reasons(kind, summary, [usable[k] for k in _others(key, usable)])
        elif summary.outside > MAX_OUTSIDE:
            reasons = {"": f"{_percent(summary.outside)}% of the values outside the limits"}
        elif summary.quartiles:
            reasons = _median_reason(
                summary.quartiles[1], [medians[k] for k in _others(key, medians)]
            )
        elif key not in valued:
            reasons = _empty_reason(summary, [valued[k] for k in _others(key, valued)])
        else:
            reasons = {}
        if reasons:
            marks[key] = reasons
    return marks


def find_losses(before: dict[str, Summary], after: dict[str, Summary]) -> dict[str, str]:
    """The sources with a value for clearly fewer stays after a change, and what was lost."""
    losses = {}
    for key, earlier in before.items():
        later = after.get(key) or Summary("numeric", {"missing": 1.0})
        if "failed" in (earlier.kind, later.kind):
            continue
        was, now = 1 - earlier.shares["missing"], 1 - later.shares["missing"]
        if was * earlier.stays >= MIN_STAYS and now < (1 - MAX_LOSS) * was:
            losses[key] = f"values for {_percent(now)}% of the stays, {_percent(was)}% before"
    return losses


def _others(key: str, keys: Iterable[str]) -> list[str]:
    """The sources to compare *key* with.

    A database has one vote: that of its newest version, or of its demo if only that is there.
    MIMIC-III and MIMIC-IV come from the same hospital and share much of their configuration.
    They only count for each other if fewer than two further databases are left.
    """

    def database(k: str) -> str:
        return parse_src_key(k)[0].removesuffix("_demo")

    def hospital(k: str) -> str:
        return "mimic" if database(k).startswith("miiv") else database(k)

    def rank(k: str) -> tuple[bool, tuple[int, ...]]:
        name, version = parse_src_key(k)
        return not name.endswith("_demo"), version_tuple(version or "0")

    voters = {database(k): k for k in sorted(keys, key=rank) if database(k) != database(key)}
    others = list(voters.values())
    elsewhere = [k for k in others if hospital(k) != hospital(key)]
    others = elsewhere if len({hospital(k) for k in elsewhere}) >= MIN_OTHERS else others
    return others if len(others) >= MIN_OTHERS else []


def _empty_reason(summary: Summary, others: list[Summary]) -> dict[str, str]:
    """Mark a source without any value if some are likely from the shares of the others."""
    shares = sorted(1 - other.shares["missing"] for other in others)
    if not shares or shares[0] * summary.stays < MIN_STAYS:
        return {}
    return {"": f"no values, others for {_span(shares)}% of the stays"}


def _median_reason(median: float, others: list[list[float]]) -> dict[str, str]:
    """Mark a median beyond all other medians that hardly any other source has as typical."""
    if not others or min(o[1] for o in others) <= median <= max(o[1] for o in others):
        return {}
    off = sum(not low <= median <= high for low, _, high in others)
    # With four or more others, one of them may be off in the same way.
    if len(others) - off > len(others) // 4:
        return {}
    some = "the" if off == len(others) else f"{off} of {len(others)}"
    return {"": f"median outside the quartiles of {some} other databases"}


def _share_reasons(kind: str, summary: Summary, others: list[Summary]) -> dict[str, str]:
    """Mark a share of stays that is far from the shares of all others."""
    if not others:
        return {}
    gaps: dict[str, tuple[float, str]] = {}
    for label in dict.fromkeys(name for s in (summary, *others) for name in s.shares):
        share = summary.shares.get(label, 0.0)
        rest = sorted(other.shares.get(label, 0.0) for other in others)
        gap = max(rest[0] - share, share - rest[-1])
        if gap > MAX_GAP + 1e-9:  # not for a rounding error
            what = "no value" if label == "missing" else f"`{label}`"
            reason = f"{what} for {_percent(share)}% of the stays, others {_span(rest)}%"
            gaps[label] = (gap, reason)
    if kind == "yes/no" and gaps:  # one cell holds all three shares
        return {"": max(gaps.values())[1]}
    return {label: reason for label, (_, reason) in gaps.items()}


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def compare(
    keys: Sequence[str] = (),
    data_dirs: Sequence[str] = (),
    concepts: Sequence[str] | None = None,
    since: str | None = None,
) -> Report:
    """Compare concepts between sources, and with an earlier revision if *since* is given.

    Args:
        keys: See :func:`find_sources`.
        data_dirs: See :func:`find_sources`. If empty: the default data directory.
        concepts: Concept names. ``None``: the concepts that the change since *since* affects,
            or all.
        since: Git revision to compare with. The values "before" are those of the commit where
            the working tree branched off it.

    Raises:
        ValueError: If a source, a concept or the revision does not exist.
    """
    # Not at the top: older versions, which may run this file as a script, lack the module.
    from pricu.config import changes

    known = load_concept_dict()
    before: _Results | None = None
    affected: dict[str, set[str]] = {}
    places: dict[str, tuple[str, int]] = {}
    tables: set[str] = set()
    state = f"pricu {__version__}, commit {changes.current_commit() or 'unknown'}."
    with tempfile.TemporaryDirectory() as folder:
        if since is not None:
            commit = changes.branch_point(since)
            state += f" Before: commit {commit}."
            old, new = changes.export_package(commit, Path(folder)), Path(__file__).parents[1]
            affected, places = changes.changed_concepts(old, new), changes.concept_lines(old, new)
            tables = changes.changed_tables(old, new)
        choice = {n for n, spec in known.items() if spec.primary_class not in _SKIPPED}
        choice |= affected.keys() - known.keys()  # removed concepts
        if concepts is None:
            # A leading underscore marks parts of other concepts.
            names = sorted(n for n in choice if n[0] != "_" and (since is None or n in affected))
        elif unknown := set(concepts) - choice:
            raise ValueError(f"no concepts, or concepts of text: {', '.join(sorted(unknown))}")
        else:
            names = sorted(set(concepts))
        sources, missing = find_sources(keys, data_dirs or [None])
        after = summarize((*source, names) for source in sources)
        if since is not None:
            # The state before is only computed where the configuration makes a difference, or
            # where a concept fails now. Concepts that the caller names may differ for other
            # reasons.
            def is_asked(name: str, key: str) -> bool:
                now = after[key].get(name)
                changed = concepts is not None or key in affected[name]
                return changed or (now is not None and now.kind == "failed")

            before = _summarize_with(
                old, [(key, dir_, [n for n in names if is_asked(n, key)]) for key, dir_ in sources]
            )
            for key, found in before.items():
                found |= {n: s for n, s in after[key].items() if not is_asked(n, key)}

    versions = (parse_src_key(key) for key in after)
    listed = ", ".join(f"{name} {version or ''}".strip() for name, version in versions)
    facts = [f"Sources: {listed}.{f' Not found: {_listed(missing)}.' if missing else ''}", state]
    if tables := tables & after.keys():
        facts += [
            "",
            f"The configuration of tables changed for {_listed(sorted(tables))}. Both states read "
            "the tables as they are imported now, so a change of the import itself does not show.",
        ]
    reminder = _reminder([affected.get(name, set()) for name in names], set(after))
    return _report(names, after, before, facts, reminder, places)


def _summarize_with(package: Path, tasks: Sequence[_Task]) -> _Results:
    """:func:`summarize` with another version of the package, in a process of its own."""
    done = subprocess.run(
        [sys.executable, "-P", __file__],
        input=json.dumps(tasks),
        env={**os.environ, "PYTHONPATH": str(package.parent)},
        stdout=subprocess.PIPE,
        text=True,
    )
    if done.returncode:
        raise ValueError("the concepts cannot be loaded with the earlier revision, see above")
    return {
        key: {name: Summary(**summary) for name, summary in found.items()}
        for key, found in json.loads(done.stdout).items()
    }


def _reminder(affected: list[set[str]], compared: set[str]) -> str | None:
    """Name the databases that a change affects but that are not compared.

    A demo stands for its database if the change affects both.

    Args:
        affected: The keys of the sources that each concept is affected for.
        compared: The keys of the sources in the comparison.
    """
    names = {parse_src_key(key)[0] for key in compared}
    left = set()
    for keys in affected:
        covered = {parse_src_key(key)[0] for key in keys & compared}
        for key in keys:
            name = parse_src_key(key)[0]
            if not name.endswith("_demo") and not {name, f"{name}_demo"} & covered:
                left.add(key if name in names else name)
    if not left:
        return None
    return (
        f"The change also affects {_listed(sorted(left))}, not compared here. Please run "
        "`pricu distributions --since main` where the data are available and add the result to "
        "the pull request."
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


@dataclass
class _Section:
    """One concept in the table of its kind."""

    kind: str
    rows: list[list[str]]
    marked: bool


def _report(
    names: list[str],
    after: _Results,
    before: _Results | None,
    facts: list[str],
    reminder: str | None,
    places: dict[str, tuple[str, int]],
) -> Report:
    known = load_concept_dict()
    sources = [parse_src_key(key)[0] for key in after]
    titles = {k: s if sources.count(s) == 1 else k for k, s in zip(after, sources, strict=True)}
    sections: list[_Section] = []
    marks: list[tuple[bool, str, str]] = []
    absent: list[str] = []
    failed: list[str] = []
    failed_before: list[str] = []
    newly_failed = False
    for name in names:
        now = {key: found[name] for key, found in after.items() if name in found}
        then = {key: found[name] for key, found in (before or {}).items() if name in found}
        broken = [key for key, s in now.items() if s.kind == "failed"]
        broken_before = [key for key, s in then.items() if s.kind == "failed"]
        for keys, names_ in ((broken, failed), (broken_before, failed_before)):
            if keys:
                names_.append(f"`{name}` ({', '.join(titles[key] for key in keys)})")
        newly_failed |= any(key not in broken_before for key in broken)
        kind = _kind_of([*now.values(), *then.values()])
        if kind is None:
            absent += [] if now else [name]
            continue
        now_marks, then_marks = find_marks(kind, now), find_marks(kind, then)
        # A concept that is removed on purpose loses its values, too.
        losses = find_losses(then, now) if name in known else {}
        for key, loss in losses.items():
            row = "missing" if kind == "category" else ""
            reasons = now_marks.setdefault(key, {})
            reasons[row] = "; ".join(filter(None, [loss, reasons.get(row)]))
        for key, reasons in now_marks.items():
            new = before is not None and (key not in then_marks or key in losses)
            text = f"`{name}` in `{titles[key]}`: {'; '.join(reasons.values())}{' (new)' * new}"
            marks.append((not new, name, text))
        states = {"after": (now, now_marks)}
        if before is not None:
            states = {"before": (then, then_marks), **states}
        sections.append(_Section(kind, _rows(name, kind, list(after), states), bool(now_marks)))

    marks.sort(key=lambda mark: mark[0])
    n_marked = len({name for _, name, _ in marks})
    intro = [
        f"**{len(sections)} concept{'s' * (len(sections) != 1)} checked, "
        f"{n_marked} marked for a closer look.**",
        "",
        *facts,
    ]
    if reminder:
        intro += ["", f"**{reminder}**"]
    if absent:
        intro += ["", f"Not available in these sources: {_listed(absent)}."]
    if failed:
        intro += ["", f"Could not be loaded: {', '.join(failed)}."]
    if failed_before:
        intro += ["", f"Could not be loaded before the change: {', '.join(failed_before)}."]
    head = ["Concept", *([""] if before is not None else []), *titles.values()]
    return Report(
        _shortened(intro, [f"- {_MARK} {text}" for _, _, text in marks], sections, head),
        [(name, text) for _, name, text in marks],
        reminder,
        places,
        newly_failed,
    )


def _shortened(
    intro: list[str], marks: list[str], sections: list[_Section], head: list[str]
) -> str:
    """The text with all tables or, if it is too long for a comment, with fewer of them."""
    marked = [section for section in sections if section.marked]
    if marks:
        what = "A mark asks for a closer look and is no error in itself. Where it compares with "
        intro = [*intro, "", f"{what}the other databases, the error can also be in those.", ""]
    note = "\nShortened to fit into one comment: "
    rest = f", the first {MAX_MARKS} of {len(marks)} marks" * (len(marks) > MAX_MARKS)
    for lines in (
        [*intro, *marks, *_tables(sections, head)],
        [*intro, *marks, f"{note}the tables only hold marked concepts.", *_tables(marked, head)],
        [*intro, *marks[:MAX_MARKS], f"{note}without tables{rest}."],
    ):
        text = "\n".join(lines)
        if len(text) <= MAX_LENGTH:
            break
    return text


def _tables(sections: list[_Section], head: list[str]) -> list[str]:
    def table(chosen: list[_Section]) -> list[str]:
        rows = [head, ["---"] * len(head), *(row for section in chosen for row in section.rows)]
        return [f"|{'|'.join(row)}|" for row in rows]

    lines = []
    for kind, legend in _KINDS.items():
        here = [section for section in sections if section.kind == kind]
        marked, rest = ([s for s in here if s.marked is state] for state in (True, False))
        if here:
            lines += ["", f"### {kind.capitalize()} concepts", "", legend, ""]
        if sum(len(section.rows) for section in here) <= MAX_ROWS:
            lines += table(marked + rest) if here else []
            continue
        lines += [*table(marked), ""] if marked else []
        if rest:
            title = f"<summary>{len(rest)} {kind} concepts without a mark</summary>"
            lines += [f"<details>{title}", "", *table(rest), "", "</details>"]
    return lines


def _kind_of(summaries: list[Summary]) -> str | None:
    """The kind of a concept. A source without any value does not know it."""
    usable = [s for s in summaries if s.kind != "failed"]
    usable.sort(key=lambda s: s.shares["missing"] == 1)
    return usable[0].kind if usable else None


def _rows(
    name: str,
    kind: str,
    keys: list[str],
    states: dict[str, tuple[dict[str, Summary], _Marks]],
) -> list[list[str]]:
    """The rows of a concept: one, or one per category, each before and after a change."""
    summaries = [s for found, _ in states.values() for s in found.values()]
    units = {s.unit for s in summaries if s.quartiles} or {s.unit for s in summaries if s.unit}
    # One unit stands with the concept, different ones with the values.
    unit = f" {next(iter(units))}" if len(units) == 1 and "" not in units else ""
    labels = [""]
    if kind == "category":
        labels = list(dict.fromkeys(label for s in summaries for label in s.shares))
    rows = []
    for label in labels:
        title = f"`{name}`{unit}{f' {label}' if label else ''}"
        cells = {
            state: [
                f"{_MARK} " * (label in marks.get(key, {}))
                + _cell(found.get(key), kind, label, len(units) > 1)
                for key in keys
            ]
            for state, (found, marks) in states.items()
        }
        if len(cells) == 1:
            rows.append([title, *cells["after"]])
        elif cells["before"] == cells["after"]:
            rows.append([title, "same", *cells["after"]])
        else:
            rows += [[title, state, *row] for state, row in cells.items()]
    return rows


def _cell(summary: Summary | None, kind: str, label: str, with_unit: bool) -> str:
    if summary is None:
        return "–"
    if summary.kind == "failed":
        return "failed"
    shares = summary.shares
    if kind != "numeric":
        shown = [label] if label else ["missing", "yes", "no"]
        return " / ".join(_percent(shares.get(part, 0.0)) for part in shown)
    if summary.quartiles:
        low, median, high = map(_number, summary.quartiles)
        unit = f" {summary.unit}" if with_unit and summary.unit else ""
        text = f"{median} ({low}–{high}){unit}, {_percent(1 - shares['missing'])}%"
    else:
        text = "no values" if shares["missing"] == 1 else "few values"
    if summary.outside >= 0.01:
        text += f", {_percent(summary.outside)}% outside limits"
    return text


def _number(value: float) -> str:
    """Three significant digits, from 1000 on a whole number (years)."""
    return f"{value:.0f}" if abs(value) >= 1000 else f"{float(f'{value:.3g}'):.15g}"


def _percent(share: float) -> str:
    return "<1" if 0 < share < 0.005 else f"{100 * share:.0f}"


def _span(shares: list[float]) -> str:
    """The lowest and the highest of some sorted shares."""
    return "–".join(dict.fromkeys([_percent(shares[0]), _percent(shares[-1])]))


def _listed(names: Sequence[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)


def warnings_for_github(report: Report) -> list[str]:
    """The reminder and the marks as warnings of a GitHub workflow."""
    lines = [_warning("Not compared here", report.reminder)] if report.reminder else []
    room = MAX_WARNINGS - len(lines)
    shown = report.marks if len(report.marks) <= room else report.marks[: room - 1]
    lines += [_warning("Closer look", text, report.places.get(name)) for name, text in shown]
    if rest := len(report.marks) - len(shown):
        lines.append(_warning("Closer look", f"{rest} more marks, see the job summary"))
    return lines


def _warning(title: str, message: str, place: tuple[str, int] | None = None) -> str:
    def escape(text: str, special: str = "") -> str:
        return "".join(f"%{ord(c):02X}" if c in "%\r\n" + special else c for c in text)

    where = f"file={escape(place[0], ':,')},line={place[1]}," if place else ""
    return f"::warning {where}title={escape(title, ':,')}::{escape(message)}"


if __name__ == "__main__":
    _found = _summarize_earlier(json.load(sys.stdin))
    json.dump(
        {k: {name: asdict(s) for name, s in v.items()} for k, v in _found.items()}, sys.stdout
    )
