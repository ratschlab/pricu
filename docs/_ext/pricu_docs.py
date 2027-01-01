"""Build-time content for the pricu docs, generated from the installed package.

A page asks for generated content with a marker line. The extension replaces it on
``source-read`` and writes nothing to disk.

- ``<!-- pricu-generated: sources -->``: table of the configured data sources
- ``<!-- pricu-generated: concepts -->``: concept counts and per-category tables
- ``.. pricu-generated: cli`` (reST): ``pricu download --help`` and ``pricu mark --help``

It also checks that the API page documents every name in ``pricu.__all__``. It copies
the notebooks in ``../examples`` to ``_examples/`` for the build because Sphinx reads only
files under ``docs/``. The copy is removed when the build ends.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from sphinx.application import Sphinx
from sphinx.util import logging

import pricu
from pricu.config.loader import list_src_versions, load_all_src_cfgs, load_src_cfg

logger = logging.getLogger(__name__)

_MARKER = re.compile(r"^(?:<!-- pricu-generated: (\w+) -->|\.\. pricu-generated: (\w+))$", re.M)

# Display name and landing page of each source, in table order. The landing page defaults
# to the PhysioNet page of the config's url. A configured source missing here fails the build.
SOURCES: dict[str, tuple[str, str]] = {
    "mimic": ("MIMIC-III Clinical Database", ""),
    "miiv": ("MIMIC-IV", ""),
    "eicu": ("eICU Collaborative Research Database", ""),
    "hirid": ("HiRID", ""),
    "aumc": ("AmsterdamUMCdb", "https://amsterdammedicaldatascience.nl/"),
    "mimic_demo": ("MIMIC-III Clinical Database Demo", ""),
    "miiv_demo": ("MIMIC-IV Clinical Database Demo", ""),
    "eicu_demo": ("eICU Collaborative Research Database Demo", ""),
    "sic": ("SICdb", ""),
}
# Version column for a source whose config has no download URL.
FULL_SOURCES = ("aumc", "eicu", "hirid", "miiv", "mimic", "sic")
DEMO_PARENT = {"mimic_demo": "mimic", "eicu_demo": "eicu", "miiv_demo": "miiv"}
CATEGORY_ORDER = (
    "vitals",
    "respiratory",
    "blood gas",
    "chemistry",
    "hematology",
    "neurological",
    "output",
    "medications",
    "microbiology",
    "demographics",
    "outcome",
)
ATHENA = "https://athena.ohdsi.org/search-terms/terms/"


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def sources_table() -> str:
    cfgs = load_all_src_cfgs()
    unknown = sorted(set(cfgs) - set(SOURCES))
    if unknown:
        raise ValueError(f"sources without an entry in pricu_docs.SOURCES: {unknown}")
    rows = ["| Source | Dataset | Version | Tables |", "|---|---|---|---|"]
    for name, (title, page) in SOURCES.items():
        if name not in cfgs:
            continue
        cfg = cfgs[name]
        versions = list_src_versions(name)
        version = ", ".join(versions) + (" (default)" if len(versions) > 1 else "")
        page = page or (cfg.url or "").replace("/files/", "/content/")
        dataset = f"[{title}]({page})" if page else title
        rows.append(f"| `{name}` | {dataset} | {version} | {len(cfg.tables)} |")
    return "\n".join(rows) + "\n"


def _items(cfg: Any) -> list[dict[str, Any]]:
    return [i.model_dump() for i in cfg]


def _type(c: Any) -> str:
    cls = c.class_[0] if isinstance(c.class_, list) else c.class_
    kind = {
        "rec_cncpt": "derived",
        "lgl_cncpt": "logical",
        "fct_cncpt": "factor",
        "integer_cncpt": "integer",
        "character_cncpt": "text",
    }.get(str(cls), "numeric")
    shape = {"id_tbl": "static", "win_tbl": "window"}.get(c.target)
    return f"{kind}, {shape}" if shape else kind


def _unit(c: Any) -> str:
    if c.levels:
        return ", ".join(c.levels)
    if c.unit is None:
        return ""
    units = c.unit if isinstance(c.unit, list) else [c.unit]
    return ", ".join(str(u) for u in units)


def _with_items(c: Any) -> list[Any]:
    """The concept, or its unlisted parts (leading underscore), down to those with items."""
    parts = [pricu.load_concept_cfg(s) for s in c.concepts or [] if s[0] == "_"]
    return [i for p in parts for i in _with_items(p)] or [c]


def _inputs(c: Any) -> list[str]:
    """The inputs of a derived concept; for a part that has only listed inputs, those."""
    names = []
    for name in c.concepts or []:
        parts = _inputs(pricu.load_concept_cfg(name)) if name[0] == "_" else []
        names += parts if parts and not any(s[0] == "_" for s in parts) else [name]
    return names


def _sources(c: Any) -> str:
    inputs = _inputs(c)
    if inputs and not any(s[0] == "_" for s in inputs):
        return "from " + ", ".join(f"`{s}`" for s in inputs)
    parts = _with_items(c)
    srcs = [s for s in FULL_SOURCES if any(p.has_items(s, load_src_cfg(s).version) for p in parts)]
    return "all" if len(srcs) == len(FULL_SOURCES) else ", ".join(srcs)


def _omop(c: Any) -> str:
    link = getattr(c, "omop", None)
    if link is None or link.concept_id is None:
        return "none"
    match = "" if link.match == "exact" else f" ({link.match})"
    return f"[{link.vocabulary_id} {link.concept_code}]({ATHENA}{link.concept_id}){match}"


def concepts_tables() -> str:
    # A leading underscore marks parts of other concepts.
    concepts = {n: c for n, c in pricu.load_concept_dict().items() if n[0] != "_"}
    # Demos copy parent items by ricu convention, so list full datasets in the
    # tables and note demo exceptions below.
    demo_diff = [
        f"`{c.name}` ({demo})"
        for c in sorted(concepts.values(), key=lambda c: c.name)
        for demo, parent in DEMO_PARENT.items()
        if _items((c.sources or {}).get(demo, [])) != _items((c.sources or {}).get(parent, []))
    ]
    with_omop = any(getattr(c, "omop", None) is not None for c in concepts.values())
    cats = Counter(c.category or "other" for c in concepts.values())
    order = [k for k in CATEGORY_ORDER if k in cats] + sorted(set(cats) - set(CATEGORY_ORDER))
    n_derived = sum(bool(c.concepts) for c in concepts.values())
    out = [
        f"{len(concepts)} concepts in {len(cats)} categories: "
        f"{len(concepts) - n_derived} read from source items, {n_derived} derived. "
        "*Sources* lists the full datasets with items for a concept (*all*: every one), "
        "or the inputs of a derived concept; each demo uses the items of its full dataset."
    ]
    if with_omop:
        out[0] += (
            " *OMOP* links the OMOP standard concept used by the MEDS export; a qualifier "
            "marks a *broader* or merely *related* concept."
        )
    out[0] += "\n"
    head = "| Concept | Description | Type | Unit / levels | Sources |"
    rule = "|---|---|---|---|---|"
    if with_omop:
        head, rule = head + " OMOP |", rule + "---|"
    for cat in order:
        out += [f"\n## {cat[0].upper()}{cat[1:]}\n", head, rule]
        for name in sorted(n for n, c in concepts.items() if (c.category or "other") == cat):
            c = concepts[name]
            cells = [f"`{name}`", _cell(c.description), _type(c), _cell(_unit(c)), _sources(c)]
            if with_omop:
                cells.append(_omop(c))
            out.append("| " + " | ".join(cells) + " |")
    if demo_diff:
        out.append(
            "\nThese concepts have demo items that differ from those of the full dataset: "
            + ", ".join(demo_diff)
            + "."
        )
    return "\n".join(out) + "\n"


def cli_help() -> str:
    env = {**os.environ, "COLUMNS": "88", "NO_COLOR": "1", "PYTHON_COLORS": "0"}
    blocks = []
    for command in ("download", "mark"):
        text = subprocess.run(
            [sys.executable, "-m", "pricu", command, "--help"],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        ).stdout
        body = "\n".join(("   " + ln).rstrip() for ln in text.strip().splitlines())
        blocks.append(".. code-block:: text\n\n" + body + "\n")
    return "\n".join(blocks)


GENERATORS = {"sources": sources_table, "concepts": concepts_tables, "cli": cli_help}


def check_api(text: str) -> None:
    documented = set(re.findall(r"^\.\. auto\w+:: pricu\.(\w+)", text, re.M))
    public = set(pricu.__all__) - {"__version__"}
    for name in sorted(public - documented):
        logger.warning("pricu.%s is in pricu.__all__ but not on the API page", name)
    for name in sorted(documented - public):
        logger.warning("pricu.%s is on the API page but not in pricu.__all__", name)


def _source_read(app: Sphinx, docname: str, source: list[str]) -> None:
    def fill(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name not in GENERATORS:
            logger.warning("%s: unknown generated block %r", docname, name)
            return ""
        return GENERATORS[name]()

    source[0] = _MARKER.sub(fill, source[0])
    if docname == "api":
        check_api(source[0])


EXAMPLES = "_examples"  # git-ignored (docs/.gitignore)


def _copy_examples(app: Sphinx) -> None:
    """Copy ``examples/*.ipynb`` into the source directory with modification
    times intact so incremental builds reread only changed notebooks."""
    src = Path(app.srcdir).parent / "examples"
    dst = Path(app.srcdir) / EXAMPLES
    notebooks = sorted(src.glob("*.ipynb"))
    if not notebooks:
        logger.warning("no notebooks in %s", src)
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir()
    for nb in notebooks:
        shutil.copy2(nb, dst / nb.name)


def _remove_examples(app: Sphinx, exception: Exception | None) -> None:
    shutil.rmtree(Path(app.srcdir) / EXAMPLES, ignore_errors=True)


def _hide_private_params(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    signature: str | None,
    return_annotation: str | None,
) -> tuple[str | None, str | None]:
    """Drop internal ``_name=...`` parameters from documented signatures."""
    if signature:
        signature = re.sub(r",\s*_\w+=[^,()]*(?=[,)])", "", signature)
    return signature, return_annotation


def setup(app: Sphinx) -> dict[str, Any]:
    app.connect("builder-inited", _copy_examples)
    app.connect("build-finished", _remove_examples)
    app.connect("source-read", _source_read)
    app.connect("autodoc-process-signature", _hide_private_params)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
