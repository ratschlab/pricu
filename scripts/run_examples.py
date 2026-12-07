"""Run the example notebooks and save them with their outputs.

Each ``examples/src/NN_*.py`` (jupytext percent format) is converted to a
notebook, run in a fresh kernel from ``examples/`` and written there as
``.ipynb``. Cell ids are fixed and kernel versions and timings are not stored,
so a re-run changes only the outputs. The first run downloads the demo datasets.

Usage (from the repository root, with ``pip install -e ".[dev,examples]"``)::

    python scripts/run_examples.py                 # all notebooks (make examples)
    python scripts/run_examples.py examples/src/01_mimic_iv_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MAX_BYTES = 1_000_000  # keep the committed notebooks small (modest figure dpi)
KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}


def run(source: Path) -> Path:
    """Execute *source* and write ``examples/<name>.ipynb``; return its path."""
    nb = jupytext.read(source)
    client = NotebookClient(
        nb,
        kernel_name="python3",
        timeout=3600,
        record_timing=False,
        resources={"metadata": {"path": str(EXAMPLES)}},
    )
    client.execute()
    jupytext_meta = nb.metadata.get("jupytext", {})
    jupytext_meta.pop("text_representation", None)
    nb.metadata = nbformat.NotebookNode(jupytext=jupytext_meta, kernelspec=KERNELSPEC)
    for i, cell in enumerate(nb.cells):
        cell.id = f"cell-{i}"
    out = EXAMPLES / source.with_suffix(".ipynb").name
    text = nbformat.writes(nb) + "\n"
    if len(text.encode()) > MAX_BYTES:
        raise SystemExit(f"{out.name}: over {MAX_BYTES:,} bytes, not written")
    out.write_text(text, encoding="utf-8")
    return out


def main(argv: list[str]) -> int:
    sources = [Path(a) for a in argv] or sorted((EXAMPLES / "src").glob("[0-9][0-9]_*.py"))
    for source in sources:
        print(f"running {source.name}", flush=True)
        run(source)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
