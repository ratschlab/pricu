"""Command-line interface: ``pricu download``, ``pricu mark`` and ``pricu distributions``.

``python -m pricu`` is the same command.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from pricu.data.distributions import compare, warnings_for_github
from pricu.data.download import DownloadError, download_src
from pricu.data.fingerprint import mark_src_dir

_DATA_DIR_HELP = "base data directory (default: PRICU_DATA_PATH, else the platform default)"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pricu", description="pricu command-line tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    dl = commands.add_parser(
        "download",
        help="download the raw files of data sources from PhysioNet",
        description=(
            "Download the raw files of one or more data sources into "
            "<data dir>/<source>/v<version>/, e.g. <data dir>/miiv/v3_1/. A plain name "
            "means the latest supported version, a key such as miiv@2.2 names one. "
            "Credentialed sources read PHYSIONET_USER / PHYSIONET_PASSWORD from the "
            "environment or prompt for them."
        ),
    )
    dl.add_argument(
        "sources", nargs="+", metavar="SOURCE", help="e.g. mimic_demo eicu_demo miiv@2.2"
    )
    dl.add_argument("--data-dir", type=Path, help=_DATA_DIR_HELP)
    dl.add_argument("--force", action="store_true", help="download again even if present")
    dl.add_argument("--tables", nargs="+", metavar="TABLE", help="only these tables")

    mark = commands.add_parser(
        "mark",
        help="check a version folder filled by hand and write its marker",
        description=(
            "Check that <data dir>/<source>/v<version>/ holds the named version (every "
            "configured table and column; the row counts of imported tables and raw "
            "Parquet files) and write its marker, so pricu can use it. For files "
            "downloaded or moved there by hand. Reads headers and file footers only."
        ),
    )
    mark.add_argument("key", metavar="KEY", help="source and version, e.g. miiv@3.1")
    mark.add_argument("--data-dir", type=Path, help=_DATA_DIR_HELP)
    mark.add_argument(
        "--allow-row-count-mismatch",
        action="store_true",
        help=(
            "accept row counts that differ from the configuration (missing tables "
            "or columns are never accepted)"
        ),
    )

    dist = commands.add_parser(
        "distributions",
        help="compare the values of concepts between databases",
        description=(
            "Compare concepts between the imported databases and print the result as Markdown "
            "for a pull request. It holds quartiles and shares of stays, never single values. "
            "A mark shows where a database differs clearly from the others. It asks for a "
            "closer look and is no error."
        ),
    )
    dist.add_argument(
        "sources",
        nargs="*",
        metavar="SOURCE",
        help="e.g. eicu miiv@3.1 (default: every imported database, in its newest version)",
    )
    dist.add_argument(
        "--data-dir",
        nargs="+",
        default=[],
        metavar="DIR",
        help=f"{_DATA_DIR_HELP}; several if the databases are in different places",
    )
    dist.add_argument(
        "--since",
        metavar="REVISION",
        help=(
            "git revision, e.g. main: compare the concepts that changed since the working tree "
            "branched off it, before and after (needs a git checkout of pricu)"
        ),
    )
    dist.add_argument(
        "--concepts",
        nargs="+",
        metavar="CONCEPT",
        help="only these concepts (default: the changed ones with --since, else all)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``pricu`` command line; return the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "download" and args.tables and len(args.sources) > 1:
        parser.error("--tables needs exactly one source")
    try:
        if args.command == "mark":
            folder = mark_src_dir(
                args.key, args.data_dir, allow_row_count_mismatch=args.allow_row_count_mismatch
            )
            print(f"pricu: marked {folder}")
            return 0
        if args.command == "distributions":
            report = compare(args.sources, args.data_dir, args.concepts, args.since)
            print(report.markdown)
            if os.environ.get("GITHUB_ACTIONS"):
                # Standard output holds the text for the job summary, so not there.
                print(*warnings_for_github(report), sep="\n", file=sys.stderr)
            return 1 if report.failed else 0
        for source in args.sources:
            download_src(source, args.data_dir, tables=args.tables, force=args.force)
    except KeyboardInterrupt:
        print("pricu: interrupted; rerun the same command to resume", file=sys.stderr)
        return 130
    # ValueError includes SourceVersionError; OSError also permission and network errors.
    except (DownloadError, ValueError, OSError) as exc:
        print(f"pricu: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
