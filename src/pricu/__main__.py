"""Command-line interface: ``pricu download <sources...>`` (or ``python -m pricu``)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pricu.data.download import DownloadError, download_src


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pricu", description="pricu command-line tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    dl = commands.add_parser(
        "download",
        help="download the raw files of data sources from PhysioNet",
        description=(
            "Download the raw files of one or more data sources into <data dir>/<source>/. "
            "Credentialed sources read PHYSIONET_USER / PHYSIONET_PASSWORD from the "
            "environment or prompt for them."
        ),
    )
    dl.add_argument("sources", nargs="+", metavar="SOURCE", help="e.g. mimic_demo eicu_demo")
    dl.add_argument(
        "--data-dir",
        type=Path,
        help="base data directory (default: PRICU_DATA_PATH, else the platform default)",
    )
    dl.add_argument("--force", action="store_true", help="download again even if present")
    dl.add_argument("--tables", nargs="+", metavar="TABLE", help="only these tables")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``pricu`` command line; return the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.tables and len(args.sources) > 1:
        parser.error("--tables needs exactly one source")
    try:
        for source in args.sources:
            download_src(source, args.data_dir, tables=args.tables, force=args.force)
    except KeyboardInterrupt:
        print("pricu: interrupted; rerun the same command to resume", file=sys.stderr)
        return 130
    except (DownloadError, ValueError, OSError) as exc:  # OSError: also permission, network
        print(f"pricu: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
