"""Skip-vs-fail helpers shared by the data-backed (integration / comparison) harnesses.

A dataset that is not there is a legitimate skip. A dataset that is there but
cannot be imported is a failure, so the harnesses decide "absent" up front
(:func:`has_raw_files`) and record an import error of a present dataset as an
:class:`ImportFailed` outcome that fails the tests which depend on it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, TypeVar

import pytest

from pricu.config.loader import load_src_cfg
from pricu.data.importer import _check_csv_availability

_T = TypeVar("_T")


def has_raw_files(test_data_dir: str | None, source_name: str) -> bool:
    """True if ``<test_data_dir>/<source_name>/`` holds raw files ``import_src`` can use.

    Applies the importer's own rule (all CSV files of at least one configured
    table, or their Parquet counterparts), so stray files such as ``.DS_Store``
    or a README do not count. No usable raw files means an absent dataset. If
    they are present but the import still fails, that is an error to surface,
    not a reason to skip.
    """
    if not test_data_dir:
        return False
    cfg = load_src_cfg(source_name)
    available, _missing = _check_csv_availability(
        source_name, cfg, list(cfg.tables), Path(test_data_dir), verbose=False
    )
    return bool(available)


@dataclass(frozen=True)
class ImportFailed:
    """``import_src`` raised for a dataset that is present (exception type only)."""

    error_type: str

    def fail(self, source_name: str) -> NoReturn:
        """Fail the calling test. Exception text can quote data values, so it is not shown."""
        raise pytest.fail.Exception(
            f"Import of '{source_name}' raised {self.error_type} "
            "(message not shown: it can quote data values)",
            pytrace=False,
        )


ImportOutcomes = dict[str, Path | ImportFailed]
"""Per source: its data dir after a successful import, or the failure. Absent sources are not listed."""


def resolve_import(outcomes: Mapping[str, _T | ImportFailed], source_name: str) -> _T:
    """The imported result of *source_name*: skip if absent, fail if its import failed."""
    if source_name not in outcomes:
        pytest.skip(f"No raw files for source '{source_name}'")
    outcome = outcomes[source_name]
    if isinstance(outcome, ImportFailed):
        outcome.fail(source_name)
    return outcome
