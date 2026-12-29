"""Sources with synthetic tables, for tests that load concepts without a dataset."""

from __future__ import annotations

from typing import Any

import polars as pl

from pricu.config.loader import load_src_cfg
from pricu.config.models import ColSpec
from pricu.data.env import clear_env_caches


def _dtype(spec: ColSpec) -> pl.DataType | None:
    # times are read as text and parsed at the import
    return pl.Datetime("us") if spec is ColSpec.DATETIME else spec.to_polars_type()


class _Table:
    def __init__(self, df: pl.DataFrame) -> None:
        self.df = df
        self.schema = dict(df.schema)
        self.columns = df.columns

    def lazy(self) -> pl.LazyFrame:
        return self.df.lazy()


def synthetic_source(name: str, **tables: dict[str, list[Any]]) -> Any:
    """A ``SourceEnv`` stand-in with the config of source *name*.

    Each table has all columns of the config with their types. Those that are not
    given are null.
    """
    # The caches know a source by its folder, and all stand-ins have the same.
    clear_env_caches(name)

    class _Env:
        config = load_src_cfg(name)

        def __getitem__(self, table: str) -> _Table:
            given = tables[table]
            n = len(next(iter(given.values())))
            cols = self.config.tables[table].cols
            schema = {c: _dtype(cfg.spec) for c, cfg in cols.items()}
            return _Table(
                pl.DataFrame({c: given.get(c, [None] * n) for c in schema}, schema=schema)
            )

    return _Env()
