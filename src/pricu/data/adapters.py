"""Per-dataset source adapters for time normalization and ID management.

Each ICU dataset stores timestamps differently (absolute datetimes, minute
offsets, millisecond offsets, etc.). Adapters encapsulate the conversion
logic so that all timestamps end up as ``pl.Duration`` values in minutes
relative to an ID-level origin (e.g., ICU admission time).

This replaces R's S3 dispatch on ``load_difftime.{class_prefix}_tbl``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from pricu.config.models import SourceConfig
    from pricu.data.env import SourceEnv

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper conversion functions
# ---------------------------------------------------------------------------


def _floor_minutes_to_duration(expr: pl.Expr) -> pl.Expr:
    """Truncate a numeric minutes column to integer minutes, return as Duration(us).

    Uses truncation towards zero to match R's ``as.integer()`` which is
    used in ``hours_as_mins()``, ``secs_as_mins()``, etc. for relative-time
    datasets.  ``floor()`` would give wrong results for negative values:
    ``floor(-1200.05) = -1201`` vs ``as.integer(-1200.05) = -1200``.
    """
    return (expr.cast(pl.Int64) * 60_000_000).cast(pl.Duration("us"))


def _seconds_to_duration(expr: pl.Expr) -> pl.Expr:
    """Convert seconds to truncated integer minutes as Duration(us)."""
    return _floor_minutes_to_duration(expr / 60)


def _seconds_diff_floor_minutes(time_expr: pl.Expr, origin_expr: pl.Expr) -> pl.Expr:
    """Compute ``floor((time - origin) / 60)`` for second offsets, as Duration(us).

    The difference is taken in seconds and rounded down once, so an event
    a few seconds before the origin lands in minute -1, not in minute 0.
    """
    minutes = ((time_expr - origin_expr).cast(pl.Float64) / 60).floor().cast(pl.Int64)
    return (minutes * 60_000_000).cast(pl.Duration("us"))


def _hours_to_duration(expr: pl.Expr) -> pl.Expr:
    """Convert fractional hours to truncated integer minutes as Duration(us)."""
    return _floor_minutes_to_duration(expr * 60)


def _ms_to_duration(expr: pl.Expr) -> pl.Expr:
    """Convert milliseconds to truncated integer minutes as Duration(us)."""
    return _floor_minutes_to_duration(expr / 60_000)


def _datetime_diff_minutes(time_expr: pl.Expr, origin_expr: pl.Expr) -> pl.Expr:
    """Compute (time - origin) in floored integer minutes as Duration(us).

    Matches R's ``round_to(difftime(x, y, units = "mins"))`` which uses
    ``floor()`` (see ``utils-misc.R:77-79``).
    """
    diff_us = (time_expr - origin_expr).dt.total_microseconds()
    floored_mins = (diff_us / 60_000_000).floor().cast(pl.Int64)
    return (floored_mins * 60_000_000).cast(pl.Duration("us"))


def _ms_diff_minutes(time_expr: pl.Expr, origin_expr: pl.Expr) -> pl.Expr:
    """Compute (time_ms - origin_ms) truncated (towards zero) to integer minutes as Duration(us).

    For datasets like AUMC where timestamps are integer milliseconds.
    """
    diff_ms = time_expr - origin_expr
    return _ms_to_duration(diff_ms)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class SourceAdapter(ABC):
    """Base class of the per-source time conversion and id handling.

    Args:
        src_cfg: The source's configuration.
    """

    def __init__(self, src_cfg: SourceConfig) -> None:
        self._src_cfg = src_cfg

    @property
    def src_cfg(self) -> SourceConfig:
        """The source's configuration."""
        return self._src_cfg

    def compute_origin(self, env: SourceEnv, id_var: str) -> pl.DataFrame:
        """Return the origin (start time) of each id, as R's ``id_orig_helper.src_env``.

        The default reads the ``start`` column of the id level's table; without
        one, the origin is 0.

        Args:
            env: Attached source.
            id_var: Id column.

        Returns:
            A DataFrame ``[id_var, __origin__]``.

        Raises:
            ValueError: If *id_var* does not identify an id level of the source,
                or the level has no table.
        """
        id_level = None
        for level in self._src_cfg.id_cfg.values():
            if level.id == id_var:
                id_level = level
                break

        if id_level is None:
            raise ValueError(f"No id_cfg entry with id='{id_var}' in source '{self._src_cfg.name}'")

        if id_level.table is None:
            raise ValueError(f"id_cfg for '{id_var}' in '{self._src_cfg.name}' has no table")

        table = env[id_level.table]
        df = table.df

        if id_level.start is None or id_level.start not in df.columns:
            # No start column → origin is 0 (relative datasets)
            return df.select(id_var).unique().with_columns(pl.lit(0).alias("__origin__"))

        return df.select(pl.col(id_var), pl.col(id_level.start).alias("__origin__")).unique(
            subset=[id_var]
        )

    @property
    def uses_id_windows_for_id_map(self) -> bool:
        """Whether ``_build_id_map`` should use adjusted values from ``id_windows()``.

        Return ``True`` for sources whose ``id_win_helper`` adjusts the raw
        start/end columns (e.g. clamps a stay's start to an enclosing
        operation's end).  Mirrors R's ``id_map_helper.src_env``
        which always calls ``id_windows()``.
        """
        return False

    def load_id_var(self, table_columns: list[str]) -> str | None:
        """Return the id a table must be loaded by, or ``None`` for the default.

        The default loads a table by the requested id if it has that column,
        otherwise by its deepest id. A source overrides this when some id
        columns of a table do not match the frame of its time columns.

        Args:
            table_columns: Columns of the table.
        """
        return None

    def derived_id_vars(self, table: str) -> tuple[str, ...]:
        """Return the id columns this source derives for *table* when loading.

        They are not stored in the imported table; :meth:`add_derived_ids`
        computes them, and the item loader treats them as columns of *table*.

        Args:
            table: Table name.
        """
        return ()

    def add_derived_ids(self, lf: pl.LazyFrame, table: str, env: SourceEnv) -> pl.LazyFrame:
        """Add the :meth:`derived_id_vars` columns of *table* to *lf* (row order kept).

        Args:
            lf: Rows of *table*.
            table: Table name.
            env: Attached source.
        """
        return lf

    @abstractmethod
    def normalize_time(
        self,
        df: pl.DataFrame,
        time_vars: list[str],
        id_var: str,
        env: SourceEnv,
    ) -> pl.DataFrame:
        """Convert time columns to ``Duration``, whole minutes since the id's origin.

        Args:
            df: Data.
            time_vars: Time columns to convert.
            id_var: Id column of *df*.
            env: Attached source.
        """
        ...


# ---------------------------------------------------------------------------
# Mixins for the two core normalization patterns
# ---------------------------------------------------------------------------


class AbsoluteTimeMixin:
    """Shared logic for datasets with absolute timestamps.

    Subtracts per-ID origin datetime, converts difference to floored
    integer minutes, stores as ``pl.Duration("us")``.

    Used by: MIMIC, MIIV, HiRID, AUMC.
    """

    def _normalize_absolute(
        self,
        df: pl.DataFrame,
        time_vars: list[str],
        id_var: str,
        env: SourceEnv,
    ) -> pl.DataFrame:
        origin = self.compute_origin(env, id_var)  # type: ignore[attr-defined]
        # Cast join key to match types (e.g. an id stored as Float64 in data
        # tables with nulls but as Int64 in the id table).
        if id_var in df.columns and id_var in origin.columns:
            origin_dtype = origin[id_var].dtype
            data_dtype = df[id_var].dtype
            if origin_dtype != data_dtype:
                origin = origin.with_columns(pl.col(id_var).cast(data_dtype))
        df = df.join(origin, on=id_var, how="left")
        for tv in time_vars:
            df = df.with_columns(_datetime_diff_minutes(pl.col(tv), pl.col("__origin__")).alias(tv))
        return df.drop("__origin__")


class RelativeTimeMixin:
    """Shared logic for datasets with relative time offsets.

    No origin subtraction needed — values are already relative. Just
    converts units and truncates (towards zero) to integer minutes.

    Used by: eICU.
    """

    def _normalize_relative(
        self,
        df: pl.DataFrame,
        time_vars: list[str],
        convert_fn: Callable[[pl.Expr], pl.Expr],
    ) -> pl.DataFrame:
        for tv in time_vars:
            df = df.with_columns(convert_fn(pl.col(tv)).alias(tv))
        return df


# ---------------------------------------------------------------------------
# Per-dataset adapters
# ---------------------------------------------------------------------------


class MimicAdapter(SourceAdapter, AbsoluteTimeMixin):
    """MIMIC-III. Absolute datetime timestamps."""

    def normalize_time(
        self, df: pl.DataFrame, time_vars: list[str], id_var: str, env: SourceEnv
    ) -> pl.DataFrame:
        return self._normalize_absolute(df, time_vars, id_var, env)


class MimicDemoAdapter(MimicAdapter):
    """MIMIC-III demo. Inherits MIMIC-III behavior."""


class MiivAdapter(SourceAdapter, AbsoluteTimeMixin):
    """MIMIC-IV. Special origin for subject_id (anchor_year-based)."""

    def compute_origin(self, env: SourceEnv, id_var: str) -> pl.DataFrame:
        if id_var != "subject_id":
            return super().compute_origin(env, id_var)

        # MIMIC-IV subject_id origin uses anchor_year and anchor_age
        # to compute a synthetic birth year, matching R's id_orig_helper.miiv_env
        patients = env["patients"].df
        origin = patients.select(
            pl.col("subject_id"),
            # shift_year: anchor_year - anchor_age → synthetic birth year as datetime
            (
                pl.date(pl.col("anchor_year") - pl.col("anchor_age"), 1, 1)
                .dt.combine(pl.time(0, 0, 0))
                .cast(pl.Datetime("us"))
            ).alias("__origin__"),
        ).unique(subset=["subject_id"])
        return origin

    def normalize_time(
        self, df: pl.DataFrame, time_vars: list[str], id_var: str, env: SourceEnv
    ) -> pl.DataFrame:
        return self._normalize_absolute(df, time_vars, id_var, env)


class MiivDemoAdapter(MiivAdapter):
    """MIMIC-IV demo. Inherits MIIV behavior."""


class EicuAdapter(SourceAdapter, RelativeTimeMixin):
    """eICU. Times already in minutes (offsets from admission)."""

    def normalize_time(
        self, df: pl.DataFrame, time_vars: list[str], id_var: str, env: SourceEnv
    ) -> pl.DataFrame:
        return self._normalize_relative(df, time_vars, _floor_minutes_to_duration)


class EicuDemoAdapter(EicuAdapter):
    """eICU demo. Inherits eICU behavior."""


class HiridAdapter(SourceAdapter, AbsoluteTimeMixin):
    """HiRID. Absolute datetime timestamps."""

    def normalize_time(
        self, df: pl.DataFrame, time_vars: list[str], id_var: str, env: SourceEnv
    ) -> pl.DataFrame:
        return self._normalize_absolute(df, time_vars, id_var, env)


class AumcAdapter(SourceAdapter, AbsoluteTimeMixin):
    """Amsterdam UMC. Millisecond integer timestamps with origin subtraction."""

    def normalize_time(
        self, df: pl.DataFrame, time_vars: list[str], id_var: str, env: SourceEnv
    ) -> pl.DataFrame:
        origin = self.compute_origin(env, id_var)
        df = df.join(origin, on=id_var, how="left")
        for tv in time_vars:
            df = df.with_columns(_ms_diff_minutes(pl.col(tv), pl.col("__origin__")).alias(tv))
        return df.drop("__origin__")


class SicAdapter(SourceAdapter, RelativeTimeMixin):
    """SICdb. Offsets in seconds since the case's first admission to a ward.

    That admission can precede the ICU stay, e.g. by a surgery. The case's
    ICU admission (``icuoffset``, the ``start`` of the case level) is the
    origin of its stay window, so every time is shifted by it before the
    seconds are rounded down to minutes (once, on the difference).

    All times are relative to the case, also in tables that carry a patient
    id. Tables are therefore always loaded by the case id, and the patient
    level is reached by changing the id through the stay windows, which
    place each case on the patient's timeline (see ``_sic_id_win``).
    """

    @property
    def uses_id_windows_for_id_map(self) -> bool:
        return True

    def _case_id(self) -> str:
        levels = sorted(self._src_cfg.id_cfg.values(), key=lambda lv: lv.position)
        return levels[-1].id

    def load_id_var(self, table_columns: list[str]) -> str | None:
        case_id = self._case_id()
        return case_id if case_id in table_columns else None

    def normalize_time(
        self, df: pl.DataFrame, time_vars: list[str], id_var: str, env: SourceEnv
    ) -> pl.DataFrame:
        origin = self.compute_origin(env, id_var)
        if origin.schema[id_var] != df.schema[id_var]:
            origin = origin.with_columns(pl.col(id_var).cast(df.schema[id_var]))
        df = df.join(origin, on=id_var, how="left", maintain_order="left")
        df = df.with_columns(
            _seconds_diff_floor_minutes(pl.col(tv), pl.col("__origin__")).alias(tv)
            for tv in time_vars
        )
        return df.drop("__origin__")


# ---------------------------------------------------------------------------
# Registry & resolution
# ---------------------------------------------------------------------------

_ADAPTER_REGISTRY: dict[str, type[SourceAdapter]] = {
    "mimic_demo": MimicDemoAdapter,
    "mimic": MimicAdapter,
    "miiv_demo": MiivDemoAdapter,
    "miiv": MiivAdapter,
    "eicu_demo": EicuDemoAdapter,
    "eicu": EicuAdapter,
    "hirid": HiridAdapter,
    "aumc": AumcAdapter,
    "sic": SicAdapter,
}


def get_adapter(source_name: str, src_cfg: SourceConfig) -> SourceAdapter:
    """Resolve and instantiate the adapter for a data source.

    Tries each entry in ``src_cfg.class_prefix`` (most specific first),
    falling back to *source_name* itself.

    Args:
        source_name: Name of the data source.
        src_cfg: The source's configuration.

    Returns:
        Instantiated adapter.

    Raises:
        ValueError: If no adapter is registered for the source.
    """
    for prefix in src_cfg.class_prefix:
        if prefix in _ADAPTER_REGISTRY:
            return _ADAPTER_REGISTRY[prefix](src_cfg)

    if source_name in _ADAPTER_REGISTRY:
        return _ADAPTER_REGISTRY[source_name](src_cfg)

    raise ValueError(
        f"No adapter for source '{source_name}' "
        f"(class_prefix={src_cfg.class_prefix}). "
        f"Available: {sorted(_ADAPTER_REGISTRY.keys())}"
    )
