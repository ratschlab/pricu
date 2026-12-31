"""Table classes: :class:`IdTable`, :class:`TsTable` and :class:`WinTable`."""

from __future__ import annotations

import copy
import html
from datetime import timedelta
from enum import StrEnum
from functools import wraps
from typing import Any, ClassVar

import polars as pl


class _Unset:
    """Distinguish an omitted argument from an explicit ``None``.

    In :meth:`TsTable.fill_gaps`, omitting ``max_grid_span`` uses the default
    cap and passing ``None`` disables it.
    """


_UNSET = _Unset()

# Unit entries shown in a table's repr header; the full mapping is ``tbl.units``.
_MAX_UNITS_SHOWN = 10


class BinMode(StrEnum):
    """How time stamps are binned to the interval.

    - ``LEFT``: ``interval * floor(t / interval)`` (default, as in ricu).
    - ``RIGHT``: ``interval * ceil(t / interval)``.
    - ``IRREGULAR``: minutes since the stay origin, not binned.
    - ``RAW``: no normalization; source time stamps and ids are kept.
    """

    LEFT = "left"
    RIGHT = "right"
    IRREGULAR = "irregular"
    RAW = "raw"


def _snap_duration_expr(col_name: str, interval_us: int, mode: BinMode) -> pl.Expr:
    """Build expression that snaps a Duration column to a grid.

    Args:
        col_name: Name of the Duration column.
        interval_us: Interval width in microseconds.
        mode: Binning strategy. ``IRREGULAR`` and ``RAW`` return the column unchanged.

    Returns:
        Polars expression that produces the snapped column.
    """
    t_us = pl.col(col_name).dt.total_microseconds()
    if mode == BinMode.LEFT:
        binned = t_us.floordiv(interval_us) * interval_us
    elif mode == BinMode.RIGHT:
        # Ceiling division: values exactly on a grid boundary stay unchanged.
        binned = (t_us + interval_us - 1).floordiv(interval_us) * interval_us
    else:
        return pl.col(col_name)  # IRREGULAR/RAW: no snapping
    return binned.cast(pl.Duration("us")).alias(col_name)


def _is_sorted_by(df: pl.DataFrame, keys: list[str]) -> bool:
    """Return whether ``df.sort(keys, maintain_order=True)`` can be skipped.

    Only null-free integer, Duration, Datetime, Date and String keys qualify
    because their comparisons follow Polars' sort order. Other keys fall back
    to sorting, which handles cases such as float NaN ordering.
    """
    if df.height < 2:
        return True
    schema = df.schema
    for c in keys:
        dt = schema[c]
        if not (dt.is_integer() or isinstance(dt, (pl.Duration, pl.Datetime, pl.Date, pl.String))):
            return False
        if df[c].null_count():
            return False
    # lexicographic "previous row <= this row", built from the last key backwards
    in_order: pl.Expr | None = None
    for c in reversed(keys):
        prev, cur = pl.col(c).shift(1), pl.col(c)
        in_order = (
            (prev <= cur) if in_order is None else ((prev < cur) | ((prev == cur) & in_order))
        )
    assert in_order is not None
    return bool(df.select(in_order.fill_null(True).all()).item())


def _flagged_besides(df: pl.DataFrame, first_key: str) -> bool:
    """True if a column other than *first_key* carries a sorted flag.

    ``df.sort`` clears such flags. Polars cannot unset them otherwise, so a
    skipped sort could not reproduce the sorted frame's metadata. Frames of
    fewer than two rows report every column as sorted, with or without a sort,
    so they never count.
    """
    if df.height < 2:
        return False
    for c in df.columns:
        if c != first_key:
            flags = df[c].flags
            if flags["SORTED_ASC"] or flags["SORTED_DESC"]:
                return True
    return False


class IdTable:
    """Table keyed by id columns (e.g. one row per stay).

    Unknown attributes are delegated to the wrapped DataFrame. Methods,
    explicit or delegated, re-wrap a DataFrame result with the metadata of the
    columns it still has, or return it plain once all id columns are gone. On
    construction, rows with a null metadata value are dropped and rows are
    sorted by the metadata columns, which are moved first. ``print`` and
    Jupyter show a one-line metadata header above the Polars table.

    Args:
        data: The data, as a DataFrame or a dict of columns.
        id_vars: Id columns. ``None`` uses the first column.
        validate: Check that the metadata columns exist.
        units: Unit per column, e.g. ``{"hr": "bpm"}``. ``None``: no units.
        bin_mode: Binning of the time columns, if any (e.g. on the windows of
            :func:`~pricu.stay_windows`). ``None``: none recorded.

    Attributes:
        df: The wrapped DataFrame.

    Raises:
        TypeError: If *data* is neither a DataFrame nor a dict.
        ValueError: If validation fails.

    Example:
        >>> df = pl.DataFrame({
        ...     'patient_id': [1, 1, 2, 2],
        ...     'age': [45, 45, 67, 67],
        ...     'value': [10, 20, 30, 40]
        ... })
        >>> tbl = IdTable(df, id_vars=['patient_id'])
        >>> tbl.meta_vars()
        ['patient_id']
        >>> filtered = tbl.filter(pl.col('age') > 50)  # keeps id_vars
        >>> type(filtered)
        <class 'pricu.core.tables.IdTable'>
    """

    # Annotate at class level so mypy sees narrower types such as TsTable.bin_mode.
    df: pl.DataFrame
    id_vars: list[str]
    units: dict[str, str] | None
    bin_mode: BinMode | None
    # Metadata shown in the repr header, in display order.
    _META_FIELDS: ClassVar[tuple[str, ...]] = ("id_vars", "bin_mode", "units")

    def __init__(
        self,
        data: pl.DataFrame | dict,
        id_vars: list[str] | None = None,
        validate: bool = True,
        _finalize: bool = True,
        units: dict[str, str] | None = None,
        bin_mode: BinMode | None = None,
    ) -> None:
        if isinstance(data, dict):
            self.df = pl.DataFrame(data)
        elif isinstance(data, pl.DataFrame):
            self.df = data
        else:
            raise TypeError(f"Expected DataFrame or dict, got {type(data)}")

        self.id_vars = id_vars or ([self.df.columns[0]] if len(self.df.columns) > 0 else [])
        self.units = units
        # Id-only tables default to None. TsTable and WinTable set a BinMode in
        # their own __init__ before this runs, so keep theirs. stay_windows records
        # LEFT/RIGHT so expand_to_grid can align the grid with the data.
        if not hasattr(self, "bin_mode"):
            self.bin_mode = bin_mode

        if validate:
            self._validate()
        if _finalize:
            self._post_init()

    def _validate(self) -> None:
        """Validate that object meets class requirements."""
        missing = set(self.id_vars) - set(self.df.columns)
        if missing:
            raise ValueError(f"id_vars {missing} not in columns")

        if len(self.id_vars) != len(set(self.id_vars)):
            raise ValueError("id_vars must be unique")

    def _post_init(self) -> None:
        """Drop null metadata rows, sort by key and move metadata columns first.

        ``drop_nulls`` is skipped when no metadata column has a null (null
        counts are cached). The stable sort is skipped when the rows are already
        in key order.

        A skipped sort reproduces the sort's side effects exactly: one chunk
        per column and ``SORTED_ASC`` on the first key only. Polars uses this
        metadata to choose kernels, which can affect floating-point summation
        order. If another column carries a sorted flag, the real sort runs,
        because only the sort clears it.
        """
        meta = self.meta_vars()
        if meta:
            if any(self.df[c].null_count() for c in meta):
                self.df = self.df.drop_nulls(subset=meta)
            keys = self._sort_vars()
            if _is_sorted_by(self.df, keys) and not _flagged_besides(self.df, meta[0]):
                if any(n > 1 for n in self.df.n_chunks("all")):
                    self.df = self.df.rechunk()
                self.df = self.df.with_columns(pl.col(meta[0]).set_sorted())
            else:
                self.df = self.df.sort(by=keys, maintain_order=True)

        all_cols = self.df.columns
        data_cols = [c for c in all_cols if c not in meta]
        self.df = self.df.select(meta + data_cols)

    def _reconstruct(self, df: pl.DataFrame, **kwargs: Any) -> IdTable | pl.DataFrame:
        """Rebuild with preserved or updated metadata, or return the plain frame.

        The plain frame is returned once no id column is left. Skip
        ``_post_init`` (sort, ``drop_nulls``, reorder) to keep intermediate rows
        and order and to avoid extra work.
        """
        new_id_vars = [v for v in self.id_vars if v in df.columns]

        if not new_id_vars:
            return df

        new_units = {k: v for k, v in (self.units or {}).items() if k in df.columns} or None
        metadata = {
            "id_vars": new_id_vars,
            "units": new_units,
            "bin_mode": self.bin_mode,
            **kwargs,
        }
        return self.__class__(df, **metadata, validate=False, _finalize=False)

    def meta_vars(self) -> list[str]:
        """Return the metadata columns (id, index and duration columns)."""
        return self.id_vars.copy()

    def _sort_vars(self) -> list[str]:
        """Return the columns that order the rows."""
        return self.meta_vars()

    def data_vars(self) -> list[str]:
        """Return the columns that are not metadata."""
        return [c for c in self.df.columns if c not in self.meta_vars()]

    # =========================================================================
    # Magic Methods for DataFrame-like Behavior
    # =========================================================================

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attributes/methods to underlying DataFrame."""
        # Never delegate the metadata fields, which may be unset during __init__.
        # Never delegate IPython display hooks either. A hook found on the bare
        # frame would make Jupyter render it without the metadata header.
        display_hook = name.startswith("_repr_") or name == "_ipython_display_"
        if display_hook or name in ("df", "id_vars", "units", "bin_mode"):
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

        attr = getattr(self.df, name)

        if callable(attr):

            @wraps(attr)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                if isinstance(result, pl.DataFrame):
                    try:
                        return self._reconstruct(result)
                    except (ValueError, KeyError):
                        return result
                return result

            return wrapper

        return attr

    def __getitem__(self, key: Any) -> IdTable | pl.Series | Any:
        """Support df[...] indexing with metadata preservation."""
        result = self.df[key]

        if isinstance(result, pl.DataFrame):
            try:
                return self._reconstruct(result)
            except (ValueError, KeyError):
                return result

        return result

    def __len__(self) -> int:
        return len(self.df)

    def _meta_items(self) -> list[str]:
        """Return one ``"label: value"`` string per set metadata field."""
        items = []
        for field in self._META_FIELDS:
            value = getattr(self, field)
            if value is None or value == [] or value == {}:
                continue
            if isinstance(value, dict):
                shown = [f"{c} [{u}]" for c, u in list(value.items())[:_MAX_UNITS_SHOWN]]
                if len(value) > _MAX_UNITS_SHOWN:
                    shown.append(f"… (+{len(value) - _MAX_UNITS_SHOWN} more)")
                text = ", ".join(shown)
            elif isinstance(value, list):
                text = ", ".join(value)
            else:
                text = str(value)
            items.append(f"{field}: {text}")
        return items

    def __repr__(self) -> str:
        header = " · ".join([type(self).__name__, *self._meta_items()])
        return f"{header}\n{self.df!r}"

    def _repr_html_(self) -> str:
        """Jupyter HTML: the metadata header above Polars' own HTML table."""
        # Column order and Polars truncation make positional highlighting unreliable,
        # so display metadata in a separate header.
        items = [f"<b>{html.escape(type(self).__name__)}</b>"]
        items += [html.escape(item) for item in self._meta_items()]
        return f"<div><div>{' · '.join(items)}</div>{self.df._repr_html_()}</div>"

    # =========================================================================
    # Explicit Wrappers for Common Operations
    # =========================================================================

    def clone(self) -> IdTable:
        """Return a copy with the same rows, order and metadata.

        Bypass ``__init__`` to skip validation, sorting, null-key removal and
        default id selection. Copy instance ``__dict__`` attributes, including
        subclass attributes, and shallow-copy lists and dicts. Slotted or
        non-copyable subclass attributes are unsupported.
        """
        new = self.__class__.__new__(self.__class__)
        for name, value in vars(self).items():
            setattr(new, name, self.df.clone() if name == "df" else copy.copy(value))
        return new

    def _copy_units(self) -> dict[str, str] | None:
        """Return a copy of ``units``, so a derived table does not share the dict."""
        return None if self.units is None else dict(self.units)

    def filter(self, *predicates: Any) -> IdTable:
        """:meth:`polars.DataFrame.filter`.

        Args:
            *predicates: Passed to :meth:`polars.DataFrame.filter`.
        """
        result = self.df.filter(*predicates)
        return self._reconstruct(result)  # type: ignore

    def join(self, other: IdTable | pl.DataFrame, **kwargs: Any) -> IdTable:
        """:meth:`polars.DataFrame.join`.

        Args:
            other: Right table. If it is a table with the same ``id_vars`` and
                none of ``on``, ``left_on`` and ``right_on`` is given, the join
                is on ``id_vars``.
            **kwargs: Passed to :meth:`polars.DataFrame.join`.
        """
        other_df = other.df if isinstance(other, IdTable) else other

        keys = ("on", "left_on", "right_on")
        if isinstance(other, IdTable) and not any(k in kwargs for k in keys):
            if set(self.id_vars) == set(other.id_vars):
                kwargs["on"] = self.id_vars

        result = self.df.join(other_df, **kwargs)
        return self._reconstruct(result)  # type: ignore

    def group_by(self, by: list[str] | str | None = None, **kwargs: Any) -> GroupByWrapper:
        """:meth:`polars.DataFrame.group_by`; aggregations keep the metadata.

        Args:
            by: Grouping columns. ``None`` groups by :meth:`meta_vars`.
            **kwargs: Passed to :meth:`polars.DataFrame.group_by`.
        """
        if by is None:
            by = self.meta_vars()

        grouped = self.df.group_by(by, **kwargs)
        return GroupByWrapper(grouped, self)

    # Give common delegated methods concrete return types for the type checker.
    def with_columns(self, *args: Any, **kwargs: Any) -> IdTable:
        """:meth:`polars.DataFrame.with_columns` (same arguments)."""
        return self._reconstruct(self.df.with_columns(*args, **kwargs))  # type: ignore

    def drop(self, *args: Any, **kwargs: Any) -> IdTable | pl.DataFrame:
        """:meth:`polars.DataFrame.drop` (same arguments).

        Returns a plain DataFrame if all id columns are dropped.
        """
        return self._reconstruct(self.df.drop(*args, **kwargs))

    def rename(self, *args: Any, **kwargs: Any) -> IdTable | pl.DataFrame:
        """:meth:`polars.DataFrame.rename` (same arguments).

        Metadata follows surviving original names, even when columns swap
        names. Renamed id and unit columns lose their metadata when their
        original names disappear. Renaming the index drops the index and
        interval metadata and returns an :class:`IdTable`, with any duration
        column treated as data. Renaming only a ``WinTable``'s duration
        column returns a :class:`TsTable`. If no original id column name
        survives, the result is a plain DataFrame.
        """
        return self._reconstruct(self.df.rename(*args, **kwargs))

    def head(self, *args: Any, **kwargs: Any) -> IdTable:
        """:meth:`polars.DataFrame.head` (same arguments)."""
        return self._reconstruct(self.df.head(*args, **kwargs))  # type: ignore

    def unique(self, *args: Any, **kwargs: Any) -> IdTable:
        """:meth:`polars.DataFrame.unique` (same arguments)."""
        return self._reconstruct(self.df.unique(*args, **kwargs))  # type: ignore

    def sort(self, *args: Any, **kwargs: Any) -> IdTable:
        """:meth:`polars.DataFrame.sort` (same arguments)."""
        return self._reconstruct(self.df.sort(*args, **kwargs))  # type: ignore

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, columns)``."""
        return self.df.shape

    @property
    def columns(self) -> list[str]:
        """Column names."""
        return self.df.columns

    @property
    def schema(self) -> dict[str, pl.DataType]:
        """Column names and dtypes."""
        return self.df.schema


class GroupByWrapper:
    """Wrapper around polars GroupBy that preserves metadata on aggregation."""

    def __init__(self, grouped: pl.dataframe.group_by.GroupBy, parent: IdTable) -> None:
        self._grouped = grouped
        self._parent = parent

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._grouped, name)

        if callable(attr):

            @wraps(attr)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                if isinstance(result, pl.DataFrame):
                    try:
                        return self._parent._reconstruct(result)
                    except (ValueError, KeyError):
                        return result
                return result

            return wrapper

        return attr


class TsTable(IdTable):
    """Time series: an :class:`IdTable` with a time index and an interval.

    A result without the index column becomes an :class:`IdTable`.

    Args:
        data, id_vars, units: See :class:`IdTable`.
        index_var: Time index column (``Duration``). ``None``: the only
            ``Duration`` column (needs *validate*).
        interval: Time step. ``None`` infers the smallest positive step
            (needs *validate*).
        bin_mode: How the index is binned to *interval* (:class:`BinMode`).
        validate: Check the metadata columns, and that all times are multiples
            of *interval*.

    Raises:
        ValueError: If validation fails.

    Example:
        >>> from datetime import timedelta
        >>> df = pl.DataFrame({
        ...     'patient_id': [1, 1, 1],
        ...     'time': [timedelta(hours=0), timedelta(hours=1), timedelta(hours=2)],
        ...     'hr': [80, 85, 82]
        ... })
        >>> tbl = TsTable(df, id_vars=['patient_id'],
        ...               index_var='time', interval=timedelta(hours=1))
        >>> tbl.fill_gaps()  # doctest: +SKIP
    """

    index_var: str
    interval: timedelta
    bin_mode: BinMode
    _META_FIELDS: ClassVar[tuple[str, ...]] = (
        "id_vars",
        "index_var",
        "interval",
        "bin_mode",
        "units",
    )

    def __init__(
        self,
        data: pl.DataFrame | dict,
        id_vars: list[str] | None = None,
        index_var: str | None = None,
        interval: timedelta | None = None,
        bin_mode: BinMode = BinMode.LEFT,
        validate: bool = True,
        _finalize: bool = True,
        units: dict[str, str] | None = None,
    ) -> None:
        self.index_var = index_var  # type: ignore[assignment]
        self.interval = interval  # type: ignore[assignment]
        self.bin_mode = bin_mode
        super().__init__(data, id_vars, validate=validate, _finalize=_finalize, units=units)

    def _validate(self) -> None:
        """Extended validation for time series."""
        # Auto-detect index_var from Duration columns
        if self.index_var is None:
            dur_cols = [c for c in self.df.columns if self.df.schema[c].base_type() == pl.Duration]
            if len(dur_cols) != 1:
                raise ValueError("Must specify index_var or have exactly one Duration column")
            self.index_var = dur_cols[0]

        super()._validate()

        if self.index_var not in self.df.columns:
            raise ValueError(f"index_var '{self.index_var}' not in columns")

        if self.index_var in self.id_vars:
            raise ValueError("index_var cannot be in id_vars")

        # Auto-detect interval
        if self.interval is None:
            self.interval = self._infer_interval()

        # Validate interval
        if not self._obeys_interval():
            raise ValueError(f"Time values do not obey interval {self.interval}")

    def _infer_interval(self) -> timedelta:
        """Infer interval from minimum non-zero difference."""
        min_diffs = (
            self.df.sort(self.id_vars + [self.index_var])
            .group_by(self.id_vars)
            .agg(
                pl.col(self.index_var)
                .diff()
                .drop_nulls()
                .filter(pl.col(self.index_var).diff().drop_nulls() > timedelta(0))
                .min()
                .alias("min_diff")
            )
            .select("min_diff")
            .drop_nulls()
        )

        if len(min_diffs) == 0:
            raise ValueError("Cannot infer interval: no time differences")

        return min_diffs["min_diff"].min()  # type: ignore

    def _obeys_interval(self) -> bool:
        """Check if all time values are multiples of interval."""
        interval_us = int(self.interval.total_seconds() * 1_000_000)
        time_us = self.df.select(pl.col(self.index_var).dt.total_microseconds().alias("t"))["t"]

        remainders = time_us % interval_us
        tolerance = max(1, int(interval_us * 0.01))
        return bool((remainders.abs() < tolerance).all())

    def _reconstruct(self, df: pl.DataFrame, **kwargs: Any) -> TsTable | IdTable | pl.DataFrame:
        """Rebuild a time series or fall back to an id table or DataFrame.

        Skip ``_post_init`` to preserve intermediate rows.
        """
        new_id_vars = [v for v in self.id_vars if v in df.columns]
        has_index = self.index_var in df.columns
        new_units = {k: v for k, v in (self.units or {}).items() if k in df.columns} or None

        if not new_id_vars:
            return df

        if has_index:
            metadata = {
                "id_vars": new_id_vars,
                "index_var": self.index_var,
                "interval": self.interval,
                "bin_mode": self.bin_mode,
                "units": new_units,
                **kwargs,
            }
            return TsTable(df, **metadata, validate=False, _finalize=False)
        return IdTable(df, id_vars=new_id_vars, units=new_units, validate=False, _finalize=False)

    def meta_vars(self) -> list[str]:
        """Return ``id_vars`` and ``index_var``."""
        return self.id_vars + [self.index_var]

    # =========================================================================
    # Time Series Specific Operations
    # =========================================================================

    _MAX_GRID_SPAN: timedelta = timedelta(days=365)
    # How far before the stay start (time 0) a capped fill_gaps window begins.
    # 72 h is the SOFA history sep3 reads for a suspected infection at admission:
    # the default si_lwr (48 h) plus the default sofa_score win_length (24 h).
    # A unit test pins it to those defaults.
    _GRID_SPAN_LOOKBACK: timedelta = timedelta(hours=72)

    def fill_gaps(self, max_grid_span: timedelta | None | _Unset = _UNSET) -> TsTable:
        """Add the missing time steps of each id's ``[min, max]`` range as null rows.

        If a series exceeds *max_grid_span*, retain only observations within
        a window of that length. Start the window 72 h before the stay start
        (at most half the cap), shift it to fit within ``[min, max]``, then
        round its start up to the series' grid.

        Args:
            max_grid_span: Cap on each id's grid span. Omitted: 365 days.
                ``None``: no cap (as ricu's ``fill_gaps``).

        Returns:
            The filled table.
        """
        # _UNSET → use the class default; an explicit None disables the cap.
        span = self._MAX_GRID_SPAN if isinstance(max_grid_span, _Unset) else max_grid_span

        idx = self.index_var
        interval_us = int(self.interval.total_seconds() * 1_000_000)

        # Compute per-group min/max in microseconds
        df = self.df.with_columns(pl.col(idx).dt.total_microseconds().alias("__t_us__"))
        bounds = df.group_by(self.id_vars, maintain_order=True).agg(
            pl.col("__t_us__").min().alias("__min_us__"),
            pl.col("__t_us__").max().alias("__max_us__"),
        )

        # Cap extreme spans to one window of length span around the stay start.
        # span is None -> no cap (full [min, max] grid, like R).
        if span is not None:
            max_span_us = int(span.total_seconds() * 1_000_000)
            lookback_us = min(
                int(self._GRID_SPAN_LOOKBACK.total_seconds() * 1_000_000), max_span_us // 2
            )
            t_min, t_max = pl.col("__min_us__"), pl.col("__max_us__")
            # -lookback clamped into [min, max - span] (non-empty when capped),
            # then rounded up onto the series' grid min + k * interval.
            start = pl.max_horizontal(
                t_min, pl.min_horizontal(pl.lit(-lookback_us, dtype=pl.Int64), t_max - max_span_us)
            )
            start = t_min - ((t_min - start) // interval_us) * interval_us
            capped = (t_max - t_min) > max_span_us
            bounds = bounds.with_columns(
                pl.when(capped).then(start).otherwise(t_min).alias("__min_us__"),
                pl.when(capped)
                .then(start + (max_span_us // interval_us) * interval_us)
                .otherwise(t_max)
                .alias("__max_us__"),
            )

        # Number of steps per group
        bounds = bounds.with_columns(
            ((pl.col("__max_us__") - pl.col("__min_us__")) // interval_us + 1)
            .cast(pl.UInt32)
            .alias("__n_steps__")
        )

        # Generate grid: explode int_range per group
        grid = bounds.with_columns(
            pl.int_ranges(0, pl.col("__n_steps__"), dtype=pl.UInt32).alias("__step__")
        ).explode("__step__")

        grid = grid.with_columns(
            (pl.col("__min_us__") + pl.col("__step__").cast(pl.Int64) * interval_us)
            .cast(pl.Duration("us"))
            .alias(idx)
        ).drop(["__min_us__", "__max_us__", "__n_steps__", "__step__"])

        # Filter original data to clipped range, then left-join
        df_clipped = (
            df.join(
                bounds.select(self.id_vars + ["__min_us__", "__max_us__"]),
                on=self.id_vars,
                how="left",
            )
            .filter(pl.col("__t_us__").is_between(pl.col("__min_us__"), pl.col("__max_us__")))
            .drop(["__t_us__", "__min_us__", "__max_us__"])
        )

        result = grid.join(df_clipped, on=self.id_vars + [idx], how="left")

        return TsTable(
            result,
            id_vars=self.id_vars,
            index_var=self.index_var,
            interval=self.interval,
            bin_mode=self.bin_mode,
            units=self._copy_units(),
            validate=False,
        )

    def change_interval(
        self,
        new_interval: timedelta,
        mode: BinMode | None = None,
    ) -> TsTable:
        """Bin the time index to a new interval.

        Rows are not aggregated, so a coarser interval can give several rows
        per time step.

        Args:
            new_interval: The new interval.
            mode: Binning. ``None`` uses the table's ``bin_mode``.
                ``IRREGULAR`` and ``RAW`` keep the times and only set the
                interval.

        Returns:
            The rebinned table.
        """
        mode = mode or self.bin_mode
        if mode in (BinMode.IRREGULAR, BinMode.RAW):
            return TsTable(
                self.df,
                id_vars=self.id_vars,
                index_var=self.index_var,
                interval=new_interval,
                bin_mode=mode,
                units=self._copy_units(),
                validate=False,
            )
        interval_us = int(new_interval.total_seconds() * 1_000_000)
        df = self.df.with_columns(_snap_duration_expr(self.index_var, interval_us, mode))

        return TsTable(
            df,
            id_vars=self.id_vars,
            index_var=self.index_var,
            interval=new_interval,
            bin_mode=mode,
            units=self._copy_units(),
            validate=False,
        )


class WinTable(TsTable):
    """Windows (e.g. infusions, ventilation): a :class:`TsTable` with a duration.

    A result without the duration column becomes a :class:`TsTable`. Rows are sorted by
    id and start. Windows with the same start keep their order.

    Args:
        data, id_vars, interval, bin_mode, validate, units: See :class:`TsTable`.
        index_var: Window start column (``Duration``); required.
        dur_var: Window length column (``Duration``). ``None``: the only
            ``Duration`` column besides *index_var* (needs *validate*).

    Raises:
        ValueError: If validation fails.

    Example:
        >>> from datetime import timedelta
        >>> df = pl.DataFrame({
        ...     'patient_id': [1, 2],
        ...     'start_time': [timedelta(hours=0), timedelta(hours=2)],
        ...     'duration': [timedelta(hours=4), timedelta(hours=3)],
        ...     'drug': ['dopamine', 'norepinephrine']
        ... })
        >>> tbl = WinTable(df, id_vars=['patient_id'],
        ...                index_var='start_time', interval=timedelta(hours=1),
        ...                dur_var='duration')
        >>> tbl.expand()  # doctest: +SKIP
    """

    dur_var: str
    _META_FIELDS: ClassVar[tuple[str, ...]] = (
        "id_vars",
        "index_var",
        "dur_var",
        "interval",
        "bin_mode",
        "units",
    )

    def __init__(
        self,
        data: pl.DataFrame | dict,
        id_vars: list[str] | None = None,
        index_var: str | None = None,
        interval: timedelta | None = None,
        dur_var: str | None = None,
        bin_mode: BinMode = BinMode.LEFT,
        validate: bool = True,
        _finalize: bool = True,
        units: dict[str, str] | None = None,
    ) -> None:
        self.dur_var = dur_var  # type: ignore[assignment]
        super().__init__(
            data,
            id_vars,
            index_var,
            interval,
            bin_mode=bin_mode,
            validate=validate,
            _finalize=_finalize,
            units=units,
        )

    def _validate(self) -> None:
        """Extended validation for windowed data."""
        super()._validate()

        # Auto-detect dur_var
        if self.dur_var is None:
            dur_cols = [
                c
                for c in self.df.columns
                if self.df.schema[c].base_type() == pl.Duration and c != self.index_var
            ]
            if len(dur_cols) != 1:
                raise ValueError(
                    "Must specify dur_var or have exactly one non-index Duration column"
                )
            self.dur_var = dur_cols[0]

        if self.dur_var not in self.df.columns:
            raise ValueError(f"dur_var '{self.dur_var}' not in columns")

        if self.df.schema[self.dur_var].base_type() != pl.Duration:
            raise ValueError(f"dur_var '{self.dur_var}' must be Duration type")

    def _reconstruct(
        self, df: pl.DataFrame, **kwargs: Any
    ) -> WinTable | TsTable | IdTable | pl.DataFrame:
        """Rebuild a window table or fall back to a time series, id table or DataFrame.

        Skip ``_post_init`` to preserve intermediate rows.
        """
        new_id_vars = [v for v in self.id_vars if v in df.columns]
        has_index = self.index_var in df.columns
        has_dur = self.dur_var in df.columns
        new_units = {k: v for k, v in (self.units or {}).items() if k in df.columns} or None

        if not new_id_vars:
            return df

        if has_index and has_dur:
            metadata = {
                "id_vars": new_id_vars,
                "index_var": self.index_var,
                "interval": self.interval,
                "dur_var": self.dur_var,
                "bin_mode": self.bin_mode,
                "units": new_units,
                **kwargs,
            }
            return WinTable(df, **metadata, validate=False, _finalize=False)
        if has_index:
            metadata = {
                "id_vars": new_id_vars,
                "index_var": self.index_var,
                "interval": self.interval,
                "bin_mode": self.bin_mode,
                "units": new_units,
                **kwargs,
            }
            return TsTable(df, **metadata, validate=False, _finalize=False)
        return IdTable(df, id_vars=new_id_vars, units=new_units, validate=False, _finalize=False)

    def meta_vars(self) -> list[str]:
        """Return ``id_vars``, ``index_var`` and ``dur_var``."""
        return self.id_vars + [self.index_var, self.dur_var]

    def _sort_vars(self) -> list[str]:
        """Leave out the duration: windows with the same start keep their order.

        Binning can give two windows the same start. The one that started first must stay
        first, because it sets the value where they overlap.
        """
        return self.id_vars + [self.index_var]

    def expand(self) -> TsTable:
        """Expand each window to one row per time step, as ricu's ``expand``.

        A window covers ``[start, start + duration]`` (inclusive) in steps of
        ``interval``. Windows with a null start or duration are dropped; a
        negative end is clamped to 0 and windows ending before they start are
        dropped. Overlapping windows are not aggregated (see
        :func:`~pricu.data.concepts.expand_aggregated`).

        Returns:
            A :class:`TsTable` without the duration column.
        """
        idx, dur = self.index_var, self.dur_var
        interval_us = int(self.interval.total_seconds() * 1_000_000)

        # Output keeps id_vars + index + data columns; dur_var is dropped.
        keep_cols = [c for c in self.df.columns if c != dur]

        work = (
            self.df.drop_nulls(subset=[idx, dur])
            .with_columns(
                pl.col(idx).dt.total_microseconds().alias("__start_us__"),
                (pl.col(idx) + pl.col(dur)).dt.total_microseconds().alias("__end_us__"),
            )
            # R clamps a negative window end to 0 before the start<=end filter.
            .with_columns(pl.col("__end_us__").clip(lower_bound=0))
            .filter(pl.col("__start_us__") <= pl.col("__end_us__"))
            .with_columns(
                ((pl.col("__end_us__") - pl.col("__start_us__")) // interval_us + 1)
                .cast(pl.UInt32)
                .alias("__n_steps__")
            )
        )

        expanded = (
            work.with_columns(
                pl.int_ranges(0, pl.col("__n_steps__"), dtype=pl.UInt32).alias("__step__")
            )
            .explode("__step__")
            .with_columns(
                (pl.col("__start_us__") + pl.col("__step__").cast(pl.Int64) * interval_us)
                .cast(pl.Duration("us"))
                .alias(idx)
            )
            .select(keep_cols)
        )

        return TsTable(
            expanded,
            id_vars=self.id_vars,
            index_var=idx,
            interval=self.interval,
            bin_mode=self.bin_mode,
            units=self._copy_units(),
            validate=False,
        )


def wrap_callback_result(
    result: pl.DataFrame | IdTable | TsTable | WinTable | None,
    source: IdTable | TsTable | WinTable,
) -> IdTable | TsTable | WinTable | pl.DataFrame | None:
    """Re-wrap a callback's bare DataFrame result using *source* table's metadata.

    If *result* is already a typed table or ``None``, return it as-is.
    If it is a bare :class:`polars.DataFrame`, reconstruct via
    ``source._reconstruct()`` so the metadata (id_vars, index_var,
    interval, …) is preserved.
    """
    if result is None or isinstance(result, (IdTable, TsTable, WinTable)):
        return result
    if isinstance(result, pl.DataFrame):
        return source._reconstruct(result)
    return result


# Public names of the time columns on loader outputs (``load_concept`` /
# ``load_concepts``). Internally, tables keep the source column names.
TIME_VAR = "time"
DUR_VAR = "duration"


def standardize_time_names(tbl: IdTable | TsTable | WinTable) -> IdTable | TsTable | WinTable:
    """Rename the index and any ``WinTable`` duration column to the public names.

    The index becomes :data:`TIME_VAR` (``"time"``) and a ``WinTable``
    duration column becomes :data:`DUR_VAR` (``"duration"``). Id columns,
    values, row order and other metadata are unchanged. An ``IdTable`` or a
    table that already uses the public names is returned as is, so the
    function is idempotent.

    The table is rebuilt explicitly. :meth:`TsTable.rename` would degrade it
    to an ``IdTable`` once the index column is gone.

    Raises:
        ValueError: If a data column already carries one of the public names.
    """
    if not isinstance(tbl, TsTable):
        return tbl
    mapping: dict[str, str] = {}
    if tbl.index_var != TIME_VAR:
        mapping[tbl.index_var] = TIME_VAR
    if isinstance(tbl, WinTable) and tbl.dur_var != DUR_VAR:
        mapping[tbl.dur_var] = DUR_VAR
    if not mapping:
        return tbl
    clash = set(mapping.values()) & set(tbl.df.columns)
    if clash:
        raise ValueError(f"cannot standardize time columns: {sorted(clash)} already present")
    df = tbl.df.rename(mapping)
    units = dict(tbl.units) if tbl.units else None
    if isinstance(tbl, WinTable):
        return WinTable(
            df,
            id_vars=list(tbl.id_vars),
            index_var=TIME_VAR,
            interval=tbl.interval,
            dur_var=DUR_VAR,
            bin_mode=tbl.bin_mode,
            units=units,
            validate=False,
            _finalize=False,
        )
    return TsTable(
        df,
        id_vars=list(tbl.id_vars),
        index_var=TIME_VAR,
        interval=tbl.interval,
        bin_mode=tbl.bin_mode,
        units=units,
        validate=False,
        _finalize=False,
    )
