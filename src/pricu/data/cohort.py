"""Per-stay windows and grids for multivariate extraction (see :func:`extract_ts`).

These provide the windowing and grid steps that cohort-extraction pipelines
built on ricu rely on. The R equivalents are ``stay_windows``
(``data-utils.R``), ``expand`` / ``fill_gaps`` (``utils-ts.R``) and the
grid mapping such pipelines implement on top of them.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Literal, cast

import polars as pl

from pricu.core.merge import PatientIds, _merge_patid, _rebuild
from pricu.core.tables import (
    BinMode,
    IdTable,
    TsTable,
    WinTable,
    _snap_duration_expr,
    standardize_time_names,
)
from pricu.data.concepts import (
    _check_mergeable,
    _load_concepts_raw,
    _merge_loaded,
    expand_aggregated,
    resolve_id_var,
)
from pricu.data.env import SourceEnv
from pricu.data.id_windows import id_map

logger = logging.getLogger(__name__)


def _coerce_join_id(
    df_a: pl.DataFrame, df_b: pl.DataFrame, id_var: str
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Cast a shared id column to a common dtype before joining two frames.

    A source may store the same id as ``Int64`` in one table and
    ``Float64`` in another, which makes a join raise. Prefers ``Int64``, as
    :func:`pricu.core.merge._merge_two` does.
    """
    dt_a = df_a.schema[id_var]
    dt_b = df_b.schema[id_var]
    if dt_a == dt_b:
        return df_a, df_b
    target = pl.Int64 if (dt_a.is_integer() or dt_b.is_integer()) else dt_a
    return (
        df_a.with_columns(pl.col(id_var).cast(target)),
        df_b.with_columns(pl.col(id_var).cast(target)),
    )


def stay_windows(
    env: SourceEnv,
    *,
    id_type: str | None = "icustay",
    win_type: str | None = None,
    in_time: str = "start",
    out_time: str = "end",
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    patient_ids: PatientIds | None = None,
) -> IdTable:
    """Return the start and end of each stay, as ricu's ``stay_windows``.

    Args:
        env: Attached source.
        id_type: Id level of the rows (e.g. ``"icustay"``, ``"hadm"``).
            ``None``: the finest level of the source.
        win_type: Id level whose start and end are used. ``None``: *id_type*.
        in_time: Name of the start column.
        out_time: Name of the end column.
        interval: Start and end are binned to this interval (unless it is 1
            minute). Use the interval of the data.
        bin_mode: Binning of start and end (:class:`~pricu.BinMode`); must
            match the data for :func:`expand_to_grid`.
        patient_ids: Restrict to these stays (see :func:`~pricu.load_concept`).

    Returns:
        An :class:`~pricu.IdTable` ``[<id>, in_time, out_time]`` with
        ``Duration`` times, one row per stay; its ``bin_mode`` is *bin_mode*.
    """
    win_type = win_type or id_type
    id_var = resolve_id_var(env.config, id_type)
    win_var = resolve_id_var(env.config, win_type)

    df = id_map(env, id_var, win_var, in_time, out_time)

    # Snap window bounds to the interval grid (R: re_time when interval != 1min).
    if interval != timedelta(minutes=1):
        interval_us = int(interval.total_seconds() * 1_000_000)
        df = df.with_columns(
            [
                _snap_duration_expr(c, interval_us, bin_mode)
                for c in (in_time, out_time)
                if c in df.columns
            ]
        )

    windows = IdTable(df, id_vars=[id_var], bin_mode=bin_mode, validate=False, _finalize=False)

    if patient_ids is not None:
        # _merge_patid keeps the table class and bin_mode.
        windows = _merge_patid(windows, patient_ids, id_var)

    return windows


def clip_max_len(
    windows: IdTable,
    max_len: timedelta,
    *,
    start_var: str = "start",
    end_var: str = "end",
    reference: Literal["window", "data"] = "window",
    data: TsTable | None = None,
    interval: timedelta | None = None,
) -> IdTable:
    """Cap each window at a maximum length.

    Args:
        windows: Windows, as from :func:`stay_windows`.
        max_len: Maximum length.
        start_var: Start column.
        end_var: End column.
        reference: ``"window"``: cap the end at ``start + max_len``.
            ``"data"``: at the first observation in *data* plus *max_len*
            (the window start for stays without data); requires *data*.
        data: Time series for ``reference="data"``.
        interval: Bin the capped end to this interval, with the windows'
            ``bin_mode``. ``None`` or 1 minute: no binning (enough when
            *max_len* is a multiple of the interval).

    Returns:
        The windows with capped ends.

    Raises:
        ValueError: If *reference* is invalid, or ``"data"`` without *data*.
    """
    if reference == "window":
        df = windows.df.with_columns(
            pl.min_horizontal(pl.col(end_var), pl.col(start_var) + max_len).alias(end_var)
        )
    elif reference == "data":
        if data is None:
            raise ValueError("clip_max_len(reference='data') requires `data`")
        id_var = windows.id_vars[0]
        first_obs = data.df.group_by(id_var, maintain_order=True).agg(
            pl.col(data.index_var).min().alias("__first_obs__")
        )
        # Align id dtype (a source may mix Int64/Float64 ids across tables).
        win_df, first_obs = _coerce_join_id(windows.df, first_obs, id_var)
        df = (
            win_df.join(first_obs, on=id_var, how="left")
            .with_columns(
                pl.min_horizontal(
                    pl.col(end_var),
                    pl.coalesce(pl.col("__first_obs__"), pl.col(start_var)) + max_len,
                ).alias(end_var)
            )
            .drop("__first_obs__")
        )
    else:
        raise ValueError(f"reference must be 'window' or 'data', got {reference!r}")

    if interval is not None and interval != timedelta(minutes=1):
        # Re-snap with the windows' bin_mode so a max_len that is not a
        # multiple of the interval cannot push the capped end off the grid
        # (under RIGHT this can also happen when the start was not on the grid).
        interval_us = int(interval.total_seconds() * 1_000_000)
        snap_mode = windows.bin_mode or BinMode.LEFT
        df = df.with_columns(_snap_duration_expr(end_var, interval_us, snap_mode))

    # _rebuild keeps the table class and bin_mode.
    return _rebuild(windows, df)


def clip_to_windows(
    data: TsTable,
    windows: IdTable,
    *,
    start_var: str = "start",
    end_var: str = "end",
) -> TsTable:
    """Keep the rows of *data* with ``start <= time <= end`` of their stay's window.

    Args:
        data: Time series.
        windows: Windows, as from :func:`stay_windows`. Stays without a window
            are dropped.
        start_var: Start column.
        end_var: End column.

    Returns:
        The clipped time series.
    """
    id_var = windows.id_vars[0]
    idx = data.index_var
    # Align id dtype (a source may mix Int64/Float64 ids across tables).
    data_df, win = _coerce_join_id(data.df, windows.df.select([id_var, start_var, end_var]), id_var)

    kept = (
        data_df.join(win, on=id_var, how="inner")
        .filter((pl.col(idx) >= pl.col(start_var)) & (pl.col(idx) <= pl.col(end_var)))
        .drop([start_var, end_var])
    )

    return cast(TsTable, _rebuild(data, kept))


def expand_to_grid(
    data: TsTable,
    windows: IdTable,
    *,
    start_var: str = "start",
    end_var: str = "end",
    clip: bool = False,
    max_grid_span: timedelta | None = timedelta(days=183),
    aggregate: bool | str | None = None,
) -> TsTable:
    """Place a time series on the full grid of each stay's window.

    Every time step of each window gets a row, with nulls where there is no
    observation.

    Args:
        data: Time series, e.g. from :func:`~pricu.load_concepts`. Its
            ``bin_mode`` must be ``LEFT`` or ``RIGHT`` and match the windows'.
        windows: Windows, as from :func:`stay_windows`.
        start_var: Start column.
        end_var: End column.
        clip: ``True``: the grid is the window; data outside it are dropped.
            ``False``: the grid also covers the stay's data outside the window.
        max_grid_span: Longer grids are cut to this span from their start,
            with a warning. ``None``: no cap.
        aggregate: For a :class:`~pricu.WinTable`, how overlapping windows are
            aggregated after expansion (see
            :func:`~pricu.data.concepts.expand_aggregated`).

    Returns:
        A :class:`~pricu.TsTable`, one row per stay and time step (more where
        *data* has several rows per time step, e.g. overlapping windows with
        ``aggregate=False``).

    Raises:
        ValueError: If the ``bin_mode`` of *data* is irregular or differs
            from that of *windows*.
    """
    if isinstance(data, WinTable):
        data = expand_aggregated(data, aggregate)

    if data.bin_mode not in (BinMode.LEFT, BinMode.RIGHT):
        raise ValueError(
            f"expand_to_grid requires a regular grid (bin_mode LEFT/RIGHT), got {data.bin_mode}"
        )

    # The grid uses the windows' bin_mode (set by ``stay_windows``), or LEFT
    # for windows built without one. ``data.bin_mode`` must match; otherwise
    # the data's timestamps sit on a different sub-grid than the window bounds
    # and the left join silently misses every cell.
    grid_bin_mode = windows.bin_mode if windows.bin_mode is not None else BinMode.LEFT
    if data.bin_mode != grid_bin_mode:
        raise ValueError(
            f"expand_to_grid: windows.bin_mode={grid_bin_mode} does not match "
            f"data.bin_mode={data.bin_mode}. Re-run stay_windows with "
            f"bin_mode={data.bin_mode} or reload concepts with "
            f"bin_mode={grid_bin_mode}."
        )

    id_var = windows.id_vars[0]
    idx = data.index_var
    interval = data.interval

    # Align the id dtype between windows and data (see _coerce_join_id).
    win_df, data_df = _coerce_join_id(windows.df, data.df, id_var)

    bounds = win_df.select([id_var, start_var, end_var]).unique()

    if not clip:
        # Extend each window to cover the stay's data so that out-of-window
        # observations survive the grid join.
        obs_bounds = data_df.group_by(id_var, maintain_order=True).agg(
            pl.col(idx).min().alias("__obs_min__"),
            pl.col(idx).max().alias("__obs_max__"),
        )
        bounds = (
            bounds.join(obs_bounds, on=id_var, how="left")
            .with_columns(
                pl.min_horizontal(start_var, "__obs_min__").alias(start_var),
                pl.max_horizontal(end_var, "__obs_max__").alias(end_var),
            )
            .drop(["__obs_min__", "__obs_max__"])
        )

    # Cap overly long spans (e.g. from a single bad timestamp) so the grid
    # size stays bounded.
    if max_grid_span is not None and bounds.height:
        span_us = int(max_grid_span.total_seconds() * 1_000_000)
        over = (
            pl.col(end_var).dt.total_microseconds() - pl.col(start_var).dt.total_microseconds()
        ) > span_us
        n_capped = bounds.select(over.sum()).item() or 0
        if n_capped:
            logger.warning(
                "expand_to_grid: %d window(s) exceed max_grid_span=%s; "
                "capping them to bound the grid size",
                n_capped,
                max_grid_span,
            )
            interval_us = int(interval.total_seconds() * 1_000_000)
            bounds = bounds.with_columns(
                pl.min_horizontal(pl.col(end_var), pl.col(start_var) + max_grid_span).alias(end_var)
            )
            # Re-snap the capped end so a max_grid_span that is not a multiple
            # of the interval cannot push the bound off the grid.
            if interval != timedelta(minutes=1):
                bounds = bounds.with_columns(
                    _snap_duration_expr(end_var, interval_us, grid_bin_mode)
                )

    # Expand window bounds to a dense grid via the vectorized WinTable.expand().
    grid_win = WinTable(
        bounds.with_columns((pl.col(end_var) - pl.col(start_var)).alias("__dur__")).select(
            [id_var, start_var, "__dur__"]
        ),
        id_vars=[id_var],
        index_var=start_var,
        interval=interval,
        dur_var="__dur__",
        bin_mode=grid_bin_mode,
        validate=False,
    )
    grid_df = grid_win.expand().df  # columns: [id_var, start_var]
    if start_var != idx:
        grid_df = grid_df.rename({start_var: idx})

    # Left-join data onto the grid: every (stay, step) cell survives.
    merged = grid_df.join(data_df, on=[id_var, idx], how="left")

    return TsTable(
        merged,
        id_vars=[id_var],
        index_var=idx,
        interval=interval,
        bin_mode=data.bin_mode,
        units=data.units,
        validate=False,
    )


def extract_ts(
    concepts: list[str],
    env: SourceEnv,
    *,
    id_type: str | None = "icustay",
    interval: timedelta = timedelta(hours=1),
    max_len: timedelta | None = None,
    clip: bool = False,
    max_grid_span: timedelta | None = timedelta(days=183),
    static: list[str] | None = None,
    patient_ids: PatientIds | None = None,
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    n_workers: int = 1,
) -> tuple[TsTable, IdTable]:
    """Load time series concepts on a per-stay grid, and static concepts per stay.

    Chains :func:`stay_windows`, :func:`clip_max_len` (with *max_len*),
    :func:`~pricu.load_concepts` and :func:`expand_to_grid`.

    Args:
        concepts: Time series concepts.
        env: Attached source.
        id_type: Id level of the stays. ``None``: the finest level of the
            source.
        interval: Grid interval.
        max_len: Cap each stay window at this length. ``None``: no cap.
        clip: See :func:`expand_to_grid`.
        max_grid_span: Cap on each stay's grid span, also used for the
            :meth:`~pricu.TsTable.fill_gaps` of composite concepts. ``None``:
            no cap.
        static: Static concepts, returned in *sta*. ``None``: *sta* holds only
            the stay ids.
        patient_ids: Restrict to these stays (see :func:`~pricu.load_concept`).
        bin_mode: See :func:`~pricu.load_concept`.
        aggregate: See :func:`~pricu.load_concept`; also applied to
            overlapping windows on the grid.
        n_workers: See :func:`~pricu.load_concepts`.

    Returns:
        The tuple ``(dyn, sta)`` of a :class:`~pricu.TsTable`
        ``[<id>, time, <concepts>]`` with one row per stay and time step and an
        :class:`~pricu.IdTable` of the static concepts with one row per stay
        (not repeated on the grid).

    Raises:
        ValueError: If *concepts* is empty, *concepts* / *static* hold
            concepts of the wrong kind, or as raised by
            :func:`~pricu.load_concepts` and :func:`expand_to_grid` (e.g. for
            an irregular *bin_mode*).
    """
    if not concepts:
        raise ValueError("extract_ts requires at least one dynamic concept")

    windows = stay_windows(
        env,
        id_type=id_type,
        interval=interval,
        bin_mode=bin_mode,
        patient_ids=patient_ids,
    )
    if max_len is not None:
        windows = clip_max_len(windows, max_len, interval=interval)

    # Dynamic concepts: load restricted to the cohort and check each concept's
    # kind (a static concept merged into the wide table would be repeated on
    # every row), then merge wide and grid. Pass max_grid_span on so the same
    # cap applies to the fill_gaps inside recurrent concepts (e.g. sofa) and
    # to the final grid; otherwise the internal fill_gaps default would still
    # truncate very long stays when the caller asked for no cap.
    _check_mergeable(concepts, aggregate)
    dyn_parts = _load_concepts_raw(
        concepts,
        env,
        patient_ids=windows,
        interval=interval,
        bin_mode=bin_mode,
        aggregate=aggregate,
        id_type=id_type,
        max_grid_span=max_grid_span,
        n_workers=n_workers,
    )
    wrong = [n for n, t in dyn_parts.items() if not isinstance(t, TsTable)]
    if wrong:
        raise ValueError(
            f"extract_ts: `concepts` must be time-series concepts; {wrong} are static. "
            "Pass static concepts via `static=`."
        )
    dyn_wide = standardize_time_names(_merge_loaded(dyn_parts, concepts, aggregate))
    assert isinstance(dyn_wide, TsTable)  # every part is a TsTable
    dyn = expand_to_grid(
        dyn_wide, windows, clip=clip, max_grid_span=max_grid_span, aggregate=aggregate
    )

    # Static concepts: a separate id-level table, one row per stay.
    id_var = windows.id_vars[0]
    if static:
        sta_parts = _load_concepts_raw(
            static,
            env,
            patient_ids=windows,
            id_type=id_type,
            n_workers=n_workers,
        )
        wrong = [n for n, t in sta_parts.items() if isinstance(t, TsTable)]
        if wrong:
            raise ValueError(
                f"extract_ts: `static` must be static (id_tbl) concepts; {wrong} are time series."
            )
        sta = _merge_loaded(sta_parts, static, None)
    else:
        sta = IdTable(
            windows.df.select(id_var).unique(),
            id_vars=[id_var],
            validate=False,
            _finalize=False,
        )

    return dyn, sta
