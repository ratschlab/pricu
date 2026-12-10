"""Stay-window computation and ID-level mapping.

Ports R's ``id_windows()`` and ``id_map()`` from ``data-utils.R``.
Each source has a specific helper that returns a DataFrame with columns
``[id1, id1_start, id1_end, id2, id2_start, id2_end, ...]`` where all
times are ``Duration("us")`` in integer minutes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import polars as pl

from pricu._threads import KeyedLocks
from pricu.data.env import (
    CacheToken,
    cache_get,
    cache_put,
    cache_token,
    clear_env_caches,
    register_env_cache,
)

if TYPE_CHECKING:
    from pricu.config.models import SourceConfig
    from pricu.data.env import SourceEnv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level caches
# ---------------------------------------------------------------------------

# Keyed by source name (see ``cache_get``).
_id_win_cache: dict[str, tuple[CacheToken, pl.DataFrame]] = {}
_id_map_cache: dict[tuple[str, str, str], tuple[CacheToken, pl.DataFrame]] = {}
register_env_cache(_id_win_cache)
register_env_cache(_id_map_cache)
# Single-flight fills: concurrent concept loads compute each entry once.
_id_win_locks = KeyedLocks()
_id_map_locks = KeyedLocks()


def clear_id_caches(source_name: str | None = None) -> None:
    """Clear the cached id_windows, id_map and derived results.

    This includes the id upgrade maps and patient-level concept aggregates
    of :mod:`pricu.data.concepts` and the weight callbacks.

    Args:
        source_name: Only the entries of this source. ``None``: all of them.
    """
    clear_env_caches(source_name)


# ---------------------------------------------------------------------------
# Helper: integer-minutes Duration from various inputs
# ---------------------------------------------------------------------------


def _int_minutes_dur(expr: pl.Expr) -> pl.Expr:
    """Cast a numeric (already in minutes) to truncated integer minutes as Duration(us).

    Matches R's ``as.difftime(x, units="mins")`` for eICU-style integer offsets.
    """
    return (expr.cast(pl.Int64) * 60_000_000).cast(pl.Duration("us"))


def _datetime_diff_floor_minutes(time_expr: pl.Expr, origin_expr: pl.Expr) -> pl.Expr:
    """``floor(difftime(time, origin, units="mins"))`` → Duration(us).

    Matches R's ``as_dt_min(x, y)`` which is ``floor(difftime(x, y, units="mins"))``.
    """
    diff_us = (time_expr - origin_expr).dt.total_microseconds()
    floored_mins = (diff_us / 60_000_000).floor().cast(pl.Int64)
    return (floored_mins * 60_000_000).cast(pl.Duration("us"))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def id_windows(env: SourceEnv) -> pl.DataFrame:
    """Compute stay windows for all ID levels.

    Returns a DataFrame with columns ``[id1, id1_start, id1_end, ...]``
    where times are ``Duration("us")`` in integer minutes and the innermost
    (highest-position) ID's start is always 0.

    Results are cached per source name; an environment reading another data
    directory discards them with a warning.
    """
    key = env.config.name
    hit = cache_get(_id_win_cache, key, env)
    if hit is not None:
        return hit
    with _id_win_locks(key):
        hit = cache_get(_id_win_cache, key, env)
        if hit is not None:
            return hit
        token = cache_token(env)
        # Dispatch to source-specific helper
        helper = _resolve_helper(env)
        result = helper(env)
        cache_put(_id_win_cache, key, token, result)
        return result


def id_map(
    env: SourceEnv,
    id_var: str,
    win_var: str,
    in_time: str | None = None,
    out_time: str | None = None,
) -> pl.DataFrame:
    """Extract an ID mapping with optional start/end times.

    Ports R's ``id_map()`` (data-utils.R:827-855).

    Parameters
    ----------
    env : SourceEnv
    id_var : Column name of the ID to key on.
    win_var : Column name of the window ID whose start/end times are returned.
    in_time : If not None, include ``{win_var}_start`` renamed to this.
    out_time : If not None, include ``{win_var}_end`` renamed to this.
    """
    cache_key = (env.config.name, id_var, win_var)
    base = cache_get(_id_map_cache, cache_key, env)
    if base is None:
        with _id_map_locks(cache_key):
            base = cache_get(_id_map_cache, cache_key, env)
            if base is None:
                token = cache_token(env)
                base = _id_map_helper(env, id_var, win_var)
                cache_put(_id_map_cache, cache_key, token, base)

    # Select requested columns
    io_start = f"{win_var}_start" if in_time is not None else None
    io_end = f"{win_var}_end" if out_time is not None else None

    cols = list(dict.fromkeys([id_var, win_var] + [c for c in (io_start, io_end) if c]))
    # Keep only columns that exist (win_var may equal id_var)
    cols = [c for c in cols if c in base.columns]
    result = base.select(cols)

    # Rename start/end if requested
    renames: dict[str, str] = {}
    if io_start is not None and in_time is not None and io_start in result.columns:
        renames[io_start] = in_time
    if io_end is not None and out_time is not None and io_end in result.columns:
        renames[io_end] = out_time
    if renames:
        result = result.rename(renames)

    return result


# ---------------------------------------------------------------------------
# id_map_helper  (R's id_map_helper.src_env)
# ---------------------------------------------------------------------------


def _id_map_helper(env: SourceEnv, id_var: str, win_var: str) -> pl.DataFrame:
    """Build the base id_map table from id_windows.

    Ports R's ``id_map_helper.src_env`` (data-utils.R:865-885).
    If ``id_var`` differs from the baseline (innermost) ID, rebases
    ``{win_var}_start/end`` by subtracting ``{id_var}_start``.
    """
    win = id_windows(env)

    # The baseline ID is the one whose _start is all 0 (innermost, highest position)
    cfg = env.config
    baseline_id = _baseline_id_var(cfg)

    io_vars = [f"{win_var}_start", f"{win_var}_end"]

    if id_var != baseline_id:
        # Rebase: subtract id_var's start from the window start/end
        rebase_col = f"{id_var}_start"
        win = win.with_columns(
            [(pl.col(v) - pl.col(rebase_col)).alias(v) for v in io_vars if v in win.columns]
        )

    # Keep only the columns we need: id_var, win_var, io_vars
    keep = list(dict.fromkeys([id_var, win_var] + [v for v in io_vars if v in win.columns]))
    keep = [c for c in keep if c in win.columns]
    # Deterministic row order, as in R: ``unique(map)`` keeps the first
    # occurrence and ``as_id_tbl(map, id_var)`` keys the result by ``id_var``.
    # R's ``id_windows()`` is keyed by the innermost id, so rows sharing an
    # ``id_var`` follow ``win_var`` order (exact when ``win_var`` is the
    # innermost id, the case of every id upgrade).  A bare ``unique()``
    # returns rows in an arbitrary, run-dependent order, and the rolling join
    # in ``_change_id`` breaks ties between equal window ends by that order.
    order = [c for c in dict.fromkeys([id_var, win_var]) if c in keep]
    result = win.select(keep).unique(maintain_order=True).sort(order, maintain_order=True)

    return result


def _baseline_id_var(cfg: SourceConfig) -> str:
    """Return the column name of the innermost (highest-position) ID level."""
    levels = sorted(cfg.id_cfg.values(), key=lambda x: x.position, reverse=True)
    return levels[0].id


# ---------------------------------------------------------------------------
# Source-specific helper registry and dispatch
# ---------------------------------------------------------------------------

_ID_WIN_REGISTRY: dict[str, Callable[[SourceEnv], pl.DataFrame]] = {}


def _resolve_helper(env: SourceEnv) -> Callable[[SourceEnv], pl.DataFrame]:
    """Resolve the id_win_helper for a source using class_prefix fallback."""
    for prefix in env.config.class_prefix:
        if prefix in _ID_WIN_REGISTRY:
            return _ID_WIN_REGISTRY[prefix]
    # Also try source name itself
    if env.config.name in _ID_WIN_REGISTRY:
        return _ID_WIN_REGISTRY[env.config.name]
    raise NotImplementedError(
        f"id_win_helper not implemented for source '{env.config.name}' "
        f"(class_prefix={env.config.class_prefix})"
    )


def _register(
    *prefixes: str,
) -> Callable[[Callable[[SourceEnv], pl.DataFrame]], Callable[[SourceEnv], pl.DataFrame]]:
    """Decorator to register a helper for one or more class_prefix values."""

    def _deco(fn: Callable[[SourceEnv], pl.DataFrame]) -> Callable[[SourceEnv], pl.DataFrame]:
        for p in prefixes:
            _ID_WIN_REGISTRY[p] = fn
        return fn

    return _deco


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------


def _sorted_id_cfg(cfg: SourceConfig) -> list[tuple[str, Any]]:
    """Return id_cfg items sorted by position descending (innermost first)."""
    return sorted(cfg.id_cfg.items(), key=lambda kv: kv[1].position, reverse=True)


# ---------------------------------------------------------------------------
# eICU  (R's id_win_helper.eicu_env)
# ---------------------------------------------------------------------------


@_register("eicu_demo", "eicu")
def _eicu_id_win(env: SourceEnv) -> pl.DataFrame:
    """Ports ``id_win_helper.eicu_env`` (data-utils.R:347-370).

    eICU stores all ID columns in the ``patient`` table with times as
    integer minute offsets from ICU admission. Missing start columns
    (like ``unitadmitoffset``) are filled with 0.
    """
    cfg = env.config
    levels = _sorted_id_cfg(cfg)  # innermost first (icustay pos=2, hadm pos=1)

    ids = [lv.id for _name, lv in levels]
    starts = [lv.start for _name, lv in levels]
    ends = [lv.end for _name, lv in levels]

    # Load the patient table
    patient_df = env["patient"].df
    available_cols = set(patient_df.columns)

    # Select ID and time columns that exist
    select_cols = list(ids)
    for s in starts:
        if s is not None and s in available_cols:
            select_cols.append(s)
    for e in ends:
        if e is not None and e in available_cols:
            select_cols.append(e)
    select_cols = list(dict.fromkeys(select_cols))  # deduplicate, preserve order

    res = patient_df.select(select_cols)

    # Fill missing start columns with 0
    for s in starts:
        if s is not None and s not in res.columns:
            res = res.with_columns(pl.lit(0).alias(s))

    # Convert all start/end values to Duration(us) — already in integer minutes
    time_cols = []
    for s in starts:
        if s is not None:
            time_cols.append(s)
    for e in ends:
        if e is not None:
            time_cols.append(e)

    res = res.with_columns([_int_minutes_dur(pl.col(c)).alias(c) for c in time_cols])

    # Rename to {level_name}_start, {level_name}_end and reorder
    rename_map = {}
    for _name, lv in levels:
        if lv.start is not None:
            rename_map[lv.start] = f"{lv.id}_start"
        if lv.end is not None:
            rename_map[lv.end] = f"{lv.id}_end"

    res = res.rename(rename_map)

    # Reorder: [id1, id1_start, id1_end, id2, id2_start, id2_end, ...]
    # R's order_rename: c(id_var, paste0(id_var, "_start"), paste0(id_var, "_end"))
    ordered_cols = []
    for _name, lv in levels:
        ordered_cols.append(lv.id)
        ordered_cols.append(f"{lv.id}_start")
        ordered_cols.append(f"{lv.id}_end")
    ordered_cols = [c for c in ordered_cols if c in res.columns]
    res = res.select(ordered_cols)

    return res


# ---------------------------------------------------------------------------
# Cascading-merge helpers (MIIV, MIMIC-style absolute timestamps)
# ---------------------------------------------------------------------------


def _cascading_merge_id_win(
    env: SourceEnv,
    *,
    shift_year: bool = False,
) -> pl.DataFrame:
    """Shared cascading merge logic for sources with absolute timestamps.

    Ports ``id_win_helper.miiv_env`` (data-utils.R:664-692).

    1. Sort id_cfg by position descending (innermost first)
    2. For each level, load [id, start, end, aux_ids...]
    3. Cascading merge by shared columns
    4. Convert all start/end to floor(difftime(x, baseline_start)) → Duration
    5. Rename to {id}_start, {id}_end
    """
    cfg = env.config
    levels = _sorted_id_cfg(cfg)  # innermost first

    starts = [lv.start for _name, lv in levels]
    ends = [lv.end for _name, lv in levels]

    # Build per-level DataFrames with aux columns for joining
    tables: list[pl.DataFrame] = []
    for i, (_name, lv) in enumerate(levels):
        tbl_df = env[lv.table].df
        cols_to_select = [lv.id]
        if lv.start is not None:
            cols_to_select.append(lv.start)
        if lv.end is not None:
            cols_to_select.append(lv.end)

        # Aux IDs: for MIIV, the first (innermost) table includes IDs from
        # subsequent levels for joining. R uses: c(as.list(ids[-1L]), age)
        # for miiv, c(as.list(ids[-1L]), list(NULL)) for mimic.
        if i < len(levels) - 1:
            # Not the last (broadest) level: add subsequent level IDs as aux
            for j in range(i + 1, len(levels)):
                aux_id = levels[j][1].id
                if aux_id not in cols_to_select and aux_id in tbl_df.columns:
                    cols_to_select.append(aux_id)

        # MIIV special: innermost table also needs anchor_age for shift_year
        if shift_year and i == 0 and "anchor_age" in tbl_df.columns:
            cols_to_select.append("anchor_age")

        # For the last (broadest) level in MIIV: also pull anchor_age
        if shift_year and i == len(levels) - 1 and "anchor_age" in tbl_df.columns:
            if "anchor_age" not in cols_to_select:
                cols_to_select.append("anchor_age")

        cols_to_select = list(dict.fromkeys(cols_to_select))
        cols_to_select = [c for c in cols_to_select if c in tbl_df.columns]
        tables.append(tbl_df.select(cols_to_select))

    # Cascading merge: Reduce(merge_on_intersection, tables)
    res = tables[0]
    for t in tables[1:]:
        shared = list(set(res.columns) & set(t.columns))
        res = res.join(t, on=shared, how="inner")

    # MIIV special case: shift_year(anchor_year, anchor_age)
    # R: list(as.POSIXct(paste0(x - y, "-01-01")), NULL)
    # Replaces the broadest level's start col with a synthetic birth datetime
    if shift_year:
        broadest_start = starts[-1]  # last = broadest
        if broadest_start is not None and "anchor_age" in res.columns:
            res = res.with_columns(
                (
                    pl.date(pl.col(broadest_start) - pl.col("anchor_age"), 1, 1)
                    .dt.combine(pl.time(0, 0, 0))
                    .cast(pl.Datetime("us"))
                ).alias(broadest_start)
            ).drop("anchor_age")

    # Convert all start/end columns: floor(difftime(x, baseline_start, units="mins"))
    # baseline_start is the start of the FIRST (innermost) level
    baseline_start = starts[0]

    time_cols = []
    for s in starts:
        if s is not None:
            time_cols.append(s)
    for e in ends:
        if e is not None:
            time_cols.append(e)

    # Remove duplicates while preserving order
    time_cols = list(dict.fromkeys(time_cols))
    # Filter to columns that actually exist in the DataFrame
    time_cols = [c for c in time_cols if c in res.columns]

    if baseline_start is not None:
        res = res.with_columns(
            [
                _datetime_diff_floor_minutes(pl.col(c), pl.col(baseline_start)).alias(c)
                for c in time_cols
            ]
        )

    # Rename: start_col → {id}_start, end_col → {id}_end
    rename_map = {}
    for _name, lv in levels:
        if lv.start is not None:
            rename_map[lv.start] = f"{lv.id}_start"
        if lv.end is not None:
            rename_map[lv.end] = f"{lv.id}_end"
    res = res.rename(rename_map)

    # Reorder: [id1, id1_start, id1_end, id2, ...]
    ordered_cols = []
    for _name, lv in levels:
        ordered_cols.append(lv.id)
        ordered_cols.append(f"{lv.id}_start")
        ordered_cols.append(f"{lv.id}_end")
    ordered_cols = [c for c in ordered_cols if c in res.columns]
    res = res.select(ordered_cols)

    return res


@_register('miiv', 'miiv_demo')
def _miiv_id_win(env: SourceEnv) -> pl.DataFrame:
    """Ports ``id_win_helper.miiv_env`` (data-utils.R:664-692)."""
    return _cascading_merge_id_win(env, shift_year=True)


# Also register mimic variants that use the same cascading merge pattern
@_register("mimic", "mimic_demo")
def _mimic_id_win(env: SourceEnv) -> pl.DataFrame:
    """Ports ``id_win_helper.mimic_env`` (data-utils.R:319-343)."""
    return _cascading_merge_id_win(env, shift_year=False)


@_register("aumc")
def _aumc_id_win(env: SourceEnv) -> pl.DataFrame:
    """Ports ``id_win_helper.aumc_env`` (data-utils.R:633-660).

    AUMC stores both patient and icustay IDs in the ``admissions`` table.
    Raw timestamps are integer milliseconds; convert via ``ms_as_mins`` (R)
    = ``floor(x / 60000)`` minutes → Duration. Patient-level start
    (``firstadmittedat``) is not present in the table; fill with 0.
    """
    cfg = env.config
    levels = _sorted_id_cfg(cfg)  # innermost first: icustay, patient

    ids = [lv.id for _name, lv in levels]
    starts = [lv.start for _name, lv in levels]
    ends = [lv.end for _name, lv in levels]

    adm = env["admissions"].df
    available = set(adm.columns)

    select_cols = list(ids)
    for s in starts:
        if s is not None and s in available and s not in select_cols:
            select_cols.append(s)
    for e in ends:
        if e is not None and e in available and e not in select_cols:
            select_cols.append(e)

    res = adm.select(select_cols)

    # Fill missing start columns with 0 (matches R's `res[, c(missing) := 0L]`)
    for s in starts:
        if s is not None and s not in res.columns:
            res = res.with_columns(pl.lit(0).alias(s))

    # Convert ms → minutes via floor(x / 60000) for all time cols
    time_cols: list[str] = []
    for col in starts + ends:
        if col is not None and col not in time_cols:
            time_cols.append(col)
    res = res.with_columns(
        [
            ((pl.col(c).cast(pl.Float64, strict=False) / 60_000.0).floor().cast(pl.Int64)).alias(c)
            for c in time_cols
        ]
    )

    # Rebase all start/end columns by the innermost level's start (admittedat).
    # ``ricu``'s ``id_map_helper`` performs this rebasing when ``id_var`` differs
    # from the broadest id-tbl key; pricu does it once here so the convention
    # (innermost_start = 0, end = LOS in minutes) is consistent with other
    # multi-level sources (mimic, miiv, eicu, …).  Without it, ``los_icu``
    # would be computed from the absolute ``dischargedat``.
    baseline_start = starts[0]  # innermost = admissionid -> "admittedat"
    if baseline_start is not None and baseline_start in res.columns:
        res = res.with_columns([(pl.col(c) - pl.col(baseline_start)).alias(c) for c in time_cols])

    res = res.with_columns(
        [(pl.col(c) * 60_000_000).cast(pl.Duration("us")).alias(c) for c in time_cols]
    )

    rename_map: dict[str, str] = {}
    for _name, lv in levels:
        if lv.start is not None:
            rename_map[lv.start] = f"{lv.id}_start"
        if lv.end is not None:
            rename_map[lv.end] = f"{lv.id}_end"
    res = res.rename(rename_map)

    ordered_cols = []
    for _name, lv in levels:
        ordered_cols.append(lv.id)
        ordered_cols.append(f"{lv.id}_start")
        ordered_cols.append(f"{lv.id}_end")
    ordered_cols = [c for c in ordered_cols if c in res.columns]
    return res.select(ordered_cols)


@_register("hirid")
def _hirid_id_win(env: SourceEnv) -> pl.DataFrame:
    """Ports ``id_win_helper.hirid_env`` (data-utils.R:595-629).

    HiRID has no explicit discharge time.  The ICU stay endpoint is the
    maximum observation timestamp per patient.

    Single ID level: ``icustay`` (``patientid``, position 1).
    """
    # max(datetime) per patientid; a lazy scan, since this table can be very large
    obs_max = (
        env["observations"]
        .lazy()
        .group_by("patientid")
        .agg(pl.col("datetime").max().alias("__end__"))
        .collect()
    )

    # admissiontime from general table
    general = env["general"].df.select(["patientid", "admissiontime"])

    # Inner join: only patients present in both tables
    tbl = general.join(obs_max, on="patientid", how="inner")

    # Convert to Duration relative to admissiontime (integer minutes)
    baseline = pl.col("admissiontime")
    tbl = tbl.with_columns(
        _datetime_diff_floor_minutes(baseline, baseline).alias("patientid_start"),
        _datetime_diff_floor_minutes(pl.col("__end__"), baseline).alias("patientid_end"),
    )

    return tbl.select(["patientid", "patientid_start", "patientid_end"])


#: SICdb column that places a case on its patient's timeline: seconds from the
#: patient's first admission to the case's admission.
_SIC_CASE_OFFSET = "offsetafterfirstadmission"


@_register("sic")
def _sic_id_win(env: SourceEnv) -> pl.DataFrame:
    """Stay windows of SICdb, anchored at each case's ICU admission.

    SICdb times are seconds since the case's first admission to a ward, which
    can precede the ICU stay (e.g. by a surgery). Both id levels live in
    ``cases``; the config names the case's ICU admission (``icuoffset``) and
    end (``timeofstay``), and the patient's end (``offsetofdeath``, an
    offset of each case). The patient level has no start column: its
    timeline starts at the patient's first admission, and
    ``offsetafterfirstadmission`` places each case on it (0 if missing).

    In seconds, with ``base = coalesce(offsetafterfirstadmission, 0)`` and
    ``sta = base + icuoffset`` (the case's ICU admission on the patient's
    timeline):

    - ``caseid_start = 0``, ``caseid_end = timeofstay - icuoffset``;
    - ``patientid_start = -sta``;
    - ``patientid_end = max(base + offsetofdeath) - sta``, the latest death
      time over the patient's cases (null if none is known).

    Each is rounded down to whole minutes once. The R reference uses the
    same windows (an in-memory patch of ``id_win_helper.sic_env``); stock
    ricu 0.6.3 loads data in the admission frame, adds ``icuoffset`` twice
    when moving to the patient and ignores ``offsetafterfirstadmission``.
    """
    levels = _sorted_id_cfg(env.config)  # innermost first: caseid, then patientid
    (_, case), (_, patient) = levels[0], levels[-1]
    if case.start is None or case.end is None or patient.end is None:
        raise ValueError("sic id_cfg needs a case start and end and a patient end")

    def _floor_min(expr: pl.Expr) -> pl.Expr:
        mins = (expr / 60).floor().cast(pl.Int64)
        return (mins * 60_000_000).cast(pl.Duration("us"))

    tbl = env["cases"].df
    cols = [case.id, patient.id, case.start, case.end, patient.end]
    base = pl.col(_SIC_CASE_OFFSET).cast(pl.Float64).fill_null(0.0)
    if _SIC_CASE_OFFSET not in tbl.columns:
        base = pl.lit(0.0)
    res = tbl.select(
        *(pl.col(c) for c in cols[:2]),
        *(pl.col(c).cast(pl.Float64) for c in dict.fromkeys(cols[2:])),
        base.alias("__base__"),
    ).with_columns((pl.col("__base__") + pl.col(case.start)).alias("__sta__"))
    res = res.with_columns(
        (pl.col("__base__") + pl.col(patient.end)).max().over(patient.id).alias("__death__")
    )
    return res.select(
        pl.col(case.id),
        pl.duration(microseconds=0).alias(f"{case.id}_start"),
        _floor_min(pl.col(case.end) - pl.col(case.start)).alias(f"{case.id}_end"),
        pl.col(patient.id),
        _floor_min(-pl.col("__sta__")).alias(f"{patient.id}_start"),
        _floor_min(pl.col("__death__") - pl.col("__sta__")).alias(f"{patient.id}_end"),
    )


