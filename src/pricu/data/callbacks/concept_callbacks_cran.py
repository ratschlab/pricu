"""Recursive concept callbacks of five derived concepts, ported from ricu 0.6.3.

pricu ships CRAN ricu 0.6.3's concept-dictionary config
(``src/pricu/config/concept_dict/*.json``). These callbacks consume the
sub-concepts that config declares:

- ``susp_inf``    uses ``abx``
- ``sofa_cardio`` uses ``dopa60/norepi60/dobu60/epi60``
- ``vent_ind``    uses ``vent_start/vent_end/mech_vent``
- ``supp_o2``     uses ``vent_ind``
- ``sofa_resp``   uses ``pafi/vent_ind``

This module implements those five callbacks against that vocabulary,
ported from the ricu 0.6.3 sources (``callback-resp.R``, ``callback-sofa.R``,
``callback-sep3.R``). ``sep3`` and ``news_score`` need no override: they
already consume the CRAN vocabulary (``[sofa, susp_inf]`` and
``[hr, avpu, supp_o2, o2sat, temp, sbp, resp]``) and only depend on
``susp_inf`` / ``supp_o2`` producing the right table.

``concept_callbacks.py`` registers them with
``CONCEPT_CALLBACKS.update(CRAN_OVERRIDES)`` at import time.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

from pricu.core.merge import _drop_sub_cols, _merge_tables, _rebuild
from pricu.core.tables import TsTable, WinTable
from pricu.data.callbacks.concept_callbacks import (
    _is_true,
    _warn_susp_inf_input_empty,
    collect_dots,
)
from pricu.data.callbacks.concept_callbacks import vent_window as _base_vent_window

if TYPE_CHECKING:
    from pricu.core.tables import IdTable

# ---------------------------------------------------------------------------
# Shared helper: expand(win_tbl, aggregate="any")
# ---------------------------------------------------------------------------


def _expand_any(win_tbl: TsTable | IdTable, col: str) -> TsTable | IdTable:
    """Port of R's ``expand(x, aggregate = "any")`` (``utils-ts.R``).

    Expands a :class:`WinTable` to one row per ``interval`` step and
    OR-combines rows that land in the same ``(id, time)`` bin, as R's
    ``expand()`` does for overlapping windows when ``aggregate`` is given.

    Other inputs (a plain :class:`TsTable`/`IdTable`, e.g. an empty
    placeholder) are returned unchanged.
    """
    if isinstance(win_tbl, WinTable):
        win_tbl = win_tbl.expand()
    if not isinstance(win_tbl, TsTable) or len(win_tbl) == 0:
        return win_tbl
    meta = win_tbl.meta_vars()
    agg_df = win_tbl.df.group_by(meta, maintain_order=True).agg(pl.col(col).any())
    return TsTable(
        agg_df,
        id_vars=win_tbl.id_vars,
        index_var=win_tbl.index_var,
        interval=win_tbl.interval,
        bin_mode=win_tbl.bin_mode,
        validate=False,
    )


# ---------------------------------------------------------------------------
# vent_ind — CRAN vocabulary: [vent_start, vent_end, mech_vent]
# ---------------------------------------------------------------------------


def vent_ind(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    match_win: timedelta = timedelta(hours=6),
    min_length: timedelta = timedelta(minutes=30),
) -> TsTable | IdTable:
    """CRAN ``vent_ind``: ventilation window from start/end/mech_vent events.

    R (ricu 0.6.3)::

        cnc <- c("vent_start", "vent_end", "mech_vent")
        if (has_rows(mech_vent)) {
          vent_ind <- !is.na(mech_vent)              # win_tbl if mech_vent has a dur
        } else {
          # subset vent_start/vent_end to TRUE, roll-join vent_end -> vent_start
          # (roll = -match_win, join key shifted back 1 min), dur = calc_dur,
          # keep dur >= min_length, aggregate(max), vent_ind = TRUE,
          # as_win_tbl(dur_var = "vent_dur")
        }

    The base callback ``vent_window`` implements the same algorithm (same
    roll-join, ``min_length`` and ``mech_vent`` branches; R: ``callback-cncpt.R``)
    and only names its output column ``vent_window``. Reuse it and rename the
    column.
    """
    result = _base_vent_window(
        sub_tables, interval=interval, match_win=match_win, min_length=min_length
    )
    if "vent_window" in result.columns:
        new_df = result.df.rename({"vent_window": "vent_ind"})
        result = _rebuild(result, new_df)
    return result


# ---------------------------------------------------------------------------
# supp_o2 — CRAN vocabulary: [vent_ind, fio2]
# ---------------------------------------------------------------------------


def supp_o2(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """CRAN ``supp_o2``: supplemental O2 indicator from ``vent_ind`` + ``fio2``.

    R::

        res <- merge(fio2, expand(vent_ind, aggregate = "any"), all = TRUE)
        res$supp_o2 <- is_true(vent_ind | fio2 > 21)

    Same merge/expand pattern as the base ``supp_o2`` callback, but on
    ``vent_ind`` instead of ``vent_window``.
    """
    cnc = ["vent_ind", "fio2"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    vent_tbl = tables["vent_ind"]
    fio2_tbl = tables["fio2"]

    vent_any = _expand_any(vent_tbl, "vent_ind")

    merged = _merge_tables([fio2_tbl, vent_any])
    new_df = merged.df
    if "vent_ind" not in new_df.columns:
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Boolean).alias("vent_ind"))
    if "fio2" not in new_df.columns:
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("fio2"))

    supp_expr = _is_true(_is_true(pl.col("vent_ind")) | _is_true(pl.col("fio2").gt(21))).alias(
        "supp_o2"
    )
    new_df = new_df.with_columns(supp_expr)

    result = _rebuild(merged, new_df)
    return _drop_sub_cols(result, cnc)


# ---------------------------------------------------------------------------
# sofa_resp — CRAN vocabulary: [pafi, vent_ind]
# ---------------------------------------------------------------------------


def sofa_resp(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """CRAN ``sofa_resp``: SOFA respiratory score from ``pafi`` + ``vent_ind``.

    R::

        dat <- merge(pafi, expand(vent_ind, aggregate = "any"), all = TRUE)
        dat[is_true(pafi < 200) & !is_true(vent_ind), pafi := 200]
        dat$sofa_resp <- score_calc(pafi)   # <100:4 <200:3 <300:2 <400:1 else 0

    The base ``sofa_resp`` callback computes ``pafi`` from ``po2``/``fio2``;
    CRAN's config supplies the ``pafi`` concept, so it is used as is. The
    score thresholds are the same.
    """
    cnc = ["pafi", "vent_ind"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    pafi_tbl = tables["pafi"]
    vent_tbl = tables["vent_ind"]

    vent_any = _expand_any(vent_tbl, "vent_ind")

    merged = _merge_tables([pafi_tbl, vent_any])
    new_df = merged.df
    if "pafi" not in new_df.columns:
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("pafi"))
    if "vent_ind" not in new_df.columns:
        new_df = new_df.with_columns(pl.lit(None, dtype=pl.Boolean).alias("vent_ind"))

    # dat[is_true(pafi<200) & !is_true(vent_ind), pafi := 200]
    new_df = new_df.with_columns(
        pl.when(_is_true(pl.col("pafi").lt(200)) & ~_is_true(pl.col("vent_ind")))
        .then(pl.lit(200.0))
        .otherwise(pl.col("pafi"))
        .alias("pafi")
    )

    score_expr = (
        pl.when(_is_true(pl.col("pafi").lt(100)))
        .then(pl.lit(4, dtype=pl.Int32))
        .when(_is_true(pl.col("pafi").lt(200)))
        .then(pl.lit(3, dtype=pl.Int32))
        .when(_is_true(pl.col("pafi").lt(300)))
        .then(pl.lit(2, dtype=pl.Int32))
        .when(_is_true(pl.col("pafi").lt(400)))
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("sofa_resp")
    )
    new_df = new_df.with_columns(score_expr)

    result = _rebuild(merged, new_df)
    return _drop_sub_cols(result, cnc)


# ---------------------------------------------------------------------------
# sofa_cardio — CRAN vocabulary: [map, dopa60, norepi60, dobu60, epi60]
# ---------------------------------------------------------------------------


def sofa_cardio(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
) -> TsTable | IdTable:
    """CRAN ``sofa_cardio``: SOFA cardiovascular score from gated ``*60`` rates.

    R::

        cnc <- c("map", "dopa60", "norepi60", "dobu60", "epi60")
        score_calc(map, dopa, norepi, dobu, epi):
          4 if dopa>15 | epi>0.1 | norepi>0.1
          3 if dopa>5 | (0<epi<=0.1) | (0<norepi<=0.1)
          2 if (0<dopa<=5) | dobu>0
          1 if map<70
          else 0

    The base ``sofa_cardio`` callback takes raw ``dopa/norepi/dobu/epi`` rates
    plus ``weight`` and normalises by body weight itself. CRAN's config instead
    supplies the ``dopa60``/``norepi60``/``dobu60``/``epi60`` sub-concepts
    (``vaso60`` callback: rates given for at least one hour), so no weight
    normalisation happens here.
    """
    cnc = ["map", "dopa60", "norepi60", "dobu60", "epi60"]
    res = collect_dots(cnc, sub_tables, merge=True)
    new_df = res.df

    for c in cnc:
        if c not in new_df.columns:
            new_df = new_df.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))

    score_expr = (
        pl.when(
            _is_true(pl.col("dopa60").gt(15))
            | _is_true(pl.col("epi60").gt(0.1))
            | _is_true(pl.col("norepi60").gt(0.1))
        )
        .then(pl.lit(4, dtype=pl.Int32))
        .when(
            _is_true(pl.col("dopa60").gt(5))
            | (_is_true(pl.col("epi60").gt(0)) & _is_true(pl.col("epi60").le(0.1)))
            | (_is_true(pl.col("norepi60").gt(0)) & _is_true(pl.col("norepi60").le(0.1)))
        )
        .then(pl.lit(3, dtype=pl.Int32))
        .when(
            (_is_true(pl.col("dopa60").gt(0)) & _is_true(pl.col("dopa60").le(5)))
            | _is_true(pl.col("dobu60").gt(0))
        )
        .then(pl.lit(2, dtype=pl.Int32))
        .when(_is_true(pl.col("map").lt(70)))
        .then(pl.lit(1, dtype=pl.Int32))
        .otherwise(pl.lit(0, dtype=pl.Int32))
        .alias("sofa_cardio")
    )
    new_df = new_df.with_columns(score_expr)

    result = _rebuild(res, new_df)
    return _drop_sub_cols(result, cnc)


# ---------------------------------------------------------------------------
# susp_inf — CRAN vocabulary: [abx, samp]
# ---------------------------------------------------------------------------


def susp_inf(
    sub_tables: dict[str, IdTable | TsTable],
    *,
    interval: timedelta | None = None,
    abx_win: timedelta = timedelta(hours=24),
    samp_win: timedelta = timedelta(hours=72),
) -> TsTable | IdTable:
    """CRAN ``susp_inf`` (default ``si_mode = "and"``): ``[abx, samp]`` co-occurrence.

    Port of R's ``si_and(si_abx(abx, abx_count_win=24h, abx_min_count=1),
    si_samp(aggregate(samp, list(samp = .N))), abx_win=24h, samp_win=72h)``

    - ``si_abx`` with the default ``abx_min_count = 1`` keeps every ``abx``
      row (no sliding-count filter applies).
    - ``si_samp`` counts ``samp`` rows per ``(id, time)`` and tests ``> 0``,
      which holds for every existing row, so it only de-duplicates ``samp``
      events per bin.
    - ``si_and`` roll-joins both ways: each ``abx`` event to the nearest
      ``samp`` event at or after it within ``abx_win``, each ``samp`` event to
      the nearest ``abx`` event at or after it within ``samp_win``; the matches
      are combined and de-duplicated.

    Same structure as the base ``susp_inf`` callback, keyed on the CRAN
    sub-concept ``abx`` instead of ``abx_ind``.
    """
    cnc = ["abx", "samp"]
    tables = collect_dots(cnc, sub_tables, merge=False)
    assert isinstance(tables, dict)

    abx_tbl = tables["abx"]
    samp_tbl = tables["samp"]

    if len(abx_tbl) == 0 or len(samp_tbl) == 0:
        _warn_susp_inf_input_empty("susp_inf", "abx", len(abx_tbl), len(samp_tbl))
        proto = samp_tbl if isinstance(samp_tbl, TsTable) else abx_tbl
        new_df = proto.df.head(0).select(proto.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("susp_inf"))
        return _rebuild(proto, new_df)

    # si_abx (abx_min_count=1, default): no-op on values, keep all rows.
    abx_df = abx_tbl.df.drop("abx") if "abx" in abx_tbl.columns else abx_tbl.df
    # si_samp: aggregate(.N) then samp > 0 — always TRUE for existing rows;
    # equivalent to just dropping the value column (dedup happens later).
    samp_df = samp_tbl.df
    if "samp" in samp_df.columns:
        samp_df = samp_df.drop("samp")

    if abx_df.height == 0 or samp_df.height == 0:
        proto = samp_tbl if isinstance(samp_tbl, TsTable) else abx_tbl
        new_df = proto.df.head(0).select(proto.meta_vars())
        new_df = new_df.with_columns(pl.lit(True).alias("susp_inf"))
        return _rebuild(proto, new_df)

    assert isinstance(abx_tbl, TsTable) and isinstance(samp_tbl, TsTable)
    id_vars = abx_tbl.id_vars
    abx_idx = abx_tbl.index_var
    samp_idx = samp_tbl.index_var

    # do_roll returns the lookup table's (y's) metadata — use samp's index
    # column name as the canonical index for the combined result.
    canon_idx = samp_idx
    if abx_idx != samp_idx:
        abx_df = abx_df.rename({abx_idx: canon_idx})

    # Coerce id_vars to matching dtypes for join_asof.
    for iv in id_vars:
        if abx_df[iv].dtype != samp_df[iv].dtype:
            abx_df = abx_df.with_columns(pl.col(iv).cast(pl.Int64))
            samp_df = samp_df.with_columns(pl.col(iv).cast(pl.Int64))

    abx_sorted = abx_df.sort(id_vars + [canon_idx])
    samp_sorted = samp_df.sort(id_vars + [canon_idx])

    # Roll 1: for each abx row, nearest samp row forward within abx_win.
    samp_with_marker = samp_sorted.with_columns(pl.lit(True).alias("__samp_matched__"))
    join1 = abx_sorted.join_asof(
        samp_with_marker, on=canon_idx, by=id_vars, strategy="forward", tolerance=abx_win
    )
    join1 = join1.filter(pl.col("__samp_matched__").is_not_null()).drop("__samp_matched__")

    # Roll 2: for each samp row, nearest abx row forward within samp_win.
    abx_with_marker = abx_sorted.with_columns(pl.lit(True).alias("__abx_matched__"))
    join2 = samp_sorted.join_asof(
        abx_with_marker, on=canon_idx, by=id_vars, strategy="forward", tolerance=samp_win
    )
    join2 = join2.filter(pl.col("__abx_matched__").is_not_null()).drop("__abx_matched__")

    combined = pl.concat([join1, join2], how="diagonal_relaxed")
    meta = id_vars + [canon_idx]
    combined = combined.unique(subset=meta, maintain_order=True)
    combined = combined.with_columns(pl.lit(True).alias("susp_inf"))

    return TsTable(
        combined,
        id_vars=id_vars,
        index_var=canon_idx,
        interval=samp_tbl.interval,
        bin_mode=samp_tbl.bin_mode,
        validate=False,
    )


# ---------------------------------------------------------------------------
# Public: overrides applied onto CONCEPT_CALLBACKS
# ---------------------------------------------------------------------------

CRAN_OVERRIDES: dict[str, object] = {
    "susp_inf": susp_inf,
    "sofa_cardio": sofa_cardio,
    "vent_ind": vent_ind,
    "supp_o2": supp_o2,
    "sofa_resp": sofa_resp,
}
