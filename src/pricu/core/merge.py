"""Generic table-algebra helpers: wide merge and cohort subsetting.

These functions are pure operations on :class:`IdTable` / :class:`TsTable` /
:class:`WinTable` objects — full-outer-join assembly, typed-table
reconstruction, and patient/stay cohort filtering. They live in ``core`` so
both the concept loader (``data/concepts.py``) and the recursive-concept
callbacks (``data/callbacks/concept_callbacks.py``) can reuse them without a
``data/ -> data/callbacks/`` import dependency.

``concept_callbacks.py`` re-exports ``_merge_tables`` / ``_merge_two`` /
``_drop_sub_cols`` / ``_rebuild`` for backward compatibility.

R equivalents: ``merge.id_tbl`` (``tbl-base.R``), ``reduce(merge, ...)`` and
``merge_patid`` (``concept-load.R``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import polars as pl

from pricu.core.tables import IdTable, TsTable, WinTable

logger = logging.getLogger(__name__)

# A patient/stay cohort: a plain id vector, a Polars Series, an IdTable, or a
# DataFrame carrying the id column.  Mirrors the acceptable inputs of R's
# ``merge_patid``.
PatientIds = list | pl.Series | IdTable | pl.DataFrame


def _merge_tables(
    tables: list[IdTable | TsTable],
) -> TsTable | IdTable:
    """Full-outer-join a list of tables on their shared meta_vars.

    Equivalent to R's ``reduce(merge, res, all = TRUE)``.
    Empty tables (0 rows) are skipped to avoid schema-mismatch issues.
    """

    if len(tables) == 1:
        return tables[0]

    # Filter out empty tables but remember their value columns
    non_empty = [t for t in tables if len(t) > 0]

    if not non_empty:
        # All tables empty — still union every column (as null) so
        # downstream consumers (e.g. rec_cncpt callbacks) find every
        # expected sub-concept column; returning only tables[0] would
        # silently drop the rest and break those callbacks.
        result = tables[0]
        for t in tables[1:]:
            add = [c for c in t.columns if c not in result.columns and c not in result.meta_vars()]
            for col in add:
                result = _rebuild(
                    result,
                    result.df.with_columns(pl.lit(None).cast(t.schema[col]).alias(col)),
                )
        return result

    result = _merge_non_empty(non_empty)

    # Add null columns for any empty tables' value columns
    for t in tables:
        if len(t) == 0:
            for col in t.columns:
                if col not in result.columns and col not in result.meta_vars():
                    result = _rebuild(
                        result,
                        result.df.with_columns(pl.lit(None).cast(t.schema[col]).alias(col)),
                    )

    return result


# A run of at least this many time-series tables is merged in a single pass
# instead of a chain of pairwise full joins. Below it the chain is as fast, and
# keeping it leaves small merges (most callback merges are two tables) untouched.
_MIN_TS_RUN = 3

# Key dtypes whose equality and ordering are exact (no NaN, no categorical
# remapping), so the sort-based key union equals the chain's join matching.
_SAFE_KEY_DTYPES = (pl.Duration, pl.Datetime, pl.String)


def _merge_non_empty(tables: Sequence[IdTable | TsTable]) -> TsTable | IdTable:
    """Left-fold ``_merge_two`` over *tables*, merging compatible runs in one pass.

    The result equals ``reduce(_merge_two, tables)`` up to row order:

    * a leading run of ``>= _MIN_TS_RUN`` mergeable ``TsTable`` s is merged by
      :func:`_merge_run` in a single pass whose cost scales with the total
      input size, instead of ``k - 1`` full outer joins that each copy the
      growing result;
    * a trailing run of ``>= 2`` mergeable ``IdTable`` s following a ``TsTable``
      result is first merged among themselves (small) and then joined onto the
      time series once, instead of once per static table.

    Everything else goes through the pairwise chain, so incompatible inputs
    (mismatching ``bin_mode``, key dtypes, duplicate or null keys, clashing
    value columns, ...) behave, and raise, exactly as in the chain.
    """
    result: IdTable | TsTable | None = None
    pos = 0
    ts_run = _mergeable_run(tables, TsTable)
    if len(ts_run) >= _MIN_TS_RUN:
        result, pos = _merge_run(ts_run, min_len=_MIN_TS_RUN)
    if result is None:
        result, pos = tables[0], 1

    # Start of the trailing all-static (exactly IdTable) part, if any.
    tail = len(tables)
    while tail > pos and type(tables[tail - 1]) is IdTable:
        tail -= 1
    for other in tables[pos:tail]:
        result = _merge_two(result, other)
    static = tables[tail:]

    if type(result) is TsTable and len(static) >= 2:
        id_run = _mergeable_run(static, IdTable)
        if len(id_run) == len(static) and _can_regroup_static(result, id_run):
            combined, _ = _merge_run(id_run, min_len=len(id_run))
            if combined is not None:
                return _merge_two(result, combined)

    for other in static:
        result = _merge_two(result, other)
    return result


def _data_cols(table: IdTable | TsTable) -> list[str]:
    meta = set(table.meta_vars())
    return [c for c in table.columns if c not in meta]


def _can_regroup_static(ts: TsTable, id_run: list[IdTable | TsTable]) -> bool:
    """True if ``ts ⋈ (id_1 ⋈ ... ⋈ id_k)`` equals ``(((ts ⋈ id_1) ⋈ ...) ⋈ id_k)``.

    Each ``ts ⋈ id_i`` is a full join on the id columns only. With *id_run* a
    :func:`_mergeable_run` (non-null ids; :func:`_merge_run` additionally
    refuses duplicate ids) that shares the time series'
    id columns and key dtypes, whose value columns clash with nothing, and where
    every table's units only describe its own columns (the chain drops a unit
    for a column that is merged only later), both sides yield the same rows,
    columns, dtypes and units (precedence ts > id_1 > ... > id_k either way).
    """
    ids = ts.id_vars
    if id_run[0].id_vars != ids or any(c not in ts.columns for c in ids):
        return False
    if ts.units and not set(ts.units) <= set(ts.columns):
        return False
    if any(ts.schema[c] != id_run[0].schema[c] for c in ids):
        return False
    taken = set(ts.columns)
    for t in id_run:
        data = _data_cols(t)
        if taken & set(data):
            return False
        taken.update(data)
        if t.units and not set(t.units) <= set(t.columns):
            return False
    return True


def _mergeable_run(tables: Sequence[IdTable | TsTable], kind: type) -> list[IdTable | TsTable]:
    """Longest prefix of *tables* eligible for :func:`_merge_run`.

    Members must be exactly *kind* (no ``WinTable``; ``TsTable`` is not an
    ``IdTable`` here), share the first table's id_vars, key dtypes (integer,
    Duration, Datetime or String) and ``bin_mode``, have non-null keys, and
    contribute value columns that clash neither with each other nor with any
    meta var. Keys must also be unique within each table; that is verified for
    free by :func:`_single_pass` (which then shortens the run). Under these
    conditions every full outer join in the chain is a 1:1 match on the
    complete key, so the chain's result is exactly the key union with each
    table's values attached.
    """
    if not tables or type(tables[0]) is not kind:
        return []
    first = tables[0]
    first_meta = first.meta_vars()
    key_schema = {c: first.schema[c] for c in first_meta if c in first.columns}
    if len(key_schema) != len(first_meta) or not all(
        dt.is_integer() or isinstance(dt, _SAFE_KEY_DTYPES) for dt in key_schema.values()
    ):
        return []

    run: list[IdTable | TsTable] = []
    seen_cols: set[str] = set()
    for t in tables:
        if type(t) is not kind or t.id_vars != first.id_vars or t.bin_mode != first.bin_mode:
            break
        meta = t.meta_vars()
        if any(c not in t.columns for c in meta):
            break
        # positional alignment of the index (the chain renames right's index)
        rename = dict(zip(meta, first_meta, strict=True))
        if any(t.schema[c] != key_schema[rename[c]] for c in meta):
            break
        data = _data_cols(t)
        if any(c in seen_cols or c in key_schema or c in meta for c in data):
            break
        # null_count is cached metadata: free (float keys never get here, so
        # NaN keys need no separate check)
        if any(t.df[c].null_count() for c in meta):
            break
        seen_cols.update(data)
        run.append(t)
    return run


def _merge_run(run: list[IdTable | TsTable], min_len: int) -> tuple[IdTable | TsTable | None, int]:
    """Merge a :func:`_mergeable_run` in one pass; return ``(table, n_merged)``.

    If some member has duplicate keys the run is cut just before it and retried
    while it still has *min_len* members; ``(None, 0)`` if it gets too short.
    """
    while len(run) >= min_len:
        merged = _single_pass(run)
        if isinstance(merged, int):  # index of the first member with duplicate keys
            run = run[:merged]
            continue
        return _wrap_run(run, merged), len(run)
    return None, 0


def _single_pass(run: list[IdTable | TsTable]) -> pl.DataFrame | int:
    """Key union + value placement for a :func:`_mergeable_run`, rows sorted by key.

    Cost scales with the total input size, not ``len(run) x output size``:

    1. stack every member's keys (tagged with member and row number) and
       stable-sort them once: rows with equal keys become adjacent, in member
       order, and each new key starts a new output row;
    2. scatter every member's values into an all-null column at its rows'
       output positions (a gather for dtypes Polars cannot scatter).

    Returns the index of the first member with a duplicated key instead (two
    adjacent equal keys from the same member), since the chain would then
    multiply rows rather than match 1:1.
    """
    from pricu.core.ts_utils import _temporary_column_names

    keys = run[0].meta_vars()
    frames = []
    for t in run:
        rename = {old: new for old, new in zip(t.meta_vars(), keys, strict=True) if old != new}
        frames.append(t.df.rename(rename) if rename else t.df)

    member, row, is_new, out_pos = _temporary_column_names(
        keys, "__member__", "__row__", "__new__", "__pos__"
    )
    total = sum(f.height for f in frames)
    pos_dtype = pl.UInt32 if total < 2**32 else pl.UInt64
    stacked = pl.concat(
        [
            f.select(keys).with_columns(
                pl.lit(i, dtype=pl.UInt32).alias(member),
                pl.int_range(pl.len(), dtype=pos_dtype).alias(row),
            )
            for i, f in enumerate(frames)
        ]
    ).sort(keys, maintain_order=True)
    starts_key = pl.any_horizontal([pl.col(k) != pl.col(k).shift(1) for k in keys]).fill_null(True)
    stacked = stacked.with_columns(starts_key.alias(is_new))

    repeated = ~pl.col(is_new) & (pl.col(member) == pl.col(member).shift(1))
    dup_members = stacked.filter(repeated)[member]
    if len(dup_members):
        return int(dup_members.min())  # type: ignore[arg-type]

    stacked = stacked.with_columns((pl.col(is_new).cum_sum() - 1).cast(pos_dtype).alias(out_pos))
    union = stacked.filter(pl.col(is_new)).select(keys)
    n_out = union.height
    parts = stacked.select(member, row, out_pos).partition_by(
        member, as_dict=True, include_key=False, maintain_order=True
    )
    del stacked

    columns: dict[str, pl.Series] = {k: union.get_column(k) for k in keys}
    for i, f in enumerate(frames):
        part = parts[(i,)]
        rows, positions = part.get_column(row), part.get_column(out_pos)
        # rows is a permutation of the member's row numbers; sorted == identity
        in_order = rows.is_sorted()
        for c in f.columns:
            if c in keys:
                continue
            values = f.get_column(c) if in_order else f.get_column(c).gather(rows)
            columns[c] = _place(values, positions, n_out)

    # chain column order: first member's columns, then each member's value columns
    order = list(frames[0].columns) + [c for f in frames[1:] for c in f.columns if c not in keys]
    return pl.DataFrame([columns[c] for c in order])


def _place(values: pl.Series, positions: pl.Series, n_out: int) -> pl.Series:
    """Length-*n_out* column holding *values* at *positions* and null elsewhere."""
    dtype = values.dtype
    if not (dtype.is_nested() or dtype in (pl.Null, pl.Object)):
        return (
            pl.repeat(None, n_out, dtype=dtype, eager=True)
            .alias(values.name)
            .scatter(positions, values)
        )
    # dtypes Polars cannot scatter: gather through a sparse row index instead
    index = pl.repeat(None, n_out, dtype=positions.dtype, eager=True).scatter(
        positions, pl.int_range(0, len(values), eager=True).cast(positions.dtype)
    )
    return values.gather(index)


def _wrap_run(run: list[IdTable | TsTable], merged_df: pl.DataFrame) -> TsTable | IdTable:
    """Attach the metadata the pairwise chain would give the merged frame."""
    first = run[0]
    # Fold units exactly like the chain: left wins, restricted to the columns
    # present after each step.
    units = first.units
    cols: list[str] = list(first.columns)
    for t in run[1:]:
        cols += _data_cols(t)
        units = _union_units(units, t.units, cols)

    if isinstance(first, TsTable):
        return TsTable(
            merged_df,
            id_vars=first.id_vars,
            index_var=first.index_var,
            interval=first.interval,
            bin_mode=first.bin_mode,
            units=units,
            validate=False,
            _finalize=False,
        )
    # all members share first.bin_mode (see _mergeable_run)
    return IdTable(
        merged_df,
        id_vars=first.id_vars,
        units=units,
        bin_mode=first.bin_mode,
        validate=False,
        _finalize=False,
    )


def _merge_two(
    left: IdTable | TsTable,
    right: IdTable | TsTable,
) -> TsTable | IdTable:
    """Full-outer-join two tables on shared meta_vars.

    When sub-concepts have different index_var names (e.g., ``labresultoffset``
    vs ``observationoffset``), we rename the right's index_var to match the
    left's before joining — this mirrors R's ``merge.ts_tbl`` which automatically
    aligns on position (both are the time index column).
    """
    left_ts = isinstance(left, TsTable)
    right_ts = isinstance(right, TsTable)
    both_ts = left_ts and right_ts
    pure_id_pair = not left_ts and not right_ts

    # If both sides are ts, they must share a bin_mode — merging two grids
    # snapped to different edges (LEFT vs RIGHT) silently misaligns the join.
    if left_ts and right_ts and left.bin_mode != right.bin_mode:
        raise ValueError(
            f"cannot merge ts-tables with different bin_mode "
            f"(left={left.bin_mode}, right={right.bin_mode}); reconcile via "
            f"change_interval before merging"
        )
    # Two pure IdTables that both carry an explicit bin_mode (e.g. window
    # tables tagged by ``stay_windows``) must also agree.
    if (
        pure_id_pair
        and left.bin_mode is not None
        and right.bin_mode is not None
        and left.bin_mode != right.bin_mode
    ):
        raise ValueError(
            f"cannot merge IdTables with different bin_mode "
            f"(left={left.bin_mode}, right={right.bin_mode})"
        )

    # Align index_vars: if both are TsTable but have different index_var
    # names, rename right's index to match left's.
    right_df = right.df
    if (
        both_ts
        and left.index_var != right.index_var
        and left.index_var in left.columns
        and right.index_var in right_df.columns
    ):
        right_df = right_df.rename({right.index_var: left.index_var})

    # Determine join columns
    if both_ts:
        # After rename, use left's meta_vars for both sides
        join_on = sorted(set(left.meta_vars()) & set(left.columns) & set(right_df.columns))
    else:
        # Mixed types or both IdTable: join on shared id_vars only
        join_on = sorted(
            set(left.id_vars) & set(right.id_vars) & set(left.columns) & set(right_df.columns)
        )
        if not join_on:
            # Broader fallback: any shared meta_vars
            join_on = sorted(
                set(left.meta_vars())
                & set(right.meta_vars())
                & set(left.columns)
                & set(right_df.columns)
            )

    if not join_on:
        raise ValueError("No shared meta_vars for merge")

    # Align join-key dtypes: a source may store the same id as a float in
    # one table and as an integer in another.
    left_df = left.df
    for col in join_on:
        lt, rt = left_df[col].dtype, right_df[col].dtype
        if lt != rt:
            # Prefer Int64 when mixing int/float
            target = pl.Int64 if (lt.is_integer() or rt.is_integer()) else lt
            if lt != target:
                left_df = left_df.with_columns(pl.col(col).cast(target))
            if rt != target:
                right_df = right_df.with_columns(pl.col(col).cast(target))

    # Handle column name conflicts: drop right-side data columns that clash
    left_cols = set(left_df.columns)
    right_meta = set(right_df.columns) & set(join_on)
    right_data = [c for c in right_df.columns if c not in right_meta and c not in join_on]
    conflicts = [c for c in right_data if c in left_cols]
    if conflicts:
        right_df = right_df.drop(conflicts)

    # R's merge(all = TRUE) returns rows keyed by the join columns; a bare
    # full join returns them in a run- and thread-dependent order.  Rows with
    # equal keys (duplicates) keep left order, then right order.
    merged_df = left_df.join(
        right_df, on=join_on, how="full", coalesce=True, maintain_order="left_right"
    ).sort(join_on, maintain_order=True)

    # Union per-column units from both operands so the merged table inherits
    # each sub-concept's unit string. Left wins on collision (the left frame
    # is the accumulating result in _merge_tables).
    merged_units = _union_units(left.units, right.units, merged_df.columns)

    # Reconstruct typed table: TsTable × TsTable stays a TsTable; the branches
    # below also return a TsTable when only one input is a time series.
    # Use _finalize=False to preserve null-index rows from IdTable×TsTable
    # merges (R's merge(all=TRUE) keeps these; they represent patients
    # present in an IdTable but not in any TsTable).
    if isinstance(left, TsTable) and isinstance(right, TsTable):
        return TsTable(
            merged_df,
            id_vars=left.id_vars,
            index_var=left.index_var,
            interval=left.interval,
            bin_mode=left.bin_mode,
            units=merged_units,
            validate=False,
            _finalize=False,
        )
    # If left is TsTable but right is IdTable, result is TsTable
    # (the id_tbl data gets broadcast across time points)
    if isinstance(left, TsTable):
        return TsTable(
            merged_df,
            id_vars=left.id_vars,
            index_var=left.index_var,
            interval=left.interval,
            bin_mode=left.bin_mode,
            units=merged_units,
            validate=False,
            _finalize=False,
        )
    if isinstance(right, TsTable):
        return TsTable(
            merged_df,
            id_vars=right.id_vars,
            index_var=right.index_var,
            interval=right.interval,
            bin_mode=right.bin_mode,
            units=merged_units,
            validate=False,
            _finalize=False,
        )
    # Pure IdTable × IdTable: pick whichever side has an explicit bin_mode
    # (they agreed above if both set), else leave None.
    pure_id_bin_mode = left.bin_mode if left.bin_mode is not None else right.bin_mode
    return IdTable(
        merged_df,
        id_vars=left.id_vars,
        units=merged_units,
        bin_mode=pure_id_bin_mode,
        validate=False,
        _finalize=False,
    )


def _union_units(
    left: dict[str, str] | None,
    right: dict[str, str] | None,
    columns: list[str],
) -> dict[str, str] | None:
    """Combine two per-column units dicts, restricted to ``columns``.

    Left wins on collision so the accumulating merge result retains units
    already established by earlier operands. Either side may be ``None``.
    """
    if not left and not right:
        return None
    keep = set(columns)
    combined: dict[str, str] = {}
    for src in (right, left):  # left assigned last → left wins
        if src:
            for k, v in src.items():
                if k in keep:
                    combined[k] = v
    return combined or None


def _drop_sub_cols(
    result: TsTable | IdTable,
    sub_names: list[str],
) -> TsTable | IdTable:
    """Drop sub-concept value columns from a merged table."""
    drop = [c for c in sub_names if c in result.columns]
    if not drop:
        return result
    new_df = result.df.drop(drop)
    new_cols = set(new_df.columns)
    new_units = (
        {k: v for k, v in result.units.items() if k in new_cols} or None if result.units else None
    )
    if isinstance(result, WinTable):
        return WinTable(
            new_df,
            id_vars=result.id_vars,
            index_var=result.index_var,
            interval=result.interval,
            dur_var=result.dur_var,
            bin_mode=result.bin_mode,
            units=new_units,
            validate=False,
            _finalize=False,
        )
    if isinstance(result, TsTable):
        return TsTable(
            new_df,
            id_vars=result.id_vars,
            index_var=result.index_var,
            interval=result.interval,
            bin_mode=result.bin_mode,
            units=new_units,
            validate=False,
            _finalize=False,
        )
    return IdTable(
        new_df,
        id_vars=result.id_vars,
        units=new_units,
        bin_mode=result.bin_mode,
        validate=False,
        _finalize=False,
    )


def _rebuild(
    result: TsTable | IdTable,
    new_df: pl.DataFrame,
) -> TsTable | IdTable:
    """Reconstruct a typed table with a new DataFrame.

    Uses ``_finalize=False`` to preserve null-index rows that arise from
    full outer joins between IdTable and TsTable (e.g. weight-only
    patients in sofa_cardio).  R's ``merge(all=TRUE)`` keeps these.
    """
    new_cols = set(new_df.columns)
    new_units = (
        {k: v for k, v in result.units.items() if k in new_cols} or None if result.units else None
    )
    if isinstance(result, WinTable):
        if result.dur_var in new_df.columns:
            return WinTable(
                new_df,
                id_vars=[v for v in result.id_vars if v in new_df.columns] or None,
                index_var=result.index_var,
                interval=result.interval,
                dur_var=result.dur_var,
                bin_mode=result.bin_mode,
                units=new_units,
                validate=False,
                _finalize=False,
            )
        if result.index_var in new_df.columns:
            return TsTable(
                new_df,
                id_vars=[v for v in result.id_vars if v in new_df.columns] or None,
                index_var=result.index_var,
                interval=result.interval,
                bin_mode=result.bin_mode,
                units=new_units,
                validate=False,
                _finalize=False,
            )
        return IdTable(
            new_df,
            id_vars=[v for v in result.id_vars if v in new_df.columns] or None,
            units=new_units,
            bin_mode=result.bin_mode,
            validate=False,
            _finalize=False,
        )
    if isinstance(result, TsTable):
        return TsTable(
            new_df,
            id_vars=[v for v in result.id_vars if v in new_df.columns] or None,
            index_var=result.index_var,
            interval=result.interval,
            bin_mode=result.bin_mode,
            units=new_units,
            validate=False,
            _finalize=False,
        )
    return IdTable(
        new_df,
        id_vars=[v for v in result.id_vars if v in new_df.columns] or None,
        units=new_units,
        bin_mode=result.bin_mode,
        validate=False,
        _finalize=False,
    )


def _merge_patid(
    table: IdTable | TsTable,
    patient_ids: PatientIds | None,
    id_col: str,
) -> IdTable | TsTable:
    """Inner-join a loaded table to a patient/stay cohort.

    Port of R's ``merge_patid`` (``concept-load.R:677``). ``None`` is a no-op.
    A list / :class:`~polars.Series` / :class:`IdTable` / :class:`~polars.DataFrame`
    is reduced to a one-column key frame, cast to the table's id dtype and only
    then deduplicated (spellings such as ``"1"``/``"01"`` or ``1.0``/``1.4``
    collapse on the cast), and the table is semi-joined on *id_col*. The result
    is restricted to the cohort and keeps every matching row once, in order.

    Args:
        table: The loaded ``IdTable``/``TsTable`` to subset.
        patient_ids: The cohort, or ``None`` to skip filtering.
        id_col: The id column to join on (the table's resolved id var).

    Returns:
        The table restricted to the cohort (same subclass).
    """
    if patient_ids is None:
        return table

    # Reduce the cohort to a one-column frame of unique keys named id_col.
    if isinstance(patient_ids, IdTable):
        src = patient_ids.df
        if id_col in src.columns:
            keys = src.select(id_col)
        elif len(patient_ids.id_vars) == 1 and patient_ids.id_vars[0] in src.columns:
            # Single-id cohort with a differently-named id column: rename by
            # position (matches the single-col DataFrame contract below).
            key_col = patient_ids.id_vars[0]
            keys = src.select(key_col).rename({key_col: id_col})
        else:
            raise ValueError(
                f"patient_ids IdTable has no '{id_col}' column and is not "
                f"single-id; id_vars={patient_ids.id_vars}"
            )
    elif isinstance(patient_ids, pl.DataFrame):
        if id_col in patient_ids.columns:
            keys = patient_ids.select(id_col)
        elif patient_ids.width == 1:
            keys = patient_ids.rename({patient_ids.columns[0]: id_col})
        else:
            raise ValueError(
                f"patient_ids DataFrame has no '{id_col}' column and is not "
                f"single-column; columns={patient_ids.columns}"
            )
    elif isinstance(patient_ids, pl.Series):
        keys = pl.DataFrame(patient_ids.rename(id_col))
    elif isinstance(patient_ids, (list, tuple)):
        keys = pl.DataFrame({id_col: list(patient_ids)})
    else:
        raise TypeError(
            "patient_ids must be None, list, Series, IdTable, or DataFrame; "
            f"got {type(patient_ids).__name__}"
        )

    if id_col not in table.columns:
        raise ValueError(f"table has no id column '{id_col}' to filter on")

    # Align the cohort key dtype to the table's id column. Deduplicate only
    # afterwards: distinct spellings can collapse to one key on the cast.
    table_dtype = table.schema[id_col]
    if keys.schema[id_col] != table_dtype:
        try:
            keys = keys.with_columns(pl.col(id_col).cast(table_dtype))
        except (pl.exceptions.InvalidOperationError, pl.exceptions.ComputeError) as exc:
            raise ValueError(
                f"patient_ids id dtype {keys.schema[id_col]} is incompatible "
                f"with table '{id_col}' dtype {table_dtype}"
            ) from exc

    keys = keys.drop_nulls().unique()

    # Semi join: keeps every table row whose id is in the cohort, once, in the
    # table's row order (the join does not promise any order by default).
    new_df = table.df.join(keys, on=id_col, how="semi", maintain_order="left")
    return _rebuild(table, new_df)
