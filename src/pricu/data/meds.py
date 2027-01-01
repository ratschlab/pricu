"""Export concepts as a MEDS dataset (Medical Event Data Standard 0.4).

:func:`export_meds` loads concepts through
:func:`~pricu.data.concepts.load_concepts` at the default ICU-stay level with
``merge=False`` and only reshapes the result into MEDS events. Concept values
are not recomputed or changed, except that numeric values are stored as
float32, as MEDS requires. Concepts of class ``integer_cncpt`` hold IDs, which
float32 can round, so their values go to the int64 column ``integer_value``.
:func:`validate_meds` checks a written dataset.

Layout written (MEDS 0.4)::

    out_dir/data/<shard>.parquet            (data/<split>/<shard>.parquet with splits)
    out_dir/metadata/dataset.json
    out_dir/metadata/codes.parquet
    out_dir/metadata/subject_splits.parquet (only when splits are passed)

See the *MEDS export* page of the docs for event, subject and time conventions.

The writer stages each concept batch by shard, then concatenates, sorts and
writes each shard. Output is deterministic for fixed inputs. Pass
``created_at`` for a byte-identical ``dataset.json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from pricu import __version__
from pricu.config.loader import load_concept_dict
from pricu.config.models import ConceptClass, ConceptConfig, OmopMatch, SourceConfig
from pricu.core.merge import PatientIds, _merge_patid
from pricu.core.tables import BinMode, IdTable, TsTable, WinTable
from pricu.data.adapters import get_adapter
from pricu.data.concepts import load_concept, load_concepts, resolve_id_var
from pricu.data.env import SourceEnv
from pricu.data.id_windows import id_windows

logger = logging.getLogger(__name__)

MEDS_VERSION = "0.4.1"
MEDS_DEATH = "MEDS_DEATH"

#: Static concepts stamped at a discharge instead of ICU admission.
DISCHARGE_STAMPED = {"los_icu": "icu_discharge", "los_hosp": "hosp_discharge"}
#: Use hospital discharge as the death time for sources where ricu stamps
#: hospital discharge status as ``death`` at each ICU discharge.
_DEATH_AT_HOSPITAL_DISCHARGE = frozenset({"eicu", "eicu_demo"})
#: Split names become directories: one level, conservative characters.
_SPLIT_NAME = re.compile(r"[A-Za-z0-9_-]+")

_DATA_SCHEMA = pa.schema(
    [
        pa.field("subject_id", pa.int64(), nullable=False),
        pa.field("time", pa.timestamp("us")),
        pa.field("code", pa.string(), nullable=False),
        pa.field("numeric_value", pa.float32()),
        pa.field("text_value", pa.large_string()),
        pa.field("stay_id", pa.int64()),
        pa.field("end_time", pa.timestamp("us")),
        pa.field("integer_value", pa.int64()),
    ]
)
_CODES_SCHEMA = pa.schema(
    [
        pa.field("code", pa.string(), nullable=False),
        pa.field("description", pa.string()),
        pa.field("parent_codes", pa.list_(pa.string())),
        pa.field("concept", pa.string()),
        pa.field("unit", pa.string()),
        pa.field("category", pa.string()),
        pa.field("value_type", pa.string()),
        pa.field("omop_concept_id", pa.int64()),
        pa.field("omop_match", pa.string()),
    ]
)
_VALUES = ["numeric_value", "integer_value", "text_value"]
_SORT_KEY = ["subject_id", "time", "code", *_VALUES, "stay_id", "end_time"]

# Long-format staging columns (before the subject / absolute time is attached).
_REL = "__rel__"
_END_REL = "__end_rel__"
_KIND = "__kind__"  # "rel": origin + rel; "null"; else the stay map column holding the time
_STAGE_COLS = ["stay_id", _KIND, _REL, "code", *_VALUES, _END_REL]


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


@dataclass
class MedsValidationReport:
    """Result of :func:`validate_meds`: counts and the errors found."""

    root: Path
    n_shards: int = 0
    n_subjects: int = 0
    n_events: int = 0
    n_codes: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when no errors were found."""
        return not self.errors


@dataclass
class MedsExportReport:
    """Result of :func:`export_meds`: export counts and diagnostics, no data."""

    out_dir: Path
    source: str
    n_subjects: int = 0
    n_events: int = 0
    n_codes: int = 0
    shards: list[str] = field(default_factory=list)
    #: Events written per concept (window start + end events; ``MEDS_DEATH`` and
    #: the stay events under their own keys).
    events: dict[str, int] = field(default_factory=dict)
    #: Rows of the loaded tables not written, per concept and reason (``null``
    #: value, ``false`` logical, ``no_stay``, ``no_discharge``, ``duplicate_static``;
    #: ``death``: ``per_subject``, ``no_time``).
    dropped: dict[str, dict[str, int]] = field(default_factory=dict)
    #: Requested concepts not exported, with the reason.
    skipped: dict[str, str] = field(default_factory=dict)
    #: Subjects whose ``subject_static`` concept differs between their stays
    #: (the first stay's value is kept).
    static_conflicts: dict[str, int] = field(default_factory=dict)
    validation: MedsValidationReport | None = None


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------


@dataclass
class _CodeInfo:
    description: str | None
    parent_codes: list[str]
    concept: str | None
    unit: str | None
    category: str | None
    value_type: str
    omop_concept_id: int | None = None
    omop_match: str | None = None


def _join_code(prefix: str | None, *parts: str) -> str:
    return "//".join([prefix, *parts] if prefix else parts)


def _concept_unit(tbl: IdTable, concept: str, cfg: ConceptConfig | None) -> str | None:
    unit: Any = (tbl.units or {}).get(concept)
    if unit in (None, "", "None") and cfg is not None and cfg.unit is not None:
        unit = cfg.unit
    while isinstance(unit, list):  # first unit of a (nested) unit list
        unit = unit[0] if unit else None
    return None if unit in (None, "", "None") else str(unit)


def _base_code_info(concept: str, cfg: ConceptConfig | None, unit: str | None) -> _CodeInfo:
    omop = cfg.omop if cfg is not None else None
    parents: list[str] = []
    if omop is not None and omop.match in (OmopMatch.EXACT, OmopMatch.BROADER) and omop.code:
        parents = [omop.code]
    return _CodeInfo(
        description=cfg.description if cfg is not None else concept,
        parent_codes=parents,
        concept=concept,
        unit=unit,
        category=cfg.category if cfg is not None else None,
        value_type="event",
        omop_concept_id=omop.concept_id if omop is not None else None,
        omop_match=str(omop.match) if omop is not None else None,
    )


# ---------------------------------------------------------------------------
# Stay map: stay -> subject, absolute admission / discharge time
# ---------------------------------------------------------------------------


def _stay_map(
    env: SourceEnv,
    stay_id: str,
    subject_id: str,
    time_anchor: datetime,
    patient_ids: PatientIds | None,
) -> tuple[pl.DataFrame, bool]:
    """Return the stay map and whether its times are real (not anchored).

    One row per stay holds ``stay_id``, ``subject_id``, ``origin`` (absolute
    ICU admission, ``Datetime(us)``), ``icu_discharge`` and ``hosp_discharge``
    (the stay's ``hadm`` discharge). Unknown discharges are null. Sources that
    store datetimes use the stay's start datetime. Sources that store offsets
    place the subject's start (the coarsest level's start) at ``time_anchor``.
    """
    win = id_windows(env)
    if stay_id not in win.columns or subject_id not in win.columns:
        raise ValueError(f"id_windows for {env.config.name} lacks {stay_id!r} / {subject_id!r}")
    hadm = env.config.id_cfg.get("hadm")
    end_col, subj_start = f"{stay_id}_end", f"{subject_id}_start"
    hosp_end = f"{hadm.id}_end" if hadm is not None else ""
    cols = [pl.col(stay_id).cast(pl.Int64).alias("stay_id")]
    cols.append(pl.col(subject_id).cast(pl.Int64).alias("subject_id"))
    zero = pl.lit(0).cast(pl.Duration("us"))
    for col, alias in ((end_col, "__end__"), (hosp_end, "__hend__")):
        cols.append(
            (pl.col(col) if col in win.columns else pl.lit(None))
            .cast(pl.Duration("us"))
            .alias(alias)
        )
    if subject_id != stay_id and subj_start in win.columns:
        cols.append(pl.col(subj_start).cast(pl.Duration("us")).fill_null(zero).alias("__s0__"))
    else:
        cols.append(zero.alias("__s0__"))
    stays = (
        win.select(cols)
        .filter(pl.col("stay_id").is_not_null() & pl.col("subject_id").is_not_null())
        .unique(subset=["stay_id"], keep="first")
        .sort("stay_id")
    )

    origin = get_adapter(env.config.name, env.config).compute_origin(env, stay_id)
    absolute = isinstance(origin.schema["__origin__"], pl.Datetime)
    if absolute:
        origin = origin.select(
            pl.col(stay_id).cast(pl.Int64).alias("stay_id"),
            pl.col("__origin__").dt.replace_time_zone(None).cast(pl.Datetime("us")).alias("origin"),
        )
        stays = stays.join(origin, on="stay_id", how="inner")
    else:
        anchor = pl.lit(time_anchor).cast(pl.Datetime("us"))
        stays = stays.with_columns((anchor - pl.col("__s0__")).alias("origin"))
    stays = stays.with_columns(
        (pl.col("origin") + pl.col("__end__")).alias("icu_discharge"),
        (pl.col("origin") + pl.col("__hend__")).alias("hosp_discharge"),
    )
    stays = stays.select(
        "stay_id", "subject_id", "origin", "icu_discharge", "hosp_discharge"
    ).filter(pl.col("origin").is_not_null())
    if patient_ids is not None:
        cohort = _merge_patid(IdTable(stays, id_vars=["stay_id"]), patient_ids, "stay_id")
        stays = cohort.df.sort("stay_id")
    return stays, absolute


def _check_splits(splits: Mapping[str, float] | pl.DataFrame | None) -> None:
    """Reject bad splits before anything is written: names, fractions, one split per subject."""
    if splits is None:
        return
    if isinstance(splits, pl.DataFrame):
        if not {"subject_id", "split"} <= set(splits.columns):
            raise ValueError("splits DataFrame needs columns subject_id and split")
        if splits["subject_id"].cast(pl.Int64).is_duplicated().any():
            raise ValueError("splits: exactly one split per subject_id")
        labels: list[Any] = splits["split"].drop_nulls().cast(pl.String).unique().to_list()
    else:
        labels = list(splits)
        fracs = [float(splits[n]) for n in labels]
        if not labels or any(f < 0 for f in fracs) or abs(sum(fracs) - 1.0) > 1e-6:
            raise ValueError(f"splits fractions must be >= 0 and sum to 1, got {dict(splits)}")
    bad = [s for s in labels if not isinstance(s, str) or not _SPLIT_NAME.fullmatch(s)]
    if bad:
        raise ValueError(f"split names must match [A-Za-z0-9_-]+, got {sorted(map(repr, bad))[:3]}")
    if len({s.casefold() for s in labels}) != len(labels):
        raise ValueError(f"split names must differ in more than case, got {sorted(labels)}")


def _assign_shards(
    subjects: pl.Series,
    splits: Mapping[str, float] | pl.DataFrame | None,
    seed: int,
    subjects_per_shard: int,
) -> pl.DataFrame:
    """``[subject_id, split, shard]`` (split null without splits); deterministic."""
    subj = pl.DataFrame({"subject_id": subjects.unique().sort()})
    if splits is None:
        subj = subj.with_columns(pl.lit(None, dtype=pl.String).alias("split"))
    elif isinstance(splits, pl.DataFrame):
        given = splits.select(pl.col("subject_id").cast(pl.Int64), pl.col("split").cast(pl.String))
        subj = subj.join(given, on="subject_id", how="left")
        missing = subj["split"].null_count()
        if missing:
            raise ValueError(f"splits: {missing} exported subjects have no split")
    else:
        names = list(splits)
        fracs = [float(splits[n]) for n in names]
        ids = subj["subject_id"].to_list()
        order = sorted(ids, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
        bounds, acc = [], 0.0
        for f in fracs:
            acc += f
            bounds.append(round(acc * len(order)))
        bounds[-1] = len(order)
        assigned: dict[int, str] = {}
        start = 0
        for name, stop in zip(names, bounds, strict=True):
            for s in order[start:stop]:
                assigned[s] = name
            start = stop
        subj = subj.with_columns(pl.Series("split", [assigned[s] for s in ids], dtype=pl.String))
    k = (pl.int_range(pl.len()).over("split") // subjects_per_shard).cast(pl.String)
    shard = pl.when(pl.col("split").is_null()).then(k).otherwise(pl.col("split") + "/" + k)
    return subj.sort(["split", "subject_id"], nulls_last=False).with_columns(shard.alias("shard"))


# ---------------------------------------------------------------------------
# Concept table -> long events
# ---------------------------------------------------------------------------


@dataclass
class _Opts:
    code_prefix: str | None
    logical: str
    subject_static: frozenset[str]
    max_categories: int


def _value_kind(dtype: pl.DataType) -> str:
    if dtype == pl.Boolean:
        return "logical"
    if dtype.is_numeric():
        return "numeric"
    if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Categorical | pl.Enum):
        return "string"
    raise TypeError(f"unsupported value dtype {dtype}")


def _table_events(
    tbl: IdTable,
    concept: str,
    cfg: ConceptConfig | None,
    opts: _Opts,
    codes: dict[str, _CodeInfo],
    dropped: dict[str, int],
) -> pl.DataFrame:
    """Long events ``_STAGE_COLS`` for one loaded concept table (no subject yet)."""
    value_cols = [c for c in tbl.data_vars() if c == concept] or tbl.data_vars()
    if len(value_cols) != 1:
        raise TypeError(f"expected one value column, got {value_cols}")
    val = value_cols[0]
    df = tbl.df
    kind = _value_kind(df.schema[val])
    base = _join_code(opts.code_prefix, concept)
    info = _base_code_info(concept, cfg, _concept_unit(tbl, concept, cfg))

    n_null = df[val].null_count()
    if n_null:
        dropped["null"] = dropped.get("null", 0) + n_null
        df = df.filter(pl.col(val).is_not_null())

    numeric = pl.lit(None, dtype=pl.Float32)
    integer = pl.lit(None, dtype=pl.Int64)
    text = pl.lit(None, dtype=pl.String)
    code = pl.lit(base)
    if kind == "logical":
        info.value_type = "logical"
        if opts.logical == "numeric":
            numeric = pl.col(val).cast(pl.Float32)
        else:
            n_false = int((~df[val]).sum())
            if n_false:
                dropped["false"] = dropped.get("false", 0) + n_false
            df = df.filter(pl.col(val))
    elif kind == "numeric" and cfg is not None and cfg.primary_class == ConceptClass.INTEGER:
        info.value_type = "integer"
        integer = pl.col(val).cast(pl.Int64)
    elif kind == "numeric":
        info.value_type = "numeric"
        numeric = pl.col(val).cast(pl.Float32)
    else:
        values = df[val].cast(pl.String)
        if values.n_unique() > opts.max_categories:
            info.value_type = "text"
            text = pl.col(val).cast(pl.String)
        else:
            info.value_type = "categorical"
            code = pl.lit(base + "//") + pl.col(val).cast(pl.String)
            for v in sorted(values.unique().to_list()):
                codes[f"{base}//{v}"] = _CodeInfo(
                    description=f"{info.description}: {v}",
                    parent_codes=[base],
                    concept=concept,
                    unit=None,
                    category=info.category,
                    value_type="categorical",
                )
    codes[base] = info

    stay = pl.col(tbl.id_vars[0]).cast(pl.Int64).alias("stay_id")
    null_dur = pl.lit(None, dtype=pl.Duration("us"))
    cols = [
        stay,
        code.alias("code"),
        numeric.alias("numeric_value"),
        integer.alias("integer_value"),
        text.alias("text_value"),
    ]
    if isinstance(tbl, TsTable):
        rel = pl.col(tbl.index_var).cast(pl.Duration("us"))
        end = (
            (rel + pl.col(tbl.dur_var).cast(pl.Duration("us")))
            if isinstance(tbl, WinTable)
            else null_dur
        )
        out = df.select(*cols, pl.lit("rel").alias(_KIND), rel.alias(_REL), end.alias(_END_REL))
        if isinstance(tbl, WinTable):
            end_code = f"{base}//END"
            codes[end_code] = _CodeInfo(
                description=f"{info.description} (end of window)",
                parent_codes=[],
                concept=concept,
                unit=None,
                category=info.category,
                value_type="event",
            )
            ends = out.filter(pl.col(_END_REL).is_not_null()).select(
                "stay_id",
                pl.lit(end_code).alias("code"),
                pl.lit(None, dtype=pl.Float32).alias("numeric_value"),
                pl.lit(None, dtype=pl.Int64).alias("integer_value"),
                pl.lit(None, dtype=pl.String).alias("text_value"),
                pl.lit("rel").alias(_KIND),
                pl.col(_END_REL).alias(_REL),
                null_dur.alias(_END_REL),
            )
            out = pl.concat([out, ends], how="vertical")
    else:
        if concept in opts.subject_static:
            static_kind = "null"
        else:
            static_kind = DISCHARGE_STAMPED.get(concept, "origin")
        out = df.select(*cols, pl.lit(static_kind).alias(_KIND), null_dur.alias(_REL))
        out = out.with_columns(null_dur.alias(_END_REL))
    return out.select(_STAGE_COLS)


def _attach_subject(events: pl.DataFrame, stays: pl.DataFrame) -> tuple[pl.DataFrame, int, int]:
    """Add ``subject_id``, absolute ``time`` / ``end_time``; drop rows without a stay."""
    n = events.height
    joined = events.join(stays, on="stay_id", how="inner")
    no_stay = n - joined.height
    kind = pl.col(_KIND)
    time = (
        pl.when(kind == "rel")
        .then(pl.col("origin") + pl.col(_REL))
        .when(kind == "origin")
        .then(pl.col("origin"))
        .when(kind == "icu_discharge")
        .then(pl.col("icu_discharge"))
        .when(kind == "hosp_discharge")
        .then(pl.col("hosp_discharge"))
        .otherwise(pl.lit(None, dtype=pl.Datetime("us")))
    )
    joined = joined.with_columns(
        time.alias("time"),
        (pl.col("origin") + pl.col(_END_REL)).alias("end_time"),
    )
    lost = kind.is_in(["icu_discharge", "hosp_discharge"]) & pl.col("time").is_null()
    no_dis = joined.filter(lost).height
    if no_dis:
        joined = joined.filter(~lost)
    return joined, no_stay, no_dis


def _death_events(
    death: pl.DataFrame, stays: pl.DataFrame, at_hospital_discharge: bool
) -> tuple[pl.DataFrame, int]:
    """Return one ``death`` row per subject and the number dropped for lack of a time.

    The attached ``death`` rows include TRUE values and, with
    ``logical="numeric"``, 0.0 values. Keep the highest value, since a subject
    who dies in any stay is dead, at its latest time. Move it to the subject's
    latest ICU admission or discharge if that is later.
    """
    time = pl.coalesce("hosp_discharge", "time") if at_hospital_discharge else pl.col("time")
    df = death.with_columns(time.alias("time"), pl.col("numeric_value").fill_null(1.0).alias("_v"))
    floor = stays.group_by("subject_id").agg(
        pl.max_horizontal("origin", "icu_discharge").max().alias("_floor")
    )
    per = (
        df.sort(["subject_id", "_v", "time", "stay_id"], nulls_last=False)
        .group_by("subject_id", maintain_order=True)
        .last()
        .join(floor, on="subject_id", how="left")
        .with_columns(pl.max_horizontal("time", "_floor").alias("time"))
    )
    no_time = per["time"].null_count()
    per = per.filter(pl.col("time").is_not_null()).with_columns(
        pl.lit(None, dtype=pl.Datetime("us")).alias("end_time")
    )
    return per, no_time


def _death_rows(
    events: pl.DataFrame,
    stays: pl.DataFrame,
    source: str,
    codes: dict[str, _CodeInfo],
    code_prefix: str | None,
    dropped: dict[str, int],
) -> pl.DataFrame:
    """``death`` once per subject (:func:`_death_events`), plus ``MEDS_DEATH`` where TRUE."""
    per, no_time = _death_events(events, stays, source in _DEATH_AT_HOSPITAL_DISCHARGE)
    dropped["per_subject"] = events.height - per.height - no_time
    dropped["no_time"] = no_time
    dead = per.filter(pl.col("_v") == 1.0).with_columns(
        pl.lit(MEDS_DEATH).alias("code"), pl.lit(None, dtype=pl.Float32).alias("numeric_value")
    )
    codes[MEDS_DEATH] = _CodeInfo(
        description="death (MEDS reserved code): pricu's in-hospital death, one per subject",
        parent_codes=[],
        concept="death",
        unit=None,
        category=codes[_join_code(code_prefix, "death")].category,
        value_type="event",
    )
    return pl.concat([per, dead]).select(events.columns)


def _dedupe_static(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """One null-time row per subject (its first stay); count conflicting subjects."""
    conflicts = (
        df.group_by("subject_id")
        .agg(pl.struct("code", *_VALUES).n_unique().alias("n"))
        .filter(pl.col("n") > 1)
        .height
    )
    first = df.sort(["subject_id", "origin", "stay_id"]).unique(
        subset=["subject_id"], keep="first", maintain_order=True
    )
    return first, conflicts


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _write_table(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd", row_group_size=1_000_000)


def _write_shard(files: list[Path], out: Path) -> tuple[int, pl.Series, set[str]]:
    """Concatenate, sort and write one shard; return (rows, subjects, codes)."""
    df = pl.concat([pl.read_parquet(f) for f in files], how="vertical")
    df = df.select(_DATA_SCHEMA.names).sort(_SORT_KEY, nulls_last=False, maintain_order=True)
    _write_table(df.to_arrow().cast(_DATA_SCHEMA), out)
    return df.height, df["subject_id"].unique(), set(df["code"].unique().to_list())


def _codes_table(codes: dict[str, _CodeInfo], used: set[str]) -> pa.Table:
    keep = sorted(c for c in codes if c in used or codes[c].value_type != "event")
    rows: dict[str, list[Any]] = {name: [] for name in _CODES_SCHEMA.names}
    for c in keep:
        i = codes[c]
        rows["code"].append(c)
        rows["description"].append(i.description)
        rows["parent_codes"].append(i.parent_codes)
        rows["concept"].append(i.concept)
        rows["unit"].append(i.unit)
        rows["category"].append(i.category)
        rows["value_type"].append(i.value_type)
        rows["omop_concept_id"].append(i.omop_concept_id)
        rows["omop_match"].append(i.omop_match)
    return pa.Table.from_pydict(rows, schema=_CODES_SCHEMA)


_EXPORT_PARTS = ("data", "metadata")


def _replace_export(work: Path, out: Path) -> None:
    """Move ``work/{data,metadata}`` into ``out`` by renames; restore the old export on failure."""
    old = work / "_previous"
    old.mkdir()
    moved_old: list[str] = []
    moved_new: list[str] = []
    try:
        for part in _EXPORT_PARTS:
            if (out / part).exists():
                (out / part).rename(old / part)
                moved_old.append(part)
        for part in _EXPORT_PARTS:
            (work / part).rename(out / part)
            moved_new.append(part)
    except BaseException:
        for src, dst in [(out / p, work / p) for p in moved_new] + [
            (old / p, out / p) for p in moved_old
        ]:
            try:
                src.rename(dst)
            except OSError:
                logger.error("MEDS export: could not restore %s to %s", src, dst)
        raise
    shutil.rmtree(work, ignore_errors=True)


@contextmanager
def _replacing(out: Path) -> Iterator[Path]:
    """Yield a temporary directory inside ``out``; its export then replaces ``out``'s.

    On any error the temporary directory is removed and ``out`` is left as it was
    (if a restore failed, the temporary directory with the old export is kept).
    """
    created = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".pricu_meds_", dir=out))
    try:
        yield work
        _replace_export(work, out)
    except BaseException:
        if not any((work / "_previous").glob("*")):
            shutil.rmtree(work, ignore_errors=True)
        if created and not any(out.iterdir()):
            out.rmdir()
        raise


def _classify_missing(
    name: str, cfg: ConceptConfig | None, src_cfg: SourceConfig
) -> tuple[str, bool]:
    """(reason, is_failure) for a concept ``load_concepts`` did not return."""
    if cfg is None:
        return "not in the concept dictionary", False
    if not cfg.is_recursive and not cfg.has_items(src_cfg.name, src_cfg.version):
        return f"no items for {src_cfg.key}", False
    return "failed to load (see the log)", True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def export_meds(
    concepts: Sequence[str] | None,
    env: SourceEnv,
    out_dir: str | Path,
    *,
    subject_level: str | None = None,
    interval: timedelta = timedelta(hours=1),
    bin_mode: BinMode = BinMode.LEFT,
    aggregate: bool | str | None = None,
    patient_ids: PatientIds | None = None,
    splits: Mapping[str, float] | pl.DataFrame | None = None,
    seed: int = 0,
    subjects_per_shard: int = 5_000,
    logical: Literal["event", "numeric"] = "event",
    subject_static: Sequence[str] = ("sex",),
    stay_events: bool = True,
    code_prefix: str | None = "PRICU",
    max_categories: int = 50,
    time_anchor: datetime = datetime(2000, 1, 1),
    dataset_version: str | None = None,
    created_at: datetime | None = None,
    n_workers: int = 1,
    concept_batch_size: int = 8,
    on_unavailable: Literal["skip", "raise"] = "skip",
    overwrite: bool = False,
    validate: bool = True,
) -> MedsExportReport:
    """Export concepts of an attached source as a MEDS dataset.

    See *MEDS Export* in the user guide for the event, subject and time
    conventions. The dataset is written to a temporary directory inside
    ``out_dir`` and replaces an existing export only once it is complete (and
    valid, with ``validate``).

    Args:
        concepts: Concept names; ``None`` exports every concept in the
            dictionary that loads for the source, without the parts of other
            concepts (names with a leading underscore).
        env: An attached ``SourceEnv``.
        out_dir: Output directory (created if needed).
        subject_level: ``id_cfg`` level that defines a MEDS subject (default:
            the coarsest level of the source).
        interval, bin_mode, aggregate: Passed to ``load_concepts``. ``bin_mode``
            may be ``LEFT``, ``RIGHT`` or ``IRREGULAR``; ``RAW`` is rejected.
        patient_ids: ICU stays to export (as for ``load_concepts``).
        splits: ``None`` (default) writes no split. A mapping of split name to
            fraction assigns subjects by a seeded hash; a DataFrame with
            ``subject_id`` and ``split`` (one row per subject) gives the
            assignment explicitly. Split names become directories and must
            match ``[A-Za-z0-9_-]+``.
        seed: Seed of the hash-based split assignment.
        subjects_per_shard: Subjects per data file.
        logical: ``"event"`` writes TRUE values as events without a value;
            ``"numeric"`` writes every value as 1.0 / 0.0 (``death``: one per
            subject; ``MEDS_DEATH`` only where 1.0).
        subject_static: Static concepts written once per subject with a null time.
        stay_events: Add ICU admission / discharge events.
        code_prefix: Code prefix (``None``: bare concept names).
        max_categories: String concepts with more distinct values keep the base
            code and store the value in ``text_value``.
        time_anchor: Start of each subject's timeline for sources without dates.
        dataset_version: Recorded in ``dataset.json``. Default: the version
            of the attached source; another value raises.
        created_at: Recorded in ``dataset.json`` (default: now, UTC).
        n_workers: Passed to ``load_concepts``.
        concept_batch_size: Concepts loaded per ``load_concepts`` call.
        on_unavailable: ``"raise"`` re-raises a concept that fails to load;
            concepts without items for the source are always skipped.
        overwrite: Replace an existing export in ``out_dir``.
        validate: Run :func:`validate_meds` on the result and raise on errors.

    Returns:
        A :class:`MedsExportReport`.
    """
    if logical not in ("event", "numeric"):
        raise ValueError(f"logical={logical!r}: expected 'event' or 'numeric'")
    if subjects_per_shard < 1 or concept_batch_size < 1:
        raise ValueError("subjects_per_shard and concept_batch_size must be >= 1")
    bin_mode = BinMode(bin_mode)  # accepts the string spellings, rejects unknown modes
    if bin_mode == BinMode.RAW:
        raise ValueError(
            "export_meds does not support bin_mode=BinMode.RAW: raw source time stamps "
            "are neither stay-relative offsets nor on a common scale, so they cannot be "
            "placed on the MEDS timeline. Use BinMode.LEFT, RIGHT or IRREGULAR."
        )

    out = Path(out_dir)
    cfg = env.config
    source = cfg.name
    if dataset_version is None:
        dataset_version = cfg.version
    elif cfg.version is not None and dataset_version != cfg.version:
        raise ValueError(
            f"dataset_version={dataset_version!r}, but the attached source is {cfg.key}"
        )
    dictionary = load_concept_dict()
    if concepts is None:
        concepts = sorted(n for n in dictionary if n[0] != "_")
    names = list(dict.fromkeys(concepts))
    if not names:
        raise ValueError("export_meds: no concepts given")

    stay_var = resolve_id_var(cfg, None)
    levels = sorted(cfg.id_cfg.items(), key=lambda kv: kv[1].position)
    if subject_level is None:
        subject_level = levels[0][0]
    if subject_level not in cfg.id_cfg:
        raise ValueError(f"subject_level {subject_level!r} not in {list(cfg.id_cfg)}")
    subject_var = cfg.id_cfg[subject_level].id

    _check_splits(splits)
    outcomes = sorted(set(subject_static) & {"death", *DISCHARGE_STAMPED})
    if outcomes:
        raise ValueError(f"subject_static cannot hold the outcomes {outcomes}")
    if any((out / part).exists() for part in _EXPORT_PARTS) and not overwrite:
        raise FileExistsError(f"{out} already holds a MEDS export (pass overwrite=True)")

    stays, absolute = _stay_map(env, stay_var, subject_var, time_anchor, patient_ids)
    shards = _assign_shards(stays["subject_id"], splits, seed, subjects_per_shard)
    stays = stays.join(shards.select("subject_id", "shard"), on="subject_id", how="inner")

    with _replacing(out) as work:
        staging = work / "_staging"
        report = MedsExportReport(out_dir=out, source=source)
        opts = _Opts(
            code_prefix=code_prefix,
            logical=logical,
            subject_static=frozenset(subject_static),
            max_categories=max_categories,
        )
        codes: dict[str, _CodeInfo] = {}

        def stage(name: str, df: pl.DataFrame) -> None:
            for (shard,), part in df.partition_by(
                "shard", as_dict=True, maintain_order=True
            ).items():
                path = staging / str(shard) / f"{name}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                part.select(_DATA_SCHEMA.names).write_parquet(path)

        # Stage 1: per concept batch -> staged long events per shard.
        for i in range(0, len(names), concept_batch_size):
            batch = names[i : i + concept_batch_size]
            loaded = load_concepts(
                batch,
                env,
                merge=False,
                patient_ids=patient_ids,
                interval=interval,
                bin_mode=bin_mode,
                aggregate=aggregate,
                n_workers=n_workers,
            )
            assert isinstance(loaded, dict)
            for name in batch:
                ccfg = dictionary.get(name)
                if name not in loaded:
                    reason, failure = _classify_missing(name, ccfg, cfg)
                    if failure and on_unavailable == "raise":
                        # Repeat the load with the batch options to surface the original error.
                        load_concept(
                            name,
                            env,
                            interval=interval,
                            bin_mode=bin_mode,
                            aggregate=aggregate,
                            patient_ids=patient_ids,
                            n_workers=n_workers,
                        )
                        raise RuntimeError(
                            f"{name}: dropped by load_concepts but loads on its own "
                            "with the same options"
                        )
                    report.skipped[name] = reason
                    continue
                tbl = loaded.pop(name)
                if tbl.id_vars[0] != stay_var:  # Event placement requires an ICU stay ID.
                    report.skipped[name] = f"keyed by {tbl.id_vars[0]!r}, not the ICU stay"
                    continue
                dropped: dict[str, int] = {}
                try:
                    events = _table_events(tbl, name, ccfg, opts, codes, dropped)
                except TypeError as exc:
                    report.skipped[name] = str(exc)
                    continue
                del tbl
                events, no_stay, no_dis = _attach_subject(events, stays)
                if no_stay:
                    dropped["no_stay"] = no_stay
                if no_dis:
                    dropped["no_discharge"] = no_dis
                if name == "death":
                    events = _death_rows(events, stays, source, codes, code_prefix, dropped)
                static = events.filter(pl.col(_KIND) == "null")
                if static.height:
                    kept, conflicts = _dedupe_static(static)
                    report.static_conflicts[name] = conflicts
                    dropped["duplicate_static"] = static.height - kept.height
                    events = pl.concat([events.filter(pl.col(_KIND) != "null"), kept])
                dropped = {k: v for k, v in dropped.items() if v}
                if dropped:
                    report.dropped[name] = dropped
                n_death = events.filter(pl.col("code") == MEDS_DEATH).height
                report.events[name] = events.height - n_death
                if n_death:
                    report.events[MEDS_DEATH] = n_death
                stage(name, events)
            del loaded

        if stay_events:
            adm, dis = (
                _join_code(code_prefix, "ICU_ADMISSION"),
                _join_code(code_prefix, "ICU_DISCHARGE"),
            )
            for code_name, col, desc in (
                (adm, "origin", "ICU admission"),
                (dis, "icu_discharge", "ICU discharge"),
            ):
                ev = stays.filter(pl.col(col).is_not_null()).select(
                    "subject_id",
                    pl.col(col).alias("time"),
                    pl.lit(code_name).alias("code"),
                    pl.lit(None, dtype=pl.Float32).alias("numeric_value"),
                    pl.lit(None, dtype=pl.Int64).alias("integer_value"),
                    pl.lit(None, dtype=pl.String).alias("text_value"),
                    "stay_id",
                    pl.lit(None, dtype=pl.Datetime("us")).alias("end_time"),
                    "shard",
                )
                codes[code_name] = _CodeInfo(desc, [], None, None, None, "event")
                report.events[code_name.rsplit("//", 1)[-1]] = ev.height
                stage(f"__{desc.replace(' ', '_')}__", ev)

        # Stage 2: per shard -> sorted data file.
        used: set[str] = set()
        written: list[pl.Series] = []
        (work / "data").mkdir()
        for shard in shards["shard"].unique(maintain_order=True).to_list():
            files = sorted((staging / shard).glob("*.parquet"))
            if not files:  # no subject of this shard has an event
                continue
            rel = f"{shard}.parquet"
            n_rows, subjects, shard_codes = _write_shard(files, work / "data" / rel)
            report.shards.append(rel)
            report.n_events += n_rows
            report.n_subjects += subjects.len()
            written.append(subjects)
            used |= shard_codes
        shutil.rmtree(staging, ignore_errors=True)

        meta = work / "metadata"
        meta.mkdir()
        codes_tbl = _codes_table(codes, used)
        report.n_codes = codes_tbl.num_rows
        _write_table(codes_tbl, meta / "codes.parquet")
        if splits is not None:
            with_events = pl.concat(written) if written else pl.Series([], dtype=pl.Int64)
            split_tbl = (
                shards.filter(pl.col("subject_id").is_in(with_events.implode()))
                .select("subject_id", "split")
                .sort("subject_id")
                .to_arrow()
            )
            split_schema = pa.schema(
                [
                    pa.field("subject_id", pa.int64(), nullable=False),
                    pa.field("split", pa.string(), nullable=False),
                ]
            )
            _write_table(split_tbl.cast(split_schema), meta / "subject_splits.parquet")

        exported = [n for n in names if n not in report.skipped]
        dataset: dict[str, Any] = {
            "dataset_name": source,
            **({"dataset_version": dataset_version} if dataset_version else {}),
            "etl_name": "pricu",
            "etl_version": __version__,
            "meds_version": MEDS_VERSION,
            "created_at": (created_at or datetime.now(UTC)).isoformat(),
            "raw_source_id_columns": ["stay_id"],
            "other_extension_columns": ["end_time", "integer_value"],
            "pricu": {
                "source": source,
                "stay_id": stay_var,
                "subject_level": subject_level,
                "subject_id": subject_var,
                "time": "source datetimes (date-shifted by the source)"
                if absolute
                else "synthetic",
                "time_anchor": None if absolute else time_anchor.isoformat(),
                "interval_seconds": interval.total_seconds(),
                "bin_mode": str(bin_mode),
                "aggregate": aggregate,
                "logical": logical,
                "windows": "start_end",
                "subject_static": sorted(subject_static),
                "discharge_stamped": dict(sorted(DISCHARGE_STAMPED.items())),
                "death": "one per subject, not before its last ICU admission or discharge",
                "stay_events": stay_events,
                "code_prefix": code_prefix,
                "concepts": exported,
                "skipped": dict(sorted(report.skipped.items())),
            },
        }
        (meta / "dataset.json").write_text(json.dumps(dataset, indent=2) + "\n")
        if validate:
            report.validation = validate_meds(work)
            if not report.validation.ok:
                raise ValueError(f"MEDS export failed validation: {report.validation.errors[:5]}")
            report.validation.root = out
    logger.info(
        "MEDS export %s: %d events, %d subjects, %d codes, %d shards, %d skipped",
        source,
        report.n_events,
        report.n_subjects,
        report.n_codes,
        len(report.shards),
        len(report.skipped),
    )
    return report


def _data_files(root: Path) -> list[Path]:
    return sorted((root / "data").rglob("*.parquet"))


_REQUIRED = {
    "subject_id": pa.int64(),
    "time": pa.timestamp("us"),
    "code": pa.string(),
}
_OPTIONAL = {
    "numeric_value": (pa.float32(),),
    "integer_value": (pa.int64(),),
    "text_value": (pa.large_string(), pa.string()),
}


def validate_meds(root: str | Path, *, strict: bool = False) -> MedsValidationReport:
    """Check a MEDS dataset's schemas, event order and metadata.

    Check column names and types in each data file. Each subject must occupy
    one contiguous group in one file, with events sorted by time and nulls
    first. ``codes.parquet`` must list every code. If present,
    ``subject_splits.parquet`` must have exactly one row per data subject.

    Args:
        root: Dataset directory (holds ``data/`` and ``metadata/``).
        strict: Also validate with the ``meds`` package schemas (needs
            ``pip install "pricu[meds]"``).

    Returns:
        A :class:`MedsValidationReport`.
    """
    root = Path(root)
    rep = MedsValidationReport(root=root)
    files = _data_files(root)
    rep.n_shards = len(files)
    if not files:
        rep.errors.append("no data files under data/")
    seen: dict[int, str] = {}
    data_codes: set[str] = set()
    for f in files:
        name = str(f.relative_to(root))
        tbl = pq.read_table(f)
        schema = tbl.schema
        for col, typ in _REQUIRED.items():
            if col not in schema.names:
                rep.errors.append(f"{name}: missing column {col}")
            elif schema.field(col).type != typ:
                rep.errors.append(f"{name}: {col} is {schema.field(col).type}, expected {typ}")
        for col, typs in _OPTIONAL.items():
            if col in schema.names and schema.field(col).type not in typs:
                rep.errors.append(f"{name}: {col} is {schema.field(col).type}")
        if any(c not in schema.names for c in _REQUIRED):
            continue
        df = pl.from_arrow(tbl.select(list(_REQUIRED)))
        assert isinstance(df, pl.DataFrame)
        rep.n_events += df.height
        if df["subject_id"].null_count() or df["code"].null_count():
            rep.errors.append(f"{name}: null subject_id or code")
        runs = df.select(pl.col("subject_id").rle_id().max()).item()
        subjects = df["subject_id"].drop_nulls().unique().to_list()
        if df.height and runs is not None and runs + 1 != len(subjects):
            rep.errors.append(f"{name}: subjects are not contiguous")
        unsorted = df.select(
            (
                (pl.col("subject_id") == pl.col("subject_id").shift(1))
                & (
                    (pl.col("time").is_null() & pl.col("time").shift(1).is_not_null())
                    | (pl.col("time") < pl.col("time").shift(1))
                )
            ).sum()
        ).item()
        if unsorted:
            rep.errors.append(f"{name}: {unsorted} events out of time order")
        for s in subjects:
            if s in seen:
                rep.errors.append(f"subject {s} in both {seen[s]} and {name}")
                break
            seen[s] = name
        data_codes |= set(df["code"].drop_nulls().unique().to_list())
    rep.n_subjects = len(seen)

    codes_path = root / "metadata" / "codes.parquet"
    if not codes_path.exists():
        rep.errors.append("metadata/codes.parquet missing")
    else:
        codes = pl.read_parquet(codes_path)
        rep.n_codes = codes.height
        if "code" not in codes.columns:
            rep.errors.append("codes.parquet: missing column code")
        else:
            if codes["code"].n_unique() != codes.height:
                rep.errors.append("codes.parquet: duplicate codes")
            missing = data_codes - set(codes["code"].to_list())
            if missing:
                rep.errors.append(
                    f"codes.parquet lacks {len(missing)} codes, e.g. {sorted(missing)[:3]}"
                )

    splits_path = root / "metadata" / "subject_splits.parquet"
    if splits_path.exists():
        sp = pl.read_parquet(splits_path)
        if sp.columns != ["subject_id", "split"]:
            rep.errors.append(f"subject_splits.parquet columns {sp.columns}")
        else:
            if sp.null_count().row(0) != (0, 0):
                rep.errors.append("subject_splits.parquet has null values")
            n_dup = sp["subject_id"].drop_nulls().is_duplicated().sum()
            if n_dup:
                rep.errors.append(f"subject_splits.parquet: {n_dup} rows of subjects split twice")
            if set(sp["subject_id"].drop_nulls().to_list()) != set(seen):
                rep.errors.append("subject_splits.parquet subjects differ from the data")

    if strict:
        _validate_with_meds(root, files, rep)
    return rep


def _validate_with_meds(root: Path, files: list[Path], rep: MedsValidationReport) -> None:
    try:
        import meds
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError("validate_meds(strict=True) needs `pip install pricu[meds]`") from exc
    checks: list[tuple[Any, Path]] = [(meds.DataSchema, f) for f in files]
    checks.append((meds.CodeMetadataSchema, root / "metadata" / "codes.parquet"))
    splits = root / "metadata" / "subject_splits.parquet"
    if splits.exists():
        checks.append((meds.SubjectSplitSchema, splits))
    for schema, path in checks:
        try:
            schema.validate(pq.read_table(path))
        except Exception as exc:  # noqa: BLE001 - report every schema failure
            rep.errors.append(f"meds {schema.__name__} {path.relative_to(root)}: {exc}")
    ds = root / "metadata" / "dataset.json"
    if ds.exists():
        try:
            meds.DatasetMetadataSchema.validate(json.loads(ds.read_text()))
        except Exception as exc:  # noqa: BLE001
            rep.errors.append(f"meds DatasetMetadataSchema: {exc}")
