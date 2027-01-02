"""Pydantic v2 models for ricu's JSON source configurations.

Normalize empty defaults and fields that accept scalars or lists.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ColSpec(StrEnum):
    """Column type specification mapping R readr col_* types."""

    INTEGER = "col_integer"
    DOUBLE = "col_double"
    CHARACTER = "col_character"
    DATETIME = "col_datetime"
    LOGICAL = "col_logical"
    SKIP = "col_skip"

    def to_polars_type(self) -> pl.DataType | None:
        """Convert to Polars data type. Returns None for SKIP."""
        mapping: dict[ColSpec, pl.DataType | None] = {
            ColSpec.INTEGER: pl.Int64(),
            ColSpec.DOUBLE: pl.Float64(),
            ColSpec.CHARACTER: pl.Utf8(),
            ColSpec.DATETIME: pl.Utf8(),  # Read as string, parse after
            ColSpec.LOGICAL: pl.Boolean(),
            ColSpec.SKIP: None,
        }
        return mapping[self]


class ColumnConfig(BaseModel):
    """Configuration for a single column in a table."""

    model_config = ConfigDict(frozen=True)

    name: str  # CSV column name (may differ from ricu name / dict key)
    spec: ColSpec
    format: str | None = None  # Datetime format string (only for col_datetime)


class PartitionConfig(BaseModel):
    """Partitioning configuration for large tables."""

    model_config = ConfigDict(frozen=True)

    col: str
    breaks: list[int]

    @field_validator("breaks", mode="before")
    @classmethod
    def normalize_breaks(cls, v: Any) -> list[int]:
        """Wrap a single breakpoint in a list."""
        if isinstance(v, int):
            return [v]
        return v  # type: ignore[no-any-return]

    @property
    def n_partitions(self) -> int:
        """Number of partitions (one more than number of breaks)."""
        return len(self.breaks) + 1


class TableDefaults(BaseModel):
    """Default column roles for a table."""

    model_config = ConfigDict(frozen=True)

    id_var: str | None = None
    index_var: str | None = None
    val_var: str | None = None
    unit_var: str | None = None
    time_vars: list[str] = []

    @field_validator("time_vars", mode="before")
    @classmethod
    def normalize_time_vars(cls, v: Any) -> list[str]:
        """Wrap a single time column name in a list."""
        if isinstance(v, str):
            return [v]
        return v  # type: ignore[no-any-return]


class TableConfig(BaseModel):
    """Configuration for a single table within a data source."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    table_name: str  # Set from dict key during parsing
    files: list[str]
    defaults: TableDefaults = TableDefaults()
    cols: dict[str, ColumnConfig] = {}
    num_rows: int | None = None
    partitioning: PartitionConfig | None = None
    zip_file: str | None = None  # HiRID uses this
    callback: str | None = (
        None  # Import-time table transformation (name in import_callbacks.TABLE_CALLBACKS)
    )
    # CSV encoding defaults to "utf8-lossy", which replaces invalid UTF-8 bytes with U+FFFD.
    # For encodings outside "utf8" and "utf8-lossy", streaming reads a temporary UTF-8
    # copy (see ``_stream_csv``).
    encoding: str | None = None
    # Stream partitioned CSVs by default to bound memory use. Eager import reads the whole table.
    import_mode: Literal["stream", "eager"] | None = None
    # Require an explicit ``import_src(..., tables=[...])`` entry for optional tables
    # such as large tables derived from another table.
    import_on_request: bool = False

    @field_validator("files", mode="before")
    @classmethod
    def normalize_files(cls, v: Any) -> list[str]:
        """Normalize single string to list."""
        if isinstance(v, str):
            return [v]
        return v  # type: ignore[no-any-return]

    @field_validator("defaults", mode="before")
    @classmethod
    def normalize_defaults(cls, v: Any) -> dict[str, Any] | TableDefaults:
        """Normalize empty list [] to empty TableDefaults (e.g. eICU, MIIV)."""
        if isinstance(v, list):
            return TableDefaults()
        return v  # type: ignore[no-any-return]

    @property
    def col_rename_map(self) -> dict[str, str]:
        """CSV name → ricu name for columns that differ.

        Example: MIMIC has CSV name 'SUBJECT_ID' mapped to ricu name 'subject_id'.
        """
        return {
            col_cfg.name: ricu_name
            for ricu_name, col_cfg in self.cols.items()
            if col_cfg.name != ricu_name and col_cfg.spec != ColSpec.SKIP
        }

    @property
    def ricu_col_names(self) -> list[str]:
        """Column names in ricu convention (dict keys), excluding skipped columns."""
        return [name for name, cfg in self.cols.items() if cfg.spec != ColSpec.SKIP]

    @property
    def csv_col_names(self) -> list[str]:
        """CSV column names, excluding skipped columns."""
        return [cfg.name for cfg in self.cols.values() if cfg.spec != ColSpec.SKIP]

    @model_validator(mode="after")
    def check_import_mode(self) -> TableConfig:
        """Streaming applies a table callback chunk by chunk, so it must be row-local."""
        from pricu.data.import_callbacks import ROW_LOCAL_CALLBACKS

        if (
            self.import_mode == "stream"
            and self.callback is not None
            and self.callback not in ROW_LOCAL_CALLBACKS
        ):
            raise ValueError(
                f"Table '{self.table_name}': import_mode 'stream' is incompatible "
                f"with callback '{self.callback}', which needs the whole table"
            )
        return self

    @property
    def streams_csv(self) -> bool:
        """Whether CSV sources of this table are imported chunk-by-chunk."""
        if self.callback is not None:
            return self.import_mode == "stream"
        if self.import_mode is not None:
            return self.import_mode == "stream"
        return self.is_partitioned

    @property
    def is_partitioned(self) -> bool:
        """Whether the table is imported as several Parquet partitions."""
        return self.partitioning is not None

    @property
    def n_partitions(self) -> int:
        """Number of Parquet partitions (1 if not partitioned)."""
        if self.partitioning is None:
            return 1
        return self.partitioning.n_partitions

    @property
    def datetime_cols(self) -> dict[str, str]:
        """Ricu column names that are datetime type, mapped to their format string."""
        return {
            name: cfg.format or "%Y-%m-%d %H:%M:%S"
            for name, cfg in self.cols.items()
            if cfg.spec == ColSpec.DATETIME
        }

    @property
    def logical_cols(self) -> list[str]:
        """CSV column names that are logical/boolean type."""
        return [cfg.name for cfg in self.cols.values() if cfg.spec == ColSpec.LOGICAL]

    def polars_schema_overrides(self) -> dict[str, pl.DataType]:
        """Build Polars schema_overrides dict for CSV reading.

        Uses CSV column names (not ricu names) as keys.
        Datetimes and logicals are read as Utf8 for robust parsing.
        """
        overrides: dict[str, pl.DataType] = {}
        for col_cfg in self.cols.values():
            if col_cfg.spec == ColSpec.LOGICAL:
                # Read as string, parse "t"/"f" after
                overrides[col_cfg.name] = pl.Utf8()
            else:
                dtype = col_cfg.spec.to_polars_type()
                if dtype is not None:
                    overrides[col_cfg.name] = dtype
        return overrides

    def csv_columns_to_read(self) -> list[str]:
        """CSV column names to read (excluding skipped)."""
        return [cfg.name for cfg in self.cols.values() if cfg.spec != ColSpec.SKIP]


class IdLevelConfig(BaseModel):
    """Configuration for one ID level (patient, hadm, icustay)."""

    model_config = ConfigDict(frozen=True)

    id: str  # Column name for this ID level
    position: int  # Hierarchy position (1=broadest)
    start: str | None = None  # Start time column
    end: str | None = None  # End time column
    table: str | None = None  # Table where this ID is defined


class UnitMappingConfig(BaseModel):
    """A source-specific unit, e.g. AUMC's ``{"symbol": "uur", "def": "1 hour"}``.

    R installs these with ``units::install_unit(symbol, def)`` when the source
    is attached (``setup-attach.R``); ``unt_cncpt`` unit conversion uses them.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    symbol: str
    definition: str = Field(alias="def")


class SourceConfig(BaseModel):
    """Top-level configuration for an ICU data source."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    # Set by the loader from the version overlay; None for a versionless source.
    version: str | None = None
    url: str | None = None
    class_prefix: list[str] = []
    id_cfg: dict[str, IdLevelConfig]
    tables: dict[str, TableConfig]
    unit_mapping: list[UnitMappingConfig] = []

    @field_validator("name")
    @classmethod
    def check_name(cls, v: str) -> str:
        """``@`` separates a source name from its version in a key."""
        if "@" in v:
            raise ValueError(f"source name {v!r} must not contain '@'")
        return v

    @field_validator("version")
    @classmethod
    def check_version(cls, v: str | None) -> str | None:
        """A version is dot-separated integers without leading zeros."""
        from pricu.config.loader import is_version

        if v is not None and not is_version(v):
            raise ValueError(f"malformed version {v!r}: expected e.g. '3.1'")
        return v

    @field_validator("class_prefix", mode="before")
    @classmethod
    def normalize_class_prefix(cls, v: Any) -> list[str]:
        """Normalize missing class_prefix."""
        if isinstance(v, str):
            return [v]
        return v  # type: ignore[no-any-return]

    @model_validator(mode="before")
    @classmethod
    def set_defaults(cls, data: Any) -> Any:
        """Set class_prefix default to [name] and inject table_name into TableConfigs."""
        if isinstance(data, dict):
            if "class_prefix" not in data or not data["class_prefix"]:
                data["class_prefix"] = [data.get("name", "")]

            tables = data.get("tables", {})
            if isinstance(tables, dict):
                for tbl_name, tbl_cfg in tables.items():
                    if isinstance(tbl_cfg, dict):
                        tbl_cfg["table_name"] = tbl_name

        return data

    @property
    def key(self) -> str:
        """``name@version``, or the name of a versionless source."""
        return self.name if self.version is None else f"{self.name}@{self.version}"

    @property
    def table_names(self) -> list[str]:
        """All table names defined for this source."""
        return list(self.tables.keys())

    @property
    def id_vars(self) -> list[str]:
        """All ID column names, ordered by position."""
        sorted_levels = sorted(self.id_cfg.values(), key=lambda x: x.position)
        return [level.id for level in sorted_levels]


class ItemClass(StrEnum):
    """Item type classification from R's init_itm()."""

    SEL = "sel_itm"  # Select by ID match (default)
    COL = "col_itm"  # Entire column is value
    RGX = "rgx_itm"  # Select by regex match
    FUN = "fun_itm"  # Custom function only
    HRD = "hrd_itm"  # HiRID-specific (units from separate table)
    SIC = "sic_itm"  # SICdb-specific
    NUL = "nul_itm"  # Placeholder (source doesn't have this concept)


class ItemConfig(BaseModel):
    """Configuration for a single item within a concept's sources."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    # Discriminator -- determines loading strategy
    class_: ItemClass = Field(default=ItemClass.SEL, alias="class")

    # Core fields (present on most items)
    table: str | None = None
    callback: str | None = None  # Unevaluated R callback string

    # Selection fields (sel_itm, hrd_itm, sic_itm)
    ids: list[int | str] | None = None
    sub_var: str | None = None

    # Column fields (col_itm)
    val_var: str | None = None
    unit_val: str | None = None  # Fixed unit string for col_itm

    # Regex fields (rgx_itm)
    regex: str | None = None

    # Time/duration fields
    index_var: str | None = None
    dur_var: str | None = None
    stop_var: str | None = None
    end_var: str | None = None
    time_var: str | list[str] | None = None  # Can be list for multiple time cols
    time_vars: list[str] | None = None
    aux_time: str | None = None

    # Rate/medication fields
    grp_var: str | None = None  # Group variable (e.g., infusionid, linkorderid)
    rate_uom: str | None = None  # Rate unit-of-measure column
    rate_var: str | None = None
    weight_var: str | None = None  # Patient weight column
    rel_weight: str | None = None  # Relative weight column
    amount_var: str | None = None
    auom_var: str | None = None  # Amount unit-of-measure column
    dose_var: str | None = None
    doseunit_var: str | None = None
    status_var: str | None = None  # Column that tells the start, the end and single doses

    # Unit fields
    unit_var: str | None = None  # Column containing unit string
    dir_var: str | None = None

    # Pharmacy / routing
    pharmacy_id: str | None = None
    route_var: str | None = None
    category_var: str | None = None
    version_var: str | None = None

    # The item target overrides the concept target.
    target: str | None = None  # "ts_tbl", "id_tbl", "win_tbl"
    interval: str | None = None  # e.g., "00:01:00"
    exact_time: bool = False  # Times are not rounded to the time step, the callback does so
    win_type: str | None = None  # e.g., "hadm", "icustay"

    adm_time: str | None = None
    death_date: str | None = None
    hadm_id: str | None = None
    outtime: str | None = None

    @field_validator("ids", mode="before")
    @classmethod
    def normalize_ids(cls, v: Any) -> list[int | str] | None:
        """Wrap a single integer or string ID in a list."""
        if v is None:
            return None
        if isinstance(v, (int, str)):
            return [v]
        return list(v)

    @field_validator("time_vars", mode="before")
    @classmethod
    def normalize_time_vars(cls, v: Any) -> list[str] | None:
        """Normalize single string to list."""
        if v is None:
            return None
        if isinstance(v, str):
            return [v]
        return list(v)


class ConceptClass(StrEnum):
    """Concept type classification from R's new_cncpt()."""

    NUM = "num_cncpt"  # Numeric (default)
    INT = "int_cncpt"  # Integer
    INTEGER = "integer_cncpt"  # Integer (alternate spelling in R)
    FCT = "fct_cncpt"  # Factor/categorical
    LGL = "lgl_cncpt"  # Logical/boolean
    REC = "rec_cncpt"  # Recursive (aggregates sub-concepts)
    UNT = "unt_cncpt"  # Unit-aware numeric
    CHR = "character_cncpt"  # Character/string


class OmopMatch(StrEnum):
    """How closely an OMOP concept matches a pricu concept."""

    EXACT = "exact"  # same variable
    BROADER = "broader"  # OMOP concept is more general (e.g. the ingredient of a drug rate)
    RELATED = "related"  # associated, but not a parent (e.g. the ingredient of a duration)
    NONE = "none"  # no suitable standard concept


class OmopSource(StrEnum):
    """Provenance of an OMOP link."""

    RICU = "ricu"  # the omopid shipped by CRAN ricu 0.6.3
    PRICU = "pricu"  # chosen by pricu (missing, invalid or loose ricu id)
    PRICU_REMAP = "pricu-remap"  # standard "Maps to" target of a non-standard ricu id


class OmopConcept(BaseModel):
    """Link from a concept to an OMOP standard concept, used only as MEDS export metadata.

    Concept loading never reads it. ``omopid`` keeps the id ricu ships, for provenance.
    ``verified_on`` and ``vocabulary_version`` record when and against which OHDSI
    vocabulary version the id was checked as standard and valid.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # strict: a bool (``True`` is an int in Python) or a float is not an id
    concept_id: Annotated[int, Field(strict=True, gt=0)] | None = None
    vocabulary_id: str | None = None
    concept_code: str | None = None
    concept_name: str | None = None
    domain_id: str | None = None
    match: OmopMatch
    source: OmopSource
    note: str | None = None
    verified_on: date | None = None
    vocabulary_version: str | None = None

    @field_validator(
        "vocabulary_id", "concept_code", "concept_name", "domain_id", "note", "vocabulary_version"
    )
    @classmethod
    def _not_blank(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("must not be blank")
        return v

    @field_validator("vocabulary_id", "concept_code")
    @classmethod
    def _no_padding(cls, v: str | None) -> str | None:
        # part of the MEDS code ``<vocabulary_id>/<concept_code>``
        if v is not None and v != v.strip():
            raise ValueError("must not have leading or trailing whitespace")
        return v

    @model_validator(mode="after")
    def _check_match(self) -> OmopConcept:
        linked = (self.concept_id, self.vocabulary_id, self.concept_code)
        if self.match is OmopMatch.NONE:
            if any(v is not None for v in linked):
                raise ValueError("omop: match 'none' must not carry a concept")
            if not self.note:
                raise ValueError("omop: match 'none' needs a note")
        elif any(v is None for v in linked):
            raise ValueError(
                f"omop: match '{self.match}' needs concept_id > 0, vocabulary_id, concept_code"
            )
        return self

    @property
    def code(self) -> str | None:
        """``<vocabulary_id>/<concept_code>`` (e.g. ``LOINC/8867-4``), None without a concept."""
        if self.vocabulary_id is None or self.concept_code is None:
            return None
        return f"{self.vocabulary_id}/{self.concept_code}"


class ConceptConfig(BaseModel):
    """Configuration for a single clinical concept."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    # Identity (injected from dict key, like table_name in TableConfig)
    name: str

    # Discriminator
    class_: ConceptClass | list[ConceptClass] = Field(default=ConceptClass.NUM, alias="class")

    # Common fields
    description: str
    category: str | None = None
    omopid: int | None = None  # as shipped by ricu (provenance); see ``omop``
    omop: OmopConcept | None = None  # link to an OMOP standard concept

    # Target table type: "ts_tbl" (default), "id_tbl", "win_tbl"
    target: str = "ts_tbl"

    # Aggregation function name (e.g., "mean", "max", "first")
    # For rec_cncpt, can be a list (one per sub-concept)
    aggregate: str | list[str | None] | list[list[str] | list[bool]] | None = None

    # Numeric concept fields (num_cncpt, int_cncpt, unt_cncpt)
    unit: str | list[str] | list[list[str]] | None = None
    min: float | int | None = None
    max: float | int | None = None

    # Factor concept fields (fct_cncpt)
    levels: list[str] | None = None

    # Recursive concept fields (rec_cncpt)
    concepts: list[str] | None = None  # Sub-concept names
    callback: str | None = None  # Concept-level callback
    keep_components: list[bool] | None = None  # Which sub-concepts to keep
    # Time step of the sub-concepts, e.g., "00:01:00", or {"dobu_dur": "00:01:00"} for single ones
    interval: str | dict[str, str] | None = None
    max_interval: str | None = None  # The same for the others, but only in place of a longer one

    # Map source names to item lists. Use None for rec_cncpt and an empty dict
    # for other concepts without sources.
    sources: dict[str, list[ItemConfig]] | None = None

    @field_validator("class_", mode="before")
    @classmethod
    def normalize_class(cls, v: Any) -> ConceptClass | list[ConceptClass]:
        """Handle list class like ['unt_cncpt', 'num_cncpt']."""
        if isinstance(v, list):
            return [ConceptClass(x) for x in v]
        if isinstance(v, str):
            return ConceptClass(v)
        return v  # type: ignore[no-any-return]

    @field_validator("concepts", mode="before")
    @classmethod
    def normalize_concepts(cls, v: Any) -> list[str] | None:
        """Wrap a single concept name in a list."""
        if v is None:
            return None
        if isinstance(v, str):
            return [v]
        return list(v)

    @model_validator(mode="after")
    def _check_interval(self) -> ConceptConfig:
        """An ``interval`` by name must name sub-concepts."""
        if isinstance(self.interval, dict):
            unknown = sorted(self.interval.keys() - set(self.concepts or []))
            if unknown:
                raise ValueError(f"{self.name}: interval names {unknown}, not in concepts")
        return self

    @property
    def is_recursive(self) -> bool:
        """Whether this is a recursive concept (rec_cncpt)."""
        if isinstance(self.class_, list):
            return ConceptClass.REC in self.class_
        return self.class_ == ConceptClass.REC

    @property
    def source_names(self) -> list[str]:
        """Data sources whose item lists this concept carries (``name@version`` keys included)."""
        if self.sources is None:
            return []
        return sorted(self.sources.keys())

    @property
    def primary_class(self) -> ConceptClass:
        """Primary concept class (first if list)."""
        if isinstance(self.class_, list):
            return self.class_[0]
        return self.class_

    def items_for_source(self, source_name: str, version: str | None = None) -> list[ItemConfig]:
        """Return the items of the concept for a source.

        A ``"name@version"`` entry replaces the source's list for that
        version; an empty list makes the concept unavailable there.

        Args:
            source_name: Source name.
            version: Source version, e.g. ``env.config.version``.
        """
        if self.sources is None:
            return []
        if version is not None:
            scoped = self.sources.get(f"{source_name}@{version}")
            if scoped is not None:
                return scoped
        return self.sources.get(source_name, [])

    def has_items(self, source_name: str, version: str | None = None) -> bool:
        """Whether the concept has items for a source (see :meth:`items_for_source`)."""
        return bool(self.items_for_source(source_name, version))
