"""Typed API and domain contracts for the Text-to-SQL pipeline."""

import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config import API_MAX_HISTORY_TURNS


class QueryRoute(StrEnum):
    """Supported request execution routes."""

    ANALYTICS = "ANALYTICS"
    GENERAL = "GENERAL"


class ChatTurn(BaseModel):
    """One validated conversational history entry."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class QueryPayload(BaseModel):
    """Public API request contract."""

    prompt: str = Field(..., min_length=5, max_length=600)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    history: list[dict[str, str]] | None = Field(default_factory=list, max_length=100)

    @field_validator("history")
    @classmethod
    def retain_recent_history(
        cls,
        value: list[dict[str, str]] | None,
    ) -> list[dict[str, str]] | None:
        """Retain only the newest bounded conversation turns."""
        if value is None:
            return None
        return value[-API_MAX_HISTORY_TURNS:]


class QueryAnalysis(BaseModel):
    """Stable structured interpretation of one normalized analytics request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_query: str = Field(min_length=1)
    normalized_query: str = Field(min_length=1)
    requested_entities: tuple[str, ...] = ()
    requested_metrics: tuple[str, ...] = ()
    dimensions: tuple[str, ...] = ()
    filters: tuple[str, ...] = ()
    date_windows: tuple[str, ...] = ()
    grouping: tuple[str, ...] = ()
    ordering: tuple[str, ...] = ()
    explicit_tables: tuple[str, ...] = ()
    explicit_columns: tuple[str, ...] = ()
    unresolved_ambiguities: tuple[str, ...] = ()

    @field_validator(
        "requested_entities",
        "requested_metrics",
        "dimensions",
        "filters",
        "date_windows",
        "grouping",
        "ordering",
        "explicit_tables",
        "explicit_columns",
        "unresolved_ambiguities",
        mode="before",
    )
    @classmethod
    def normalize_fragments(cls, value: Any) -> tuple[str, ...]:
        """Trim, remove empty fragments, and preserve stable first-seen order."""
        if value is None:
            return ()
        fragments = value if isinstance(value, (list, tuple)) else (value,)
        return tuple(dict.fromkeys(str(item).strip() for item in fragments if str(item).strip()))

    @property
    def requires_clarification(self) -> bool:
        """Return whether interpretation found unresolved business meaning."""
        return bool(self.unresolved_ambiguities)

    def build_retrieval_query(self) -> str:
        """Build one deterministic schema-retrieval query from structured facets."""
        facets = (
            ("Entities", self.requested_entities),
            ("Metrics", self.requested_metrics),
            ("Dimensions", self.dimensions),
            ("Filters", self.filters),
            ("Date windows", self.date_windows),
            ("Grouping", self.grouping),
            ("Ordering", tuple(item for item in self.ordering if item.lower() != "unspecified")),
            ("Tables", self.explicit_tables),
            ("Columns", self.explicit_columns),
        )
        lines = [self.normalized_query]
        lines.extend(f"{label}: {', '.join(values)}" for label, values in facets if values)
        return "\n".join(lines)


class StandardResponse(BaseModel):
    """Public API response contract."""

    query_id: str
    session_id: str
    status: str
    route: str
    payload: dict


class DependencyHealth(BaseModel):
    """Sanitized readiness result for one application dependency."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["healthy", "unhealthy"]
    detail: str = Field(min_length=1)


class LivenessResponse(BaseModel):
    """Process-level liveness response independent of external dependencies."""

    status: Literal["alive"] = "alive"


class ReadinessResponse(BaseModel):
    """Aggregated dependency readiness response."""

    status: Literal["ready", "not_ready"]
    dependencies: dict[str, DependencyHealth]


class RelationKind(StrEnum):
    """Supported relational database objects."""

    TABLE = "table"
    VIEW = "view"


class ConstraintKind(StrEnum):
    """PostgreSQL constraints represented in the schema catalog."""

    PRIMARY_KEY = "primary_key"
    UNIQUE = "unique"
    FOREIGN_KEY = "foreign_key"
    CHECK = "check"
    EXCLUDE = "exclude"
    NOT_NULL = "not_null"


class RoutineKind(StrEnum):
    """Database routine kinds inventoried as metadata."""

    FUNCTION = "function"
    PROCEDURE = "procedure"


class ColumnMetadata(BaseModel):
    """Normalized column metadata for a table or view."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    ordinal_position: int = Field(ge=1)
    data_type: str = Field(min_length=1)
    udt_name: str = Field(min_length=1)
    is_nullable: bool
    default: str | None = None
    estimated_cardinality: int | None = Field(default=None, ge=0)
    is_primary_key: bool = False
    is_unique: bool = False
    sample_values: list[str] = Field(default_factory=list)


class ConstraintMetadata(BaseModel):
    """Normalized PostgreSQL table constraint metadata."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    constraint_type: ConstraintKind
    columns: list[str] = Field(default_factory=list)
    referenced_relation: str | None = None
    referenced_columns: list[str] = Field(default_factory=list)
    definition: str = Field(min_length=1)
    is_validated: bool = True
    is_deferrable: bool = False
    initially_deferred: bool = False
    on_update: str | None = None
    on_delete: str | None = None
    match_type: str | None = None


class IndexMetadata(BaseModel):
    """Normalized PostgreSQL index metadata."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    columns: list[str] = Field(default_factory=list)
    is_unique: bool
    is_primary: bool
    is_valid: bool
    is_ready: bool
    definition: str = Field(min_length=1)
    predicate: str | None = None


class RelationshipMetadata(BaseModel):
    """One validated foreign-key edge in the relationship graph."""

    model_config = ConfigDict(extra="forbid")

    source_relation: str = Field(min_length=1)
    target_relation: str = Field(min_length=1)
    source_columns: list[str] = Field(min_length=1)
    target_columns: list[str] = Field(min_length=1)
    constraint_name: str = Field(min_length=1)
    on_update: str = "no_action"
    on_delete: str = "no_action"
    match_type: str = "simple"

    @model_validator(mode="after")
    def validate_column_alignment(self) -> "RelationshipMetadata":
        if len(self.source_columns) != len(self.target_columns):
            raise ValueError("foreign-key source and target columns must align")
        return self


class RelationMetadata(BaseModel):
    """One searchable table or view and its structural metadata."""

    model_config = ConfigDict(extra="forbid")

    schema_name: str = Field(min_length=1)
    table_name: str = Field(min_length=1)
    object_type: RelationKind
    columns: list[ColumnMetadata] = Field(default_factory=list)
    primary_key: list[str] = Field(default_factory=list)
    constraints: list[ConstraintMetadata] = Field(default_factory=list)
    indexes: list[IndexMetadata] = Field(default_factory=list)
    estimated_row_count: int | None = Field(default=None, ge=0)
    comment: str | None = None
    description: str = Field(min_length=1)

    @property
    def full_name(self) -> str:
        """Return the schema-qualified relation name."""
        return f"{self.schema_name}.{self.table_name}"

    @model_validator(mode="after")
    def validate_column_keys(self) -> "RelationMetadata":
        column_names = {column.name for column in self.columns}
        if not set(self.primary_key).issubset(column_names):
            raise ValueError(f"primary key references unknown columns in {self.full_name}")
        for constraint in self.constraints:
            if not set(constraint.columns).issubset(column_names):
                raise ValueError(
                    f"constraint {constraint.name} references unknown columns in {self.full_name}"
                )
        return self


class RoutineMetadata(BaseModel):
    """A function or procedure signature with a conservative execution classification."""

    model_config = ConfigDict(extra="forbid")

    schema_name: str = Field(min_length=1)
    name: str = Field(min_length=1)
    routine_type: RoutineKind
    identity_arguments: str
    signature: str = Field(min_length=1)
    result_type: str = Field(min_length=1)
    language: str = Field(min_length=1)
    volatility: Literal["volatile", "stable", "immutable"]
    parallel_safety: Literal["unsafe", "restricted", "safe"]
    is_security_definer: bool
    read_only_approved: bool = False
    approval_reason: str = Field(min_length=1)


class SchemaCatalog(BaseModel):
    """Deterministic database metadata snapshot consumed by retrieval and future planners."""

    model_config = ConfigDict(extra="forbid")

    relations: dict[str, RelationMetadata]
    relationships: list[RelationshipMetadata] = Field(default_factory=list)
    routines: list[RoutineMetadata] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_relationship_endpoints(self) -> "SchemaCatalog":
        for full_name, relation in self.relations.items():
            if full_name != relation.full_name:
                raise ValueError(f"relation key {full_name} does not match {relation.full_name}")

        relation_names = set(self.relations)
        for relationship in self.relationships:
            missing = {
                relationship.source_relation,
                relationship.target_relation,
            } - relation_names
            if missing:
                names = ", ".join(sorted(missing))
                raise ValueError(f"relationship endpoint not present in catalog: {names}")

            source_relation = self.relations[relationship.source_relation]
            target_relation = self.relations[relationship.target_relation]
            source_columns = {column.name for column in source_relation.columns}
            target_columns = {column.name for column in target_relation.columns}
            unknown_source = set(relationship.source_columns) - source_columns
            unknown_target = set(relationship.target_columns) - target_columns
            if unknown_source or unknown_target:
                names = ", ".join(sorted(unknown_source | unknown_target))
                raise ValueError(f"relationship references unknown columns: {names}")
        return self

    def to_retriever_catalog(self) -> dict[str, dict[str, Any]]:
        """Return the legacy relation mapping augmented with typed metadata payloads."""
        retriever_catalog: dict[str, dict[str, Any]] = {}
        for full_name, relation in sorted(self.relations.items()):
            related_edges = [
                relationship.model_dump(mode="json")
                for relationship in self.relationships
                if full_name in {relationship.source_relation, relationship.target_relation}
            ]
            retriever_catalog[full_name] = {
                "schema": relation.schema_name,
                "table_name": relation.table_name,
                "object_type": relation.object_type.value,
                "columns": [f"{column.name} ({column.data_type})" for column in relation.columns],
                "description": relation.description,
                "column_metadata": [column.model_dump(mode="json") for column in relation.columns],
                "primary_key": list(relation.primary_key),
                "constraints": [
                    constraint.model_dump(mode="json") for constraint in relation.constraints
                ],
                "indexes": [index.model_dump(mode="json") for index in relation.indexes],
                "relationships": related_edges,
                "estimated_row_count": relation.estimated_row_count,
                "comment": relation.comment,
            }
        return retriever_catalog


class GeneratedSql(BaseModel):
    """SQL generated for a validated analytics request."""

    sql: str = Field(min_length=1)
    attempt: int = Field(default=1, ge=1)
    auto_corrected: bool = False


class SqlValidationOutcome(BaseModel):
    """Result of schema and semantic SQL validation."""

    valid: bool
    errors: list[str] = Field(default_factory=list)


class DatabaseQueryPage(BaseModel):
    """One bounded raw database page with independently computed total count."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    columns: list[str]
    rows: list[tuple[Any, ...]]
    total_records: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)

    @property
    def returned_records(self) -> int:
        """Return the number of rows materialized for this page."""
        return len(self.rows)

    @property
    def has_more(self) -> bool:
        """Return whether additional rows exist after this page."""
        return self.offset + self.returned_records < self.total_records


class SqlExecutionResult(BaseModel):
    """Normalized database execution result for downstream formatting."""

    columns: list[str]
    rows: list[dict[str, Any]]
    total_records: int = Field(ge=0)
