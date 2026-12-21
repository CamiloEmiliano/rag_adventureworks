"""Versioned semantic metadata models, validation, and search projection."""

import re
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from models import RelationKind, RelationshipMetadata, RoutineKind, SchemaCatalog

DEFAULT_CATALOG_FILENAME = "adventureworks_v1.json"


class SemanticMetadataError(ValueError):
    """Raised when semantic metadata is malformed or inconsistent with a schema."""


class SemanticColumnMetadata(BaseModel):
    """Curated business meaning for a physical database column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()


class SemanticRelationMetadata(BaseModel):
    """Curated meaning and terminology for one table or view."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()
    object_type: RelationKind | None = None
    columns: dict[str, SemanticColumnMetadata] = Field(default_factory=dict)


class SemanticRelationshipMetadata(BaseModel):
    """Searchable meaning for one validated foreign-key relationship."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    constraint_name: str = Field(min_length=1)
    source_relation: str = Field(min_length=1)
    target_relation: str = Field(min_length=1)
    source_columns: tuple[str, ...] = Field(min_length=1)
    target_columns: tuple[str, ...] = Field(min_length=1)
    description: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()


class SemanticJoinPathMetadata(BaseModel):
    """An approved relationship sequence for a named analytical path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    relationships: tuple[str, ...] = Field(min_length=1)
    trigger_terms: tuple[str, ...] = Field(min_length=1)


class SemanticMetricMetadata(BaseModel):
    """A business metric and the physical columns used to calculate it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    expression: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()
    grain: str = Field(min_length=1)
    column_references: tuple[str, ...] = Field(min_length=1)
    join_path: str | None = None


class SemanticDateColumnMetadata(BaseModel):
    """A canonical date column for one analytics concept."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    column_reference: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()


class SemanticTermMetadata(BaseModel):
    """A canonical business term and accepted user-language synonyms."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    synonyms: tuple[str, ...] = ()
    related_object_references: tuple[str, ...] = ()


class SemanticAmbiguousTermMetadata(BaseModel):
    """A term that requires context and candidate mappings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    candidate_references: tuple[str, ...] = Field(min_length=1)
    clarification: str = Field(min_length=1)


class SemanticRoutineMetadata(BaseModel):
    """Curated searchable meaning for an explicitly approved read-only routine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()


class SemanticDatasetMetadata(BaseModel):
    """Dataset-level meaning and supported temporal boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    temporal_start: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    temporal_end: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class SemanticValidationReport(BaseModel):
    """Summary of a successful semantic-to-physical schema validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relation_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    relationship_count: int = Field(ge=0)
    join_path_count: int = Field(ge=0)
    metric_count: int = Field(ge=0)
    date_column_count: int = Field(ge=0)
    routine_count: int = Field(ge=0)
    uncovered_relations: tuple[str, ...] = ()


class SemanticCatalog(BaseModel):
    """Versioned business metadata independent from prompts and model clients."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    dataset: SemanticDatasetMetadata
    relations: dict[str, SemanticRelationMetadata] = Field(default_factory=dict)
    relationships: dict[str, SemanticRelationshipMetadata] = Field(default_factory=dict)
    join_paths: dict[str, SemanticJoinPathMetadata] = Field(default_factory=dict)
    metrics: dict[str, SemanticMetricMetadata] = Field(default_factory=dict)
    date_columns: dict[str, SemanticDateColumnMetadata] = Field(default_factory=dict)
    terminology: dict[str, SemanticTermMetadata] = Field(default_factory=dict)
    ambiguous_terms: dict[str, SemanticAmbiguousTermMetadata] = Field(default_factory=dict)
    routines: dict[str, SemanticRoutineMetadata] = Field(default_factory=dict)

    @field_validator("relations", "relationships", "metrics", "routines", mode="before")
    @classmethod
    def normalize_object_keys(cls, value: Any) -> dict[str, Any]:
        """Normalize physical object identifiers while retaining exact column case rules."""
        if not isinstance(value, dict):
            return value
        return {str(key).strip().lower(): item for key, item in value.items()}

    def validate_against(
        self,
        schema_catalog: SchemaCatalog,
        *,
        require_complete: bool = False,
    ) -> SemanticValidationReport:
        """Validate every semantic reference against one physical schema snapshot."""
        errors: list[str] = []
        relation_names = set(schema_catalog.relations)
        physical_relationships = self._index_relationships(schema_catalog.relationships)
        physical_columns = {
            relation_name: {column.name for column in relation.columns}
            for relation_name, relation in schema_catalog.relations.items()
        }

        for relation_name, metadata in self.relations.items():
            relation = schema_catalog.relations.get(relation_name)
            if relation is None:
                errors.append(f"semantic relation is absent from schema: {relation_name}")
                continue
            if metadata.object_type is not None and metadata.object_type != relation.object_type:
                errors.append(
                    f"semantic object type for {relation_name} is {metadata.object_type.value}, "
                    f"physical type is {relation.object_type.value}"
                )
            unknown_columns = set(metadata.columns) - physical_columns[relation_name]
            if unknown_columns:
                names = ", ".join(sorted(unknown_columns))
                errors.append(f"semantic relation {relation_name} has unknown columns: {names}")

        for relationship_id, metadata in self.relationships.items():
            relationship_key = (metadata.source_relation, metadata.constraint_name)
            matching_relationship = physical_relationships.get(relationship_key)
            if matching_relationship is None:
                errors.append(
                    f"semantic relationship {relationship_id} references unknown constraint "
                    f"{metadata.constraint_name}"
                )
                continue
            if not self._relationship_matches(metadata, matching_relationship):
                errors.append(
                    f"semantic relationship {relationship_id} does not match physical constraint "
                    f"{metadata.constraint_name}"
                )

        for join_path_id, metadata in self.join_paths.items():
            missing_relationships = set(metadata.relationships) - set(self.relationships)
            if missing_relationships:
                names = ", ".join(sorted(missing_relationships))
                errors.append(
                    f"semantic join path {join_path_id} has unknown relationships: {names}"
                )
                continue
            if not self._is_connected_join_path(metadata):
                errors.append(f"semantic join path {join_path_id} is not connected")

        for metric_id, metadata in self.metrics.items():
            self._validate_column_references(
                metadata.column_references,
                physical_columns,
                f"metric {metric_id}",
                errors,
            )
            if metadata.join_path is not None and metadata.join_path not in self.join_paths:
                errors.append(
                    f"metric {metric_id} references unknown join path {metadata.join_path}"
                )

        for date_id, metadata in self.date_columns.items():
            self._validate_column_references(
                (metadata.column_reference,),
                physical_columns,
                f"date column {date_id}",
                errors,
            )

        for term_id, metadata in self.terminology.items():
            self._validate_object_references(
                metadata.related_object_references,
                relation_names,
                physical_columns,
                f"term {term_id}",
                errors,
            )

        for term, metadata in self.ambiguous_terms.items():
            self._validate_object_references(
                metadata.candidate_references,
                relation_names,
                physical_columns,
                f"ambiguous term {term}",
                errors,
            )

        physical_routines = {routine.signature: routine for routine in schema_catalog.routines}
        for signature, _ in self.routines.items():
            routine = physical_routines.get(signature)
            if routine is None:
                errors.append(f"semantic routine signature is absent from schema: {signature}")
            elif routine.routine_type is RoutineKind.PROCEDURE or not routine.read_only_approved:
                errors.append(f"semantic routine is not approved for read-only use: {signature}")

        uncovered_relations = tuple(sorted(relation_names - set(self.relations)))
        if require_complete and uncovered_relations:
            errors.append(
                "semantic relation coverage is incomplete: " + ", ".join(uncovered_relations)
            )
        if require_complete:
            approved_routines = {
                routine.signature
                for routine in schema_catalog.routines
                if routine.routine_type is RoutineKind.FUNCTION and routine.read_only_approved
            }
            missing_routines = sorted(approved_routines - set(self.routines))
            if missing_routines:
                errors.append(
                    "semantic approved-routine coverage is incomplete: "
                    + ", ".join(missing_routines)
                )

        if errors:
            raise SemanticMetadataError("; ".join(errors))

        return SemanticValidationReport(
            relation_count=len(self.relations),
            column_count=sum(len(relation.columns) for relation in self.relations.values()),
            relationship_count=len(self.relationships),
            join_path_count=len(self.join_paths),
            metric_count=len(self.metrics),
            date_column_count=len(self.date_columns),
            routine_count=len(self.routines),
            uncovered_relations=uncovered_relations,
        )

    def normalize_query_terms(self, query: str) -> str:
        """Replace versioned business synonyms with canonical terms."""
        aliases: list[tuple[str, str]] = []
        for canonical, metadata in self.terminology.items():
            aliases.extend((synonym, canonical) for synonym in metadata.synonyms)
        aliases.sort(key=lambda item: len(item[0]), reverse=True)

        normalized = query
        for synonym, canonical in aliases:
            pattern = rf"(?<!\w){re.escape(synonym)}(?!\w)"
            normalized = re.sub(pattern, canonical, normalized, flags=re.IGNORECASE)
        return normalized

    def guidance_for_query(self, query: str) -> str:
        """Return deterministic relationship, metric, and ambiguity guidance for a query."""
        lowered_query = query.lower()
        matched_terms = {
            canonical
            for canonical, metadata in self.terminology.items()
            if self._contains_term(lowered_query, canonical)
            or any(self._contains_term(lowered_query, alias) for alias in metadata.synonyms)
        }
        guidance: list[str] = []

        for path_name, metadata in self.join_paths.items():
            if not set(metadata.trigger_terms).intersection(matched_terms):
                continue
            relationship_text = "; ".join(
                self.relationships[relationship_id].description
                for relationship_id in metadata.relationships
                if relationship_id in self.relationships
            )
            guidance.append(
                f"APPROVED JOIN PATH {path_name}: {metadata.description}. {relationship_text}"
            )

        for metric_name, metadata in self.metrics.items():
            if self._contains_term(lowered_query, metric_name) or any(
                self._contains_term(lowered_query, alias) for alias in metadata.aliases
            ):
                guidance.append(
                    f"METRIC {metric_name}: {metadata.description}. "
                    f"Use {metadata.expression}. Grain: {metadata.grain}."
                )

        for term, metadata in self.ambiguous_terms.items():
            if self._contains_term(lowered_query, term):
                guidance.append(f"AMBIGUOUS TERM {term}: {metadata.clarification}")

        return (
            "\n".join(dict.fromkeys(guidance))
            or "No specialized domain metadata constraints matched."
        )

    def relation_search_description(
        self,
        relation_name: str,
        relation_description: str,
    ) -> str:
        """Build one enriched retrieval document for a table or view."""
        metadata = self.relations.get(relation_name)
        if metadata is None:
            return relation_description

        parts = [metadata.description, f"Business domain: {metadata.domain}."]
        if metadata.aliases:
            parts.append(f"Common names: {', '.join(metadata.aliases)}.")
        if metadata.columns:
            column_descriptions = "; ".join(
                f"{column_name}: {column.description}"
                for column_name, column in sorted(metadata.columns.items())
            )
            parts.append(f"Curated columns: {column_descriptions}.")
        relationship_descriptions = [
            relationship.description
            for relationship in self.relationships.values()
            if relation_name in {relationship.source_relation, relationship.target_relation}
        ]
        if relationship_descriptions:
            parts.append("Relationships: " + "; ".join(relationship_descriptions) + ".")
        metric_descriptions = [
            metric.description
            for metric in self.metrics.values()
            if any(
                reference.rsplit(".", 1)[0] == relation_name
                for reference in metric.column_references
            )
        ]
        if metric_descriptions:
            parts.append("Metrics: " + "; ".join(metric_descriptions) + ".")
        return " ".join(parts)

    def enrich_retriever_catalog(self, schema_catalog: SchemaCatalog) -> dict[str, dict[str, Any]]:
        """Project a schema catalog into legacy retriever records with semantic enrichment."""
        retriever_catalog = schema_catalog.to_retriever_catalog()
        for relation_name, record in retriever_catalog.items():
            record["description"] = self.relation_search_description(
                relation_name,
                str(record["description"]),
            )
            relation_semantics = self.relations.get(relation_name)
            if relation_semantics is not None:
                record["semantic_metadata"] = relation_semantics.model_dump(mode="json")
        return retriever_catalog

    def enrich_routine_catalog(self, schema_catalog: SchemaCatalog) -> dict[str, dict[str, Any]]:
        """Return searchable descriptions for approved read-only routines."""
        catalog: dict[str, dict[str, Any]] = {}
        for routine in schema_catalog.routines:
            semantics = self.routines.get(routine.signature)
            if routine.routine_type is not RoutineKind.FUNCTION or not routine.read_only_approved:
                continue
            if semantics is None:
                continue
            parts = [semantics.description]
            if semantics.aliases:
                parts.append(f"Common names: {', '.join(semantics.aliases)}.")
            catalog[routine.signature] = {
                "schema": routine.schema_name,
                "name": routine.name,
                "signature": routine.signature,
                "result_type": routine.result_type,
                "description": " ".join(parts),
                "semantic_metadata": semantics.model_dump(mode="json"),
            }
        return catalog

    @staticmethod
    def _index_relationships(
        relationships: list[RelationshipMetadata],
    ) -> dict[tuple[str, str], RelationshipMetadata]:
        return {
            (relationship.source_relation, relationship.constraint_name): relationship
            for relationship in relationships
        }

    @staticmethod
    def _relationship_matches(
        metadata: SemanticRelationshipMetadata,
        relationship: RelationshipMetadata,
    ) -> bool:
        return (
            metadata.source_relation == relationship.source_relation
            and metadata.target_relation == relationship.target_relation
            and list(metadata.source_columns) == relationship.source_columns
            and list(metadata.target_columns) == relationship.target_columns
        )

    def _is_connected_join_path(self, metadata: SemanticJoinPathMetadata) -> bool:
        endpoints = {
            relation
            for relationship_id in metadata.relationships
            for relation in (
                self.relationships[relationship_id].source_relation,
                self.relationships[relationship_id].target_relation,
            )
        }
        if not endpoints:
            return False
        connected = {next(iter(endpoints))}
        changed = True
        while changed:
            changed = False
            for relationship_id in metadata.relationships:
                relationship = self.relationships[relationship_id]
                if (
                    relationship.source_relation in connected
                    or relationship.target_relation in connected
                ):
                    previous_size = len(connected)
                    connected.update((relationship.source_relation, relationship.target_relation))
                    changed = changed or len(connected) != previous_size
        return connected == endpoints

    @staticmethod
    def _column_reference_parts(reference: str) -> tuple[str, str] | None:
        parts = reference.rsplit(".", 1)
        if len(parts) != 2 or "." not in parts[0] or not parts[0] or not parts[1]:
            return None
        return parts[0], parts[1]

    @classmethod
    def _validate_column_references(
        cls,
        references: tuple[str, ...],
        physical_columns: dict[str, set[str]],
        subject: str,
        errors: list[str],
    ) -> None:
        for reference in references:
            parts = cls._column_reference_parts(reference)
            if parts is None:
                errors.append(f"{subject} has malformed column reference: {reference}")
                continue
            relation_name, column_name = parts
            if relation_name not in physical_columns:
                errors.append(f"{subject} references unknown relation: {relation_name}")
            elif column_name not in physical_columns[relation_name]:
                errors.append(f"{subject} references unknown column: {reference}")

    @classmethod
    def _validate_object_references(
        cls,
        references: tuple[str, ...],
        relation_names: set[str],
        physical_columns: dict[str, set[str]],
        subject: str,
        errors: list[str],
    ) -> None:
        for reference in references:
            if reference in relation_names:
                continue
            cls._validate_column_references((reference,), physical_columns, subject, errors)

    @staticmethod
    def _contains_term(query: str, term: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", query) is not None


def load_semantic_catalog(path: str | Path | None = None) -> SemanticCatalog:
    """Load and parse a versioned semantic metadata catalog."""
    try:
        if path is None:
            resource = files("semantic_layer").joinpath(DEFAULT_CATALOG_FILENAME)
            raw_document = resource.read_text(encoding="utf-8")
        else:
            raw_document = Path(path).read_text(encoding="utf-8")
        return SemanticCatalog.model_validate_json(raw_document)
    except (OSError, ValueError) as exc:
        raise SemanticMetadataError(f"Failed to load semantic metadata: {exc}") from exc


@lru_cache(maxsize=1)
def get_default_semantic_catalog() -> SemanticCatalog:
    """Return the package's cached AdventureWorks semantic catalog."""
    return load_semantic_catalog()
