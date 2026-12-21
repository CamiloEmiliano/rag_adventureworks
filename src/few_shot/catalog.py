"""Versioned question-to-SQL examples with schema and holdout validation."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from enum import StrEnum
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from psycopg2 import sql as psycopg2_sql
from pydantic import BaseModel, ConfigDict, Field, model_validator

from models import SchemaCatalog
from semantic_layer import SemanticCatalog

DEFAULT_EXAMPLES_FILENAME = "adventureworks_v1.json"
DEFAULT_HOLDOUT_FILENAME = "evaluation_holdout_v1.json"
QUALIFIED_RELATION_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b",
    re.IGNORECASE,
)


class FewShotMetadataError(ValueError):
    """Raised when a few-shot catalog is malformed or cannot be validated."""


class FewShotCategory(StrEnum):
    """Reusable Text-to-SQL capabilities represented by curated examples."""

    SIMPLE_FILTER = "simple_filter"
    JOIN = "join"
    AGGREGATION = "aggregation"
    DATE_WINDOW = "date_window"
    RANKING = "ranking"
    CONVERSATIONAL_FOLLOW_UP = "conversational_follow_up"
    EDGE_CASE = "edge_case"


class ExampleConversationTurn(BaseModel):
    """One user or assistant turn that precedes a conversational example."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class FewShotExample(BaseModel):
    """One curated natural-language question and trusted PostgreSQL answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
    categories: tuple[FewShotCategory, ...] = Field(min_length=1)
    question: str = Field(min_length=5)
    standalone_question: str | None = None
    conversation_history: tuple[ExampleConversationTurn, ...] = ()
    sql: str = Field(min_length=10)
    description: str = Field(min_length=1)
    tags: tuple[str, ...] = ()
    required_relations: tuple[str, ...] = Field(min_length=1)
    required_relationships: tuple[str, ...] = ()
    required_join_paths: tuple[str, ...] = ()
    expected_output_columns: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_conversation_contract(self) -> "FewShotExample":
        is_follow_up = FewShotCategory.CONVERSATIONAL_FOLLOW_UP in self.categories
        if is_follow_up and (not self.conversation_history or not self.standalone_question):
            raise ValueError("conversational examples require history and a standalone question")
        if not is_follow_up and self.conversation_history and not self.standalone_question:
            raise ValueError("history-bearing examples require a standalone question")
        return self


class FewShotValidationReport(BaseModel):
    """Summary of successful static few-shot catalog validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    example_count: int = Field(ge=0)
    category_counts: dict[FewShotCategory, int]
    referenced_relations: tuple[str, ...] = ()
    holdout_question_count: int = Field(ge=0)


class FewShotExplainReport(BaseModel):
    """Summary of successful PostgreSQL EXPLAIN validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    explained_examples: tuple[str, ...] = ()


class EvaluationHoldoutManifest(BaseModel):
    """Reserved questions that curated examples must never duplicate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    questions: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def reject_duplicate_questions(self) -> "EvaluationHoldoutManifest":
        normalized = [normalize_question_text(question) for question in self.questions]
        duplicates = [question for question, count in Counter(normalized).items() if count > 1]
        if duplicates:
            raise ValueError("evaluation holdout contains duplicate questions")
        return self


class FewShotCatalog(BaseModel):
    """A versioned set of reusable question-to-SQL examples."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: str = Field(min_length=1)
    examples: tuple[FewShotExample, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def reject_duplicate_examples(self) -> "FewShotCatalog":
        ids = [example.id for example in self.examples]
        questions = [normalize_question_text(example.question) for example in self.examples]
        questions.extend(
            normalize_question_text(example.standalone_question)
            for example in self.examples
            if example.standalone_question
        )
        duplicate_ids = [identifier for identifier, count in Counter(ids).items() if count > 1]
        duplicate_questions = [
            question for question, count in Counter(questions).items() if count > 1
        ]
        if duplicate_ids or duplicate_questions:
            raise ValueError("few-shot catalog contains duplicate ids or questions")
        return self

    def validate_against(
        self,
        schema_catalog: SchemaCatalog,
        *,
        semantic_catalog: SemanticCatalog | None = None,
        holdout_questions: Iterable[str] = (),
        require_all_categories: bool = True,
    ) -> FewShotValidationReport:
        """Validate every example against physical schema and optional semantic metadata."""
        from database import validate_sql_query
        from generator import validate_sql_references, validate_sql_semantics

        errors: list[str] = []
        all_relations = set(schema_catalog.relations)
        full_catalog_tables = list(schema_catalog.to_retriever_catalog().values())
        known_relationship_names = {
            relationship.constraint_name for relationship in schema_catalog.relationships
        }
        semantic_join_paths = (
            set(semantic_catalog.join_paths) if semantic_catalog is not None else set()
        )
        semantic_relationships = (
            {
                relationship.constraint_name
                for relationship in semantic_catalog.relationships.values()
            }
            if semantic_catalog is not None
            else set()
        )
        holdout_signatures = {normalize_question_text(question) for question in holdout_questions}

        category_counts: Counter[FewShotCategory] = Counter()
        referenced_relations: set[str] = set()
        for example in self.examples:
            for category in example.categories:
                category_counts[category] += 1

            example_questions = [example.question]
            if example.standalone_question:
                example_questions.append(example.standalone_question)
            duplicated_holdout = any(
                normalize_question_text(question) in holdout_signatures
                for question in example_questions
            )
            if duplicated_holdout:
                errors.append(f"example {example.id} duplicates an evaluation holdout question")

            missing_relations = set(example.required_relations) - all_relations
            if missing_relations:
                errors.append(
                    f"example {example.id} references unknown relations: "
                    + ", ".join(sorted(missing_relations))
                )

            normalized_sql = example.sql.lower()
            declared_but_unused = [
                relation
                for relation in example.required_relations
                if relation.lower() not in normalized_sql
            ]
            if declared_but_unused:
                errors.append(
                    f"example {example.id} declares relations absent from SQL: "
                    + ", ".join(sorted(declared_but_unused))
                )
            used_relations = {
                f"{match.group(1).lower()}.{match.group(2).lower()}"
                for match in QUALIFIED_RELATION_PATTERN.finditer(example.sql)
            }
            used_relations.intersection_update(all_relations)
            used_but_undeclared = used_relations - set(example.required_relations)
            if used_but_undeclared:
                errors.append(
                    f"example {example.id} uses relations missing from metadata: "
                    + ", ".join(sorted(used_but_undeclared))
                )

            missing_relationships = set(example.required_relationships) - known_relationship_names
            if missing_relationships:
                errors.append(
                    f"example {example.id} references unknown relationships: "
                    + ", ".join(sorted(missing_relationships))
                )
            if semantic_catalog is not None:
                missing_semantic_relationships = (
                    set(example.required_relationships) - semantic_relationships
                )
                if missing_semantic_relationships:
                    errors.append(
                        f"example {example.id} references unmodeled semantic relationships: "
                        + ", ".join(sorted(missing_semantic_relationships))
                    )

            missing_join_paths = set(example.required_join_paths) - semantic_join_paths
            if example.required_join_paths and semantic_catalog is None:
                errors.append(
                    f"example {example.id} requires semantic join paths without a semantic catalog"
                )
            elif missing_join_paths:
                errors.append(
                    f"example {example.id} references unknown join paths: "
                    + ", ".join(sorted(missing_join_paths))
                )
            if semantic_catalog is not None and example.required_join_paths:
                allowed_join_constraints: set[str] = set()
                for join_path_name in example.required_join_paths:
                    join_path = semantic_catalog.join_paths.get(join_path_name)
                    if join_path is None:
                        continue
                    for relationship_id in join_path.relationships:
                        relationship = semantic_catalog.relationships.get(relationship_id)
                        if relationship is not None:
                            allowed_join_constraints.add(relationship.constraint_name)
                relationships_outside_paths = (
                    set(example.required_relationships) - allowed_join_constraints
                )
                if relationships_outside_paths:
                    errors.append(
                        f"example {example.id} uses relationships outside selected join paths: "
                        + ", ".join(sorted(relationships_outside_paths))
                    )

            try:
                validated_sql = validate_sql_query(example.sql)
                validate_sql_references(validated_sql, [], full_catalog_tables)
                validate_sql_semantics(
                    example.standalone_question or example.question,
                    validated_sql,
                )
            except ValueError as exc:
                errors.append(f"example {example.id} has invalid SQL: {exc}")

            referenced_relations.update(example.required_relations)

        if require_all_categories:
            missing_categories = set(FewShotCategory) - set(category_counts)
            if missing_categories:
                errors.append(
                    "few-shot catalog is missing categories: "
                    + ", ".join(sorted(category.value for category in missing_categories))
                )

        if errors:
            raise FewShotMetadataError("; ".join(errors))

        return FewShotValidationReport(
            version=self.version,
            example_count=len(self.examples),
            category_counts=dict(category_counts),
            referenced_relations=tuple(sorted(referenced_relations)),
            holdout_question_count=len(holdout_signatures),
        )

    def explain_against_database(
        self,
        connection: Any | None = None,
        *,
        statement_timeout_ms: int | None = None,
    ) -> FewShotExplainReport:
        """Run EXPLAIN for every trusted read-only example in one read-only transaction."""
        from config import DB_QUERY_TIMEOUT_MS
        from database import get_db_connection, release_db_connection, validate_sql_query

        owns_connection = connection is None
        active_connection = connection or get_db_connection()
        cursor = None
        explained_ids: list[str] = []
        try:
            active_connection.set_session(readonly=True, autocommit=False)
            cursor = active_connection.cursor()
            timeout = (
                int(DB_QUERY_TIMEOUT_MS) if statement_timeout_ms is None else statement_timeout_ms
            )
            if timeout <= 0:
                raise FewShotMetadataError("statement timeout must be positive")
            for example in self.examples:
                validated_sql = validate_sql_query(example.sql)
                cursor.execute("SET LOCAL statement_timeout = %s", (timeout,))
                cursor.execute(
                    psycopg2_sql.SQL("EXPLAIN (FORMAT JSON) {}").format(
                        psycopg2_sql.SQL(validated_sql)
                    )
                )
                if not cursor.fetchone():
                    raise FewShotMetadataError(
                        f"PostgreSQL produced no EXPLAIN plan for example {example.id}"
                    )
                explained_ids.append(example.id)
            return FewShotExplainReport(
                version=self.version,
                explained_examples=tuple(explained_ids),
            )
        except FewShotMetadataError:
            raise
        except Exception as exc:
            raise FewShotMetadataError("PostgreSQL could not explain the few-shot catalog") from exc
        finally:
            try:
                active_connection.rollback()
            finally:
                try:
                    if cursor is not None:
                        cursor.close()
                finally:
                    if owns_connection:
                        release_db_connection(active_connection)


def normalize_question_text(question: str) -> str:
    """Normalize a question into a stable duplicate-detection signature."""
    normalized = unicodedata.normalize("NFKC", question).casefold()
    return " ".join(re.findall(r"[a-z0-9]+", normalized))


def _load_resource(filename: str) -> str:
    resource = files("few_shot").joinpath(filename)
    return resource.read_text(encoding="utf-8")


def load_few_shot_catalog(path: str | Path | None = None) -> FewShotCatalog:
    """Load and parse a versioned few-shot catalog."""
    try:
        raw_document = (
            _load_resource(DEFAULT_EXAMPLES_FILENAME)
            if path is None
            else Path(path).read_text(encoding="utf-8")
        )
        return FewShotCatalog.model_validate_json(raw_document)
    except (OSError, ValueError) as exc:
        raise FewShotMetadataError(f"Failed to load few-shot metadata: {exc}") from exc


def load_evaluation_holdout(path: str | Path | None = None) -> EvaluationHoldoutManifest:
    """Load the reserved evaluation question manifest used for leakage checks."""
    try:
        raw_document = (
            _load_resource(DEFAULT_HOLDOUT_FILENAME)
            if path is None
            else Path(path).read_text(encoding="utf-8")
        )
        return EvaluationHoldoutManifest.model_validate_json(raw_document)
    except (OSError, ValueError) as exc:
        raise FewShotMetadataError(f"Failed to load evaluation holdout: {exc}") from exc


@lru_cache(maxsize=1)
def get_default_few_shot_catalog() -> FewShotCatalog:
    """Return the package's cached AdventureWorks few-shot catalog."""
    return load_few_shot_catalog()


@lru_cache(maxsize=1)
def get_default_evaluation_holdout() -> EvaluationHoldoutManifest:
    """Return the package's cached evaluation holdout guard manifest."""
    return load_evaluation_holdout()
