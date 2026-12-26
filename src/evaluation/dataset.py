"""Evaluation corpus loading and static integrity validation."""

import re
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from evaluation.models import (
    EvaluationDataset,
    EvaluationValidationReport,
    ExpectedOutcome,
)
from few_shot import (
    EvaluationHoldoutManifest,
    FewShotCatalog,
    normalize_question_text,
)
from semantic_layer import SemanticCatalog
from sql_policy import validate_read_only_sql

DEFAULT_EVALUATION_FILENAME = "adventureworks_v1.json"
QUALIFIED_RELATION_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b",
    re.IGNORECASE,
)


class EvaluationDatasetError(ValueError):
    """Raised when the evaluation corpus violates benchmark integrity constraints."""


def load_evaluation_dataset(path: str | Path | None = None) -> EvaluationDataset:
    """Load and parse the package's versioned evaluation dataset."""
    try:
        raw_document = (
            files("evaluation").joinpath(DEFAULT_EVALUATION_FILENAME).read_text(encoding="utf-8")
            if path is None
            else Path(path).read_text(encoding="utf-8")
        )
        return EvaluationDataset.model_validate_json(raw_document)
    except (OSError, ValueError) as exc:
        raise EvaluationDatasetError(f"Failed to load evaluation dataset: {exc}") from exc


@lru_cache(maxsize=1)
def get_default_evaluation_dataset() -> EvaluationDataset:
    """Return the package's cached AdventureWorks evaluation dataset."""
    return load_evaluation_dataset()


def load_default_evaluation_dataset() -> EvaluationDataset:
    """Compatibility alias for loading the package's default dataset."""
    return get_default_evaluation_dataset()


def validate_evaluation_dataset(
    dataset: EvaluationDataset,
    *,
    semantic_catalog: SemanticCatalog,
    few_shot_catalog: FewShotCatalog,
    holdout: EvaluationHoldoutManifest,
) -> EvaluationValidationReport:
    """Validate corpus separation, semantic references, and static SQL properties."""
    errors: list[str] = []
    case_ids = [case.id for case in dataset.cases]
    duplicate_ids = {identifier for identifier in case_ids if case_ids.count(identifier) > 1}
    if duplicate_ids:
        errors.append("evaluation ids are not unique: " + ", ".join(sorted(duplicate_ids)))

    evaluation_questions = {
        normalize_question_text(case.question): case.id for case in dataset.cases
    }
    if len(evaluation_questions) != len(dataset.cases):
        errors.append("evaluation questions normalize to duplicate text")

    few_shot_questions = {
        normalize_question_text(example.question) for example in few_shot_catalog.examples
    }
    few_shot_questions.update(
        normalize_question_text(example.standalone_question)
        for example in few_shot_catalog.examples
        if example.standalone_question
    )
    collisions = set(evaluation_questions).intersection(few_shot_questions)
    if collisions:
        ids = ", ".join(sorted(evaluation_questions[question] for question in collisions))
        errors.append("evaluation cases collide with few-shot questions: " + ids)

    holdout_questions = {normalize_question_text(question) for question in holdout.questions}
    missing_holdout = holdout_questions - set(evaluation_questions)
    if missing_holdout:
        errors.append("evaluation dataset does not include every holdout guard question")

    relation_names = set(semantic_catalog.relations)
    relationship_names = {
        metadata.constraint_name for metadata in semantic_catalog.relationships.values()
    }
    join_path_names = set(semantic_catalog.join_paths)
    referenced_relations: set[str] = set()
    execution_count = 0
    clarification_count = 0
    abstention_count = 0

    for case in dataset.cases:
        if case.expected_outcome is ExpectedOutcome.EXECUTE:
            execution_count += 1
        elif case.expected_outcome is ExpectedOutcome.CLARIFY:
            clarification_count += 1
        else:
            abstention_count += 1

        unknown_relations = set(case.required_relations) - relation_names
        unknown_bridges = set(case.required_bridge_relations) - relation_names
        unknown_relationships = set(case.required_relationships) - relationship_names
        unknown_join_paths = set(case.required_join_paths) - join_path_names
        if unknown_relations or unknown_bridges:
            errors.append(
                f"case {case.id} references unknown relations: "
                + ", ".join(sorted(unknown_relations | unknown_bridges))
            )
        if unknown_relationships:
            errors.append(
                f"case {case.id} references unknown relationships: "
                + ", ".join(sorted(unknown_relationships))
            )
        if unknown_join_paths:
            errors.append(
                f"case {case.id} references unknown join paths: "
                + ", ".join(sorted(unknown_join_paths))
            )

        if case.reference_sql is not None:
            try:
                validated_sql = validate_read_only_sql(case.reference_sql)
            except ValueError as exc:
                errors.append(f"case {case.id} has invalid reference SQL: {exc}")
                continue
            used_relations = {
                f"{match.group(1).lower()}.{match.group(2).lower()}"
                for match in QUALIFIED_RELATION_PATTERN.finditer(validated_sql)
            }
            used_relations.intersection_update(relation_names)
            undeclared = used_relations - set(case.required_relations)
            missing = set(case.required_relations) - used_relations
            if undeclared:
                errors.append(
                    f"case {case.id} uses relations absent from metadata: "
                    + ", ".join(sorted(undeclared))
                )
            if missing:
                errors.append(
                    f"case {case.id} declares relations absent from reference SQL: "
                    + ", ".join(sorted(missing))
                )
            for fragment in case.required_sql_fragments:
                if fragment.lower() not in validated_sql.lower():
                    errors.append(
                        f"case {case.id} reference SQL lacks required fragment: {fragment}"
                    )
            for fragment in case.forbidden_sql_fragments:
                if fragment.lower() in validated_sql.lower():
                    errors.append(
                        f"case {case.id} reference SQL contains forbidden fragment: {fragment}"
                    )

        referenced_relations.update(case.required_relations)

    if errors:
        raise EvaluationDatasetError("; ".join(errors))

    return EvaluationValidationReport(
        version=dataset.version,
        case_count=len(dataset.cases),
        execution_case_count=execution_count,
        clarification_case_count=clarification_count,
        abstention_case_count=abstention_count,
        holdout_case_count=len(holdout_questions),
        referenced_relations=tuple(sorted(referenced_relations)),
    )


__all__ = [
    "DEFAULT_EVALUATION_FILENAME",
    "EvaluationDatasetError",
    "get_default_evaluation_dataset",
    "load_default_evaluation_dataset",
    "load_evaluation_dataset",
    "validate_evaluation_dataset",
]
