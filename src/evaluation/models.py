"""Typed contracts and aggregate reports for Text-to-SQL evaluation."""

from enum import StrEnum
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class ExpectedOutcome(StrEnum):
    """Expected terminal behavior for one evaluation case."""

    EXECUTE = "execute"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"


class EvaluationConversationTurn(BaseModel):
    """One bounded history turn supplied to an evaluation case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class EvaluationCase(BaseModel):
    """One deterministic Text-to-SQL benchmark case with expected evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
    category: str = Field(default="general", min_length=1)
    question: str = Field(min_length=5)
    conversation_history: tuple[EvaluationConversationTurn, ...] = ()
    expected_outcome: ExpectedOutcome
    required_relations: tuple[str, ...] = ()
    required_bridge_relations: tuple[str, ...] = ()
    required_relationships: tuple[str, ...] = ()
    required_join_paths: tuple[str, ...] = ()
    expected_output_columns: tuple[str, ...] = Field(
        default=(),
        validation_alias=AliasChoices(
            "expected_output_columns",
            "required_output_columns",
        ),
    )
    required_sql_fragments: tuple[str, ...] = ()
    forbidden_sql_fragments: tuple[str, ...] = ()
    reference_sql: str | None = None
    clarification_terms: tuple[str, ...] = ()
    ordered_result: bool = False
    tags: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_outcome_contract(self) -> "EvaluationCase":
        if self.expected_outcome is ExpectedOutcome.EXECUTE:
            if not self.reference_sql:
                raise ValueError("execution cases require reference_sql")
            if not self.required_relations:
                raise ValueError("execution cases require required_relations")
            if not self.expected_output_columns:
                raise ValueError("execution cases require expected_output_columns")
        elif self.reference_sql is not None:
            raise ValueError("non-execution cases cannot define reference_sql")

        if self.expected_outcome is ExpectedOutcome.CLARIFY and not self.clarification_terms:
            raise ValueError("clarification cases require clarification_terms")
        if not set(self.required_bridge_relations).issubset(self.required_relations):
            raise ValueError("required_bridge_relations must be required_relations")
        return self


class EvaluationDataset(BaseModel):
    """Versioned benchmark corpus kept separate from few-shot examples."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    description: str = Field(min_length=1)
    cases: tuple[EvaluationCase, ...] = Field(min_length=30, max_length=50)


class EvaluationValidationReport(BaseModel):
    """Static dataset integrity summary produced without model execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    case_count: int = Field(ge=30, le=50)
    execution_case_count: int = Field(ge=0)
    clarification_case_count: int = Field(ge=0)
    abstention_case_count: int = Field(ge=0)
    holdout_case_count: int = Field(ge=0)
    referenced_relations: tuple[str, ...] = ()


class EvaluationCaseResult(BaseModel):
    """Machine-readable evidence and metrics for one benchmark case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    question: str
    expected_outcome: ExpectedOutcome
    actual_outcome: str
    outcome_correct: bool
    clarification_correct: bool | None = None
    abstention_correct: bool | None = None
    retrieval_recall_at_k: float | None = Field(default=None, ge=0, le=1)
    required_table_recall: float | None = Field(default=None, ge=0, le=1)
    bridge_table_recall: float | None = Field(default=None, ge=0, le=1)
    join_path_correctness: float | None = Field(default=None, ge=0, le=1)
    hallucinated_object_rate: float | None = Field(default=None, ge=0, le=1)
    valid_sql: bool | None = None
    sql_properties_correct: bool | None = None
    execution_success: bool | None = None
    correction_used: bool = False
    result_correct: bool | None = None
    latency_ms: float = Field(ge=0)
    first_retrieved_relations: tuple[str, ...] = ()
    retrieved_relations: tuple[str, ...] = ()
    generated_sql: str | None = None
    response_status: str | None = None
    error: str | None = None


class EvaluationSummary(BaseModel):
    """Aggregate Text-to-SQL quality and latency rates for one run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_count: int = Field(ge=0)
    retrieval_recall_at_k: float | None = Field(default=None, ge=0, le=1)
    required_table_recall: float | None = Field(default=None, ge=0, le=1)
    bridge_table_recall: float | None = Field(default=None, ge=0, le=1)
    join_path_correctness: float | None = Field(default=None, ge=0, le=1)
    hallucinated_object_rate: float | None = Field(default=None, ge=0, le=1)
    valid_sql_rate: float | None = Field(default=None, ge=0, le=1)
    execution_success_rate: float | None = Field(default=None, ge=0, le=1)
    correction_rate: float | None = Field(default=None, ge=0, le=1)
    outcome_correctness_rate: float | None = Field(default=None, ge=0, le=1)
    clarification_correctness_rate: float | None = Field(default=None, ge=0, le=1)
    abstention_correctness_rate: float | None = Field(default=None, ge=0, le=1)
    result_correctness_rate: float | None = Field(default=None, ge=0, le=1)
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None


class EvaluationReport(BaseModel):
    """Serializable baseline report containing summary and per-case evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_version: str
    generated_at: str
    mode: str = "live_local"
    top_k: int = Field(ge=1)
    summary: EvaluationSummary
    cases: tuple[EvaluationCaseResult, ...]
    notes: tuple[str, ...] = ()


__all__ = [
    "EvaluationCase",
    "EvaluationCaseResult",
    "EvaluationConversationTurn",
    "EvaluationDataset",
    "EvaluationReport",
    "EvaluationSummary",
    "EvaluationValidationReport",
    "ExpectedOutcome",
]
