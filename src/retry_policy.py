"""Explicit retry budgets and failure classification for analytics queries."""

from dataclasses import dataclass
from enum import StrEnum


class QueryFailureKind(StrEnum):
    """Actionable failure classes in the Text-to-SQL pipeline."""

    INPUT_REJECTION = "input_rejection"
    AMBIGUITY = "ambiguity"
    RETRIEVAL_INSUFFICIENCY = "retrieval_insufficiency"
    SCHEMA_VALIDATION = "schema_validation"
    MODEL_FAILURE = "model_failure"
    SQL_EXECUTION = "sql_execution"
    TERMINAL_EXHAUSTION = "terminal_exhaustion"


class RetryStage(StrEnum):
    """Pipeline stage at which a retry decision is requested."""

    INPUT = "input"
    RETRIEVAL = "retrieval"
    GENERATION = "generation"
    CORRECTION = "correction"
    EXECUTION = "execution"


class RetryAction(StrEnum):
    """Bounded next action allowed after a classified failure."""

    REJECT = "reject"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"
    RETRY_WITH_BROADER_RETRIEVAL = "retry_with_broader_retrieval"
    RETRY_CORRECTED_SQL = "retry_corrected_sql"
    TERMINATE = "terminate"


@dataclass(frozen=True)
class RetryDecision:
    """One deterministic decision derived from a failure and consumed attempt count."""

    source_failure: QueryFailureKind
    action: RetryAction
    terminal_failure: QueryFailureKind | None = None

    @property
    def is_retryable(self) -> bool:
        """Return whether the caller may perform one bounded retry."""
        return self.action in {
            RetryAction.RETRY_WITH_BROADER_RETRIEVAL,
            RetryAction.RETRY_CORRECTED_SQL,
        }


class QueryAmbiguityError(ValueError):
    """Raised when a query requires clarification before schema retrieval or generation."""

    def __init__(self, clarification: str) -> None:
        super().__init__(clarification)
        self.clarification = clarification


class SqlGenerationError(RuntimeError):
    """Base class for classified SQL generation failures."""

    failure_kind = QueryFailureKind.MODEL_FAILURE


class SchemaValidationGenerationError(SqlGenerationError):
    """Raised after generated SQL remains schema- or semantics-invalid."""

    failure_kind = QueryFailureKind.SCHEMA_VALIDATION


class ModelGenerationError(SqlGenerationError):
    """Raised when the model client cannot produce a usable SQL response."""

    failure_kind = QueryFailureKind.MODEL_FAILURE


@dataclass(frozen=True)
class QueryRetryPolicy:
    """Bound generation and correction attempts without encoding response details."""

    generation_attempt_limit: int = 2
    schema_repair_attempt_limit: int = 3
    correction_attempt_limit: int = 1
    initial_top_k_floor: int = 8
    expanded_top_k_floor: int = 15
    expansion_increment: int = 7
    minimum_schema_candidates: int = 1

    def __post_init__(self) -> None:
        if self.generation_attempt_limit < 1:
            raise ValueError("generation attempt limit must be positive")
        if self.schema_repair_attempt_limit < 1:
            raise ValueError("schema repair attempt limit must be positive")
        if self.correction_attempt_limit < 1:
            raise ValueError("correction attempt limit must be positive")
        if self.initial_top_k_floor < 1 or self.minimum_schema_candidates < 1:
            raise ValueError("schema candidate and retrieval limits must be positive")
        if self.expansion_increment < 1:
            raise ValueError("retrieval expansion increment must be positive")
        if self.expanded_top_k_floor < self.initial_top_k_floor:
            raise ValueError("expanded retrieval floor cannot be below the initial floor")

    def initial_top_k(self, configured_top_k: int) -> int:
        """Return the initial schema candidate count for one request."""
        return max(configured_top_k, self.initial_top_k_floor)

    def expanded_top_k(self, initial_top_k: int) -> int:
        """Return the single broader candidate count after generation failure."""
        return max(initial_top_k + self.expansion_increment, self.expanded_top_k_floor)

    def has_sufficient_schema(self, candidate_count: int) -> bool:
        """Return whether generation may proceed with the retrieved candidate set."""
        return candidate_count >= self.minimum_schema_candidates

    def classify_generation_error(self, error: RuntimeError) -> QueryFailureKind:
        """Classify typed provider failures and legacy errors conservatively."""
        if isinstance(error, SqlGenerationError):
            return error.failure_kind
        return QueryFailureKind.MODEL_FAILURE

    def decide(
        self,
        failure: QueryFailureKind,
        *,
        stage: RetryStage,
        generation_attempts: int = 0,
        correction_attempts: int = 0,
    ) -> RetryDecision:
        """Return the one allowed action for a classified failure and stage."""
        if failure is QueryFailureKind.INPUT_REJECTION:
            return RetryDecision(failure, RetryAction.REJECT)
        if failure is QueryFailureKind.AMBIGUITY:
            return RetryDecision(failure, RetryAction.CLARIFY)
        if failure is QueryFailureKind.RETRIEVAL_INSUFFICIENCY:
            return RetryDecision(failure, RetryAction.ABSTAIN)
        if failure is QueryFailureKind.TERMINAL_EXHAUSTION:
            return RetryDecision(
                failure,
                RetryAction.TERMINATE,
                terminal_failure=QueryFailureKind.TERMINAL_EXHAUSTION,
            )
        if (
            failure
            in {
                QueryFailureKind.SCHEMA_VALIDATION,
                QueryFailureKind.MODEL_FAILURE,
            }
            and stage is RetryStage.GENERATION
        ):
            if generation_attempts < self.generation_attempt_limit:
                return RetryDecision(failure, RetryAction.RETRY_WITH_BROADER_RETRIEVAL)
            return RetryDecision(
                failure,
                RetryAction.TERMINATE,
                terminal_failure=QueryFailureKind.TERMINAL_EXHAUSTION,
            )
        if failure is QueryFailureKind.SQL_EXECUTION and stage is RetryStage.EXECUTION:
            if correction_attempts < self.correction_attempt_limit:
                return RetryDecision(failure, RetryAction.RETRY_CORRECTED_SQL)
            return RetryDecision(
                failure,
                RetryAction.TERMINATE,
                terminal_failure=QueryFailureKind.TERMINAL_EXHAUSTION,
            )
        return RetryDecision(
            failure,
            RetryAction.TERMINATE,
            terminal_failure=QueryFailureKind.TERMINAL_EXHAUSTION,
        )


DEFAULT_QUERY_RETRY_POLICY = QueryRetryPolicy()
