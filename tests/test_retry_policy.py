import unittest

from retry_policy import (
    ModelGenerationError,
    QueryAmbiguityError,
    QueryFailureKind,
    QueryRetryPolicy,
    RetryAction,
    RetryStage,
    SchemaValidationGenerationError,
)


class QueryRetryPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = QueryRetryPolicy()

    def test_default_retrieval_attempts_match_characterized_limits(self) -> None:
        self.assertEqual(self.policy.initial_top_k(5), 8)
        self.assertEqual(self.policy.expanded_top_k(8), 15)
        self.assertEqual(self.policy.generation_attempt_limit, 2)
        self.assertEqual(self.policy.schema_repair_attempt_limit, 3)
        self.assertEqual(self.policy.correction_attempt_limit, 1)

    def test_input_rejection_is_never_retried(self) -> None:
        decision = self.policy.decide(
            QueryFailureKind.INPUT_REJECTION,
            stage=RetryStage.INPUT,
        )

        self.assertEqual(decision.action, RetryAction.REJECT)
        self.assertFalse(decision.is_retryable)

    def test_ambiguity_error_preserves_safe_clarification_text(self) -> None:
        error = QueryAmbiguityError("Choose sold units or inventory quantity.")

        self.assertEqual(str(error), "Choose sold units or inventory quantity.")
        self.assertEqual(error.clarification, "Choose sold units or inventory quantity.")

    def test_ambiguity_requires_one_clarification(self) -> None:
        decision = self.policy.decide(
            QueryFailureKind.AMBIGUITY,
            stage=RetryStage.RETRIEVAL,
        )

        self.assertEqual(decision.action, RetryAction.CLARIFY)
        self.assertFalse(decision.is_retryable)

    def test_retrieval_insufficiency_abstains_without_generation(self) -> None:
        decision = self.policy.decide(
            QueryFailureKind.RETRIEVAL_INSUFFICIENCY,
            stage=RetryStage.RETRIEVAL,
        )

        self.assertEqual(decision.action, RetryAction.ABSTAIN)
        self.assertFalse(decision.is_retryable)

    def test_terminal_exhaustion_is_already_terminal(self) -> None:
        decision = self.policy.decide(
            QueryFailureKind.TERMINAL_EXHAUSTION,
            stage=RetryStage.GENERATION,
        )

        self.assertEqual(decision.action, RetryAction.TERMINATE)
        self.assertEqual(
            decision.terminal_failure,
            QueryFailureKind.TERMINAL_EXHAUSTION,
        )

    def test_schema_and_model_failures_get_one_broader_generation_attempt(self) -> None:
        for failure in (
            QueryFailureKind.SCHEMA_VALIDATION,
            QueryFailureKind.MODEL_FAILURE,
        ):
            with self.subTest(failure=failure):
                first = self.policy.decide(
                    failure,
                    stage=RetryStage.GENERATION,
                    generation_attempts=1,
                )
                terminal = self.policy.decide(
                    failure,
                    stage=RetryStage.GENERATION,
                    generation_attempts=2,
                )

                self.assertEqual(first.action, RetryAction.RETRY_WITH_BROADER_RETRIEVAL)
                self.assertTrue(first.is_retryable)
                self.assertEqual(terminal.action, RetryAction.TERMINATE)
                self.assertEqual(
                    terminal.terminal_failure,
                    QueryFailureKind.TERMINAL_EXHAUSTION,
                )

    def test_sql_execution_failure_gets_one_correction_attempt(self) -> None:
        first = self.policy.decide(
            QueryFailureKind.SQL_EXECUTION,
            stage=RetryStage.EXECUTION,
            correction_attempts=0,
        )
        terminal = self.policy.decide(
            QueryFailureKind.SQL_EXECUTION,
            stage=RetryStage.EXECUTION,
            correction_attempts=1,
        )

        self.assertEqual(first.action, RetryAction.RETRY_CORRECTED_SQL)
        self.assertEqual(terminal.action, RetryAction.TERMINATE)
        self.assertEqual(terminal.terminal_failure, QueryFailureKind.TERMINAL_EXHAUSTION)

    def test_correction_stage_does_not_reopen_retrieval_or_correction(self) -> None:
        for failure in (
            QueryFailureKind.SCHEMA_VALIDATION,
            QueryFailureKind.MODEL_FAILURE,
            QueryFailureKind.SQL_EXECUTION,
        ):
            with self.subTest(failure=failure):
                decision = self.policy.decide(
                    failure,
                    stage=RetryStage.CORRECTION,
                    generation_attempts=1,
                    correction_attempts=1,
                )

                self.assertEqual(decision.action, RetryAction.TERMINATE)
                self.assertEqual(
                    decision.terminal_failure,
                    QueryFailureKind.TERMINAL_EXHAUSTION,
                )

    def test_generation_errors_are_classified_without_changing_runtime_error_compatibility(
        self,
    ) -> None:
        self.assertIsInstance(SchemaValidationGenerationError("invalid"), RuntimeError)
        self.assertIsInstance(ModelGenerationError("offline"), RuntimeError)
        self.assertEqual(
            self.policy.classify_generation_error(SchemaValidationGenerationError("invalid")),
            QueryFailureKind.SCHEMA_VALIDATION,
        )
        self.assertEqual(
            self.policy.classify_generation_error(ModelGenerationError("offline")),
            QueryFailureKind.MODEL_FAILURE,
        )
        self.assertEqual(
            self.policy.classify_generation_error(RuntimeError("legacy model error")),
            QueryFailureKind.MODEL_FAILURE,
        )

    def test_schema_sufficiency_uses_configured_floor(self) -> None:
        self.assertFalse(self.policy.has_sufficient_schema(0))
        self.assertTrue(self.policy.has_sufficient_schema(1))

    def test_rejects_invalid_attempt_budgets(self) -> None:
        invalid_settings = (
            {"generation_attempt_limit": 0},
            {"schema_repair_attempt_limit": 0},
            {"correction_attempt_limit": 0},
            {"initial_top_k_floor": 0},
            {"expanded_top_k_floor": 7},
            {"expansion_increment": 0},
            {"minimum_schema_candidates": 0},
        )

        for settings in invalid_settings:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                QueryRetryPolicy(**settings)


if __name__ == "__main__":
    unittest.main()
