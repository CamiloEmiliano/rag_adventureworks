import unittest
import uuid

from pydantic import ValidationError

from models import (
    ChatTurn,
    GeneratedSql,
    QueryPayload,
    QueryRoute,
    SqlExecutionResult,
    SqlValidationOutcome,
    StandardResponse,
)


class PublicApiContractTests(unittest.TestCase):
    def test_query_payload_preserves_existing_serialization_shape(self) -> None:
        payload = QueryPayload(
            prompt="List recent orders",
            session_id="session-123",
            history=[{"role": "user", "content": "Hello"}],
        )

        self.assertEqual(
            payload.model_dump(),
            {
                "prompt": "List recent orders",
                "session_id": "session-123",
                "history": [{"role": "user", "content": "Hello"}],
            },
        )

    def test_query_payload_preserves_default_session_and_history_behavior(self) -> None:
        payload = QueryPayload(prompt="List recent orders")

        self.assertEqual(payload.history, [])
        uuid.UUID(payload.session_id)

    def test_public_api_schema_preserves_required_fields_and_constraints(self) -> None:
        query_schema = QueryPayload.model_json_schema()
        response_schema = StandardResponse.model_json_schema()

        self.assertEqual(query_schema["required"], ["prompt"])
        self.assertEqual(query_schema["properties"]["prompt"]["minLength"], 5)
        self.assertEqual(query_schema["properties"]["prompt"]["maxLength"], 600)
        self.assertEqual(
            response_schema["required"],
            ["query_id", "session_id", "status", "route", "payload"],
        )


class DomainModelTests(unittest.TestCase):
    def test_typed_domain_models_normalize_pipeline_results(self) -> None:
        generated_sql = GeneratedSql(sql="SELECT 1", attempt=2, auto_corrected=True)
        validation = SqlValidationOutcome(valid=True)
        execution = SqlExecutionResult(columns=["result"], rows=[{"result": 1}], total_records=1)
        turn = ChatTurn(role="assistant", content="The query returned one row.")

        self.assertEqual(QueryRoute.ANALYTICS, "ANALYTICS")
        self.assertTrue(generated_sql.auto_corrected)
        self.assertEqual(validation.errors, [])
        self.assertEqual(execution.rows, [{"result": 1}])
        self.assertEqual(turn.role, "assistant")

    def test_generated_sql_rejects_invalid_attempt_number(self) -> None:
        with self.assertRaises(ValidationError):
            GeneratedSql(sql="SELECT 1", attempt=0)

    def test_execution_result_rejects_negative_total(self) -> None:
        with self.assertRaises(ValidationError):
            SqlExecutionResult(columns=[], rows=[], total_records=-1)


if __name__ == "__main__":
    unittest.main()
