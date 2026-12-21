import unittest
import uuid

from pydantic import ValidationError

from config import API_MAX_HISTORY_TURNS
from models import (
    ChatTurn,
    ColumnMetadata,
    DatabaseQueryPage,
    GeneratedSql,
    QueryPayload,
    QueryRoute,
    RelationKind,
    RelationMetadata,
    RelationshipMetadata,
    SchemaCatalog,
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

    def test_query_payload_retains_only_recent_history_turns(self) -> None:
        history = [
            {"role": "user", "content": str(index)} for index in range(API_MAX_HISTORY_TURNS + 3)
        ]

        payload = QueryPayload(prompt="List recent orders", history=history)

        self.assertEqual(len(payload.history or []), API_MAX_HISTORY_TURNS)
        self.assertEqual((payload.history or [])[0]["content"], "3")
        self.assertEqual((payload.history or [])[-1]["content"], str(len(history) - 1))

    def test_query_payload_rejects_extreme_unbounded_history(self) -> None:
        with self.assertRaises(ValidationError):
            QueryPayload(
                prompt="List recent orders",
                history=[{"role": "user", "content": str(index)} for index in range(101)],
            )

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


class DatabaseQueryPageTests(unittest.TestCase):
    def test_tracks_total_count_separately_from_bounded_rows(self) -> None:
        page = DatabaseQueryPage(
            columns=["id"],
            rows=[(index,) for index in range(25)],
            total_records=250,
            offset=0,
            limit=25,
        )

        self.assertEqual(page.returned_records, 25)
        self.assertEqual(page.total_records, 250)
        self.assertTrue(page.has_more)

    def test_last_page_reports_no_more_rows(self) -> None:
        page = DatabaseQueryPage(
            columns=["id"],
            rows=[(249,)],
            total_records=250,
            offset=249,
            limit=25,
        )

        self.assertFalse(page.has_more)


class SchemaCatalogModelTests(unittest.TestCase):
    def setUp(self) -> None:
        person_id = ColumnMetadata(
            name="businessentityid",
            ordinal_position=1,
            data_type="integer",
            udt_name="int4",
            is_nullable=False,
            is_primary_key=True,
        )
        customer_person_id = ColumnMetadata(
            name="personid",
            ordinal_position=1,
            data_type="integer",
            udt_name="int4",
            is_nullable=False,
        )
        self.person = RelationMetadata(
            schema_name="person",
            table_name="person",
            object_type=RelationKind.TABLE,
            columns=[person_id],
            primary_key=["businessentityid"],
            description="People represented as business entities.",
        )
        self.customer = RelationMetadata(
            schema_name="sales",
            table_name="customer",
            object_type=RelationKind.TABLE,
            columns=[customer_person_id],
            description="Sales customers.",
        )
        self.relationship = RelationshipMetadata(
            source_relation="sales.customer",
            target_relation="person.person",
            source_columns=["personid"],
            target_columns=["businessentityid"],
            constraint_name="customer_personid_fkey",
        )

    def test_catalog_projects_legacy_retriever_fields_with_rich_metadata(self) -> None:
        catalog = SchemaCatalog(
            relations={
                "person.person": self.person,
                "sales.customer": self.customer,
            },
            relationships=[self.relationship],
        )

        document = catalog.to_retriever_catalog()["sales.customer"]

        self.assertEqual(document["schema"], "sales")
        self.assertEqual(document["table_name"], "customer")
        self.assertEqual(document["columns"], ["personid (integer)"])
        self.assertEqual(document["description"], "Sales customers.")
        self.assertEqual(document["column_metadata"][0]["name"], "personid")
        self.assertEqual(document["relationships"][0]["target_relation"], "person.person")

    def test_catalog_rejects_missing_relationship_endpoint(self) -> None:
        with self.assertRaisesRegex(ValidationError, "endpoint not present"):
            SchemaCatalog(
                relations={"person.person": self.person},
                relationships=[self.relationship],
            )

    def test_catalog_rejects_unknown_relationship_columns(self) -> None:
        relationship = self.relationship.model_copy(update={"source_columns": ["customerid"]})

        with self.assertRaisesRegex(ValidationError, "unknown columns"):
            SchemaCatalog(
                relations={
                    "person.person": self.person,
                    "sales.customer": self.customer,
                },
                relationships=[relationship],
            )

    def test_catalog_rejects_relation_key_that_does_not_match_object(self) -> None:
        with self.assertRaisesRegex(ValidationError, "does not match"):
            SchemaCatalog(relations={"sales.customer": self.person})


if __name__ == "__main__":
    unittest.main()
