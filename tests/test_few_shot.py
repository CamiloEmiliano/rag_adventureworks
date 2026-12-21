import copy
import unittest
from unittest.mock import Mock

from pydantic import ValidationError

from few_shot import (
    EvaluationHoldoutManifest,
    FewShotCatalog,
    FewShotCategory,
    FewShotMetadataError,
    get_default_evaluation_holdout,
    get_default_few_shot_catalog,
    normalize_question_text,
)
from models import (
    ColumnMetadata,
    RelationKind,
    RelationMetadata,
    RelationshipMetadata,
    SchemaCatalog,
)
from semantic_layer import SemanticCatalog


class FewShotFixture:
    @staticmethod
    def physical_catalog() -> SchemaCatalog:
        person = RelationMetadata(
            schema_name="person",
            table_name="person",
            object_type=RelationKind.TABLE,
            columns=[
                ColumnMetadata(
                    name="businessentityid",
                    ordinal_position=1,
                    data_type="integer",
                    udt_name="int4",
                    is_nullable=False,
                    is_primary_key=True,
                ),
                ColumnMetadata(
                    name="firstname",
                    ordinal_position=2,
                    data_type="character varying(50)",
                    udt_name="varchar",
                    is_nullable=False,
                ),
            ],
            primary_key=["businessentityid"],
            description="Generic person structure.",
        )
        customer = RelationMetadata(
            schema_name="sales",
            table_name="customer",
            object_type=RelationKind.TABLE,
            columns=[
                ColumnMetadata(
                    name="customerid",
                    ordinal_position=1,
                    data_type="integer",
                    udt_name="int4",
                    is_nullable=False,
                    is_primary_key=True,
                ),
                ColumnMetadata(
                    name="personid",
                    ordinal_position=2,
                    data_type="integer",
                    udt_name="int4",
                    is_nullable=True,
                ),
                ColumnMetadata(
                    name="created_at",
                    ordinal_position=3,
                    data_type="date",
                    udt_name="date",
                    is_nullable=False,
                ),
            ],
            primary_key=["customerid"],
            description="Generic customer structure.",
        )
        relationship = RelationshipMetadata(
            source_relation="sales.customer",
            target_relation="person.person",
            source_columns=["personid"],
            target_columns=["businessentityid"],
            constraint_name="customer_personid_fkey",
        )
        return SchemaCatalog(
            relations={"person.person": person, "sales.customer": customer},
            relationships=[relationship],
        )

    @staticmethod
    def semantic_catalog() -> SemanticCatalog:
        return SemanticCatalog.model_validate(
            {
                "version": "1.0.0",
                "dataset": {
                    "name": "Fixture",
                    "description": "Customer identity fixture.",
                    "temporal_start": "2020-01-01",
                    "temporal_end": "2020-12-31",
                },
                "relations": {
                    "person.person": {
                        "description": "Individual identities.",
                        "domain": "person",
                        "object_type": "table",
                        "columns": {
                            "businessentityid": {"description": "Identity key."},
                            "firstname": {"description": "First name."},
                        },
                    },
                    "sales.customer": {
                        "description": "Sales customers.",
                        "domain": "sales",
                        "object_type": "table",
                        "columns": {
                            "customerid": {"description": "Customer key."},
                            "personid": {"description": "Person key."},
                            "created_at": {"description": "Customer creation date."},
                        },
                    },
                },
                "relationships": {
                    "customer_identity": {
                        "constraint_name": "customer_personid_fkey",
                        "source_relation": "sales.customer",
                        "target_relation": "person.person",
                        "source_columns": ["personid"],
                        "target_columns": ["businessentityid"],
                        "description": "Join customer to individual identity.",
                    }
                },
                "join_paths": {
                    "customer_identity": {
                        "description": "Resolve a customer to a person.",
                        "relationships": ["customer_identity"],
                        "trigger_terms": ["customer"],
                    }
                },
            }
        )

    @staticmethod
    def document() -> dict:
        return {
            "version": "1.0.0",
            "description": "Customer identity examples.",
            "examples": [
                {
                    "id": "customer_names",
                    "categories": ["join"],
                    "question": "List individual customers with their first names.",
                    "sql": (
                        "SELECT customer.customerid, identity.firstname "
                        "FROM sales.customer AS customer "
                        "JOIN person.person AS identity "
                        "ON identity.businessentityid = customer.personid"
                    ),
                    "description": "Resolve individual customer names.",
                    "required_relations": ["sales.customer", "person.person"],
                    "required_relationships": ["customer_personid_fkey"],
                    "required_join_paths": ["customer_identity"],
                    "expected_output_columns": ["customerid", "firstname"],
                }
            ],
        }


class FewShotCatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.physical = FewShotFixture.physical_catalog()
        self.semantic = FewShotFixture.semantic_catalog()
        self.document = FewShotFixture.document()

    def test_validates_sql_against_physical_and_semantic_catalogs(self) -> None:
        catalog = FewShotCatalog.model_validate(self.document)

        report = catalog.validate_against(
            self.physical,
            semantic_catalog=self.semantic,
            holdout_questions=("Which customers bought the most red products?",),
            require_all_categories=False,
        )

        self.assertEqual(report.example_count, 1)
        self.assertEqual(report.category_counts[FewShotCategory.JOIN], 1)
        self.assertEqual(report.referenced_relations, ("person.person", "sales.customer"))
        self.assertEqual(report.holdout_question_count, 1)

    def test_rejects_unknown_sql_column(self) -> None:
        document = copy.deepcopy(self.document)
        document["examples"][0]["sql"] = (
            "SELECT customer.missing_column FROM sales.customer AS customer"
        )
        catalog = FewShotCatalog.model_validate(document)

        with self.assertRaisesRegex(FewShotMetadataError, "Unknown column reference"):
            catalog.validate_against(
                self.physical,
                semantic_catalog=self.semantic,
                require_all_categories=False,
            )

    def test_rejects_mutating_sql(self) -> None:
        document = copy.deepcopy(self.document)
        document["examples"][0]["sql"] = "DELETE FROM sales.customer"
        catalog = FewShotCatalog.model_validate(document)

        with self.assertRaisesRegex(FewShotMetadataError, "read-only"):
            catalog.validate_against(
                self.physical,
                semantic_catalog=self.semantic,
                require_all_categories=False,
            )

    def test_rejects_evaluation_holdout_duplicate(self) -> None:
        catalog = FewShotCatalog.model_validate(self.document)
        duplicated = catalog.examples[0].question

        with self.assertRaisesRegex(FewShotMetadataError, "evaluation holdout"):
            catalog.validate_against(
                self.physical,
                semantic_catalog=self.semantic,
                holdout_questions=(duplicated,),
                require_all_categories=False,
            )

    def test_rejects_unknown_semantic_join_path(self) -> None:
        document = copy.deepcopy(self.document)
        document["examples"][0]["required_join_paths"] = ["missing_path"]
        catalog = FewShotCatalog.model_validate(document)

        with self.assertRaisesRegex(FewShotMetadataError, "unknown join paths"):
            catalog.validate_against(
                self.physical,
                semantic_catalog=self.semantic,
                require_all_categories=False,
            )

    def test_rejects_sql_relation_missing_from_example_metadata(self) -> None:
        document = copy.deepcopy(self.document)
        document["examples"][0]["required_relations"] = ["sales.customer"]
        catalog = FewShotCatalog.model_validate(document)

        with self.assertRaisesRegex(FewShotMetadataError, "missing from metadata"):
            catalog.validate_against(
                self.physical,
                semantic_catalog=self.semantic,
                require_all_categories=False,
            )

    def test_extract_from_syntax_is_not_misclassified_as_relation(self) -> None:
        document = copy.deepcopy(self.document)
        document["examples"][0]["categories"] = ["date_window"]
        document["examples"][0]["question"] = "List customer creation years."
        document["examples"][0]["sql"] = (
            "SELECT EXTRACT(YEAR FROM customer.created_at) AS created_year "
            "FROM sales.customer AS customer"
        )
        document["examples"][0]["required_relations"] = ["sales.customer"]
        document["examples"][0]["required_relationships"] = []
        document["examples"][0]["required_join_paths"] = []
        document["examples"][0]["expected_output_columns"] = ["created_year"]
        catalog = FewShotCatalog.model_validate(document)

        report = catalog.validate_against(
            self.physical,
            semantic_catalog=self.semantic,
            require_all_categories=False,
        )

        self.assertEqual(report.example_count, 1)

    def test_rejects_duplicate_example_ids_at_parse_time(self) -> None:
        document = copy.deepcopy(self.document)
        second = copy.deepcopy(document["examples"][0])
        second["question"] = "Show another customer identity question."
        document["examples"].append(second)

        with self.assertRaises(ValidationError):
            FewShotCatalog.model_validate(document)

    def test_follow_up_requires_history_and_standalone_question(self) -> None:
        document = copy.deepcopy(self.document)
        document["examples"][0]["categories"] = ["conversational_follow_up"]

        with self.assertRaisesRegex(ValidationError, "history and a standalone question"):
            FewShotCatalog.model_validate(document)

    def test_explain_validation_uses_read_only_transaction(self) -> None:
        catalog = FewShotCatalog.model_validate(self.document)
        connection = Mock()
        cursor = Mock()
        cursor.fetchone.return_value = ({"Plan": {}},)
        connection.cursor.return_value = cursor

        report = catalog.explain_against_database(connection, statement_timeout_ms=5000)

        self.assertEqual(report.explained_examples, ("customer_names",))
        connection.set_session.assert_called_once_with(readonly=True, autocommit=False)
        cursor.execute.assert_any_call("SET LOCAL statement_timeout = %s", (5000,))
        connection.rollback.assert_called_once_with()
        cursor.close.assert_called_once_with()
        connection.close.assert_not_called()

    def test_explain_validation_fails_when_postgres_returns_no_plan(self) -> None:
        catalog = FewShotCatalog.model_validate(self.document)
        connection = Mock()
        cursor = Mock()
        cursor.fetchone.return_value = None
        connection.cursor.return_value = cursor

        with self.assertRaisesRegex(FewShotMetadataError, "no EXPLAIN plan"):
            catalog.explain_against_database(connection)

        connection.rollback.assert_called_once_with()

    def test_explain_validation_rejects_non_positive_timeout(self) -> None:
        catalog = FewShotCatalog.model_validate(self.document)
        connection = Mock()
        connection.cursor.return_value = Mock()

        with self.assertRaisesRegex(FewShotMetadataError, "timeout must be positive"):
            catalog.explain_against_database(connection, statement_timeout_ms=0)

        connection.rollback.assert_called_once_with()


class DefaultFewShotCatalogTests(unittest.TestCase):
    def test_default_catalog_covers_every_required_pattern(self) -> None:
        catalog = get_default_few_shot_catalog()

        categories = {category for example in catalog.examples for category in example.categories}

        self.assertEqual(categories, set(FewShotCategory))
        self.assertEqual(len(catalog.examples), 12)
        self.assertTrue(all(example.expected_output_columns for example in catalog.examples))

    def test_default_examples_are_separate_from_evaluation_holdout(self) -> None:
        catalog = get_default_few_shot_catalog()
        holdout = get_default_evaluation_holdout()
        holdout_signatures = {normalize_question_text(question) for question in holdout.questions}
        example_signatures = {
            normalize_question_text(question)
            for example in catalog.examples
            for question in (
                example.question,
                example.standalone_question or example.question,
            )
        }

        self.assertEqual(holdout_signatures.intersection(example_signatures), set())
        self.assertEqual(len(holdout.questions), 5)

    def test_holdout_manifest_rejects_normalized_duplicate_questions(self) -> None:
        with self.assertRaisesRegex(ValidationError, "duplicate questions"):
            EvaluationHoldoutManifest.model_validate(
                {
                    "version": "1.0.0",
                    "questions": ["Which products sold most?", "Which PRODUCTS sold most"],
                }
            )


if __name__ == "__main__":
    unittest.main()
