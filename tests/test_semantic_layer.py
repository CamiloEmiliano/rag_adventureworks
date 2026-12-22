import copy
import unittest
from unittest.mock import patch

from models import (
    ColumnMetadata,
    RelationKind,
    RelationMetadata,
    RelationshipMetadata,
    RoutineKind,
    RoutineMetadata,
    SchemaCatalog,
)
from retriever import SchemaRetriever
from semantic_layer import (
    SemanticCatalog,
    SemanticMetadataError,
    get_default_semantic_catalog,
)


class SemanticCatalogFixture:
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
                    name="created_at",
                    ordinal_position=2,
                    data_type="date",
                    udt_name="date",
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
        routine = RoutineMetadata(
            schema_name="sales",
            name="customer_summary",
            routine_type=RoutineKind.FUNCTION,
            identity_arguments="",
            signature="sales.customer_summary()",
            result_type="integer",
            language="sql",
            volatility="stable",
            parallel_safety="safe",
            is_security_definer=False,
            read_only_approved=True,
            approval_reason="explicitly approved for this test",
        )
        return SchemaCatalog(
            relations={"person.person": person, "sales.customer": customer},
            relationships=[relationship],
            routines=[routine],
        )

    @staticmethod
    def semantic_document() -> dict:
        return {
            "version": "1.0.0",
            "dataset": {
                "name": "Fixture dataset",
                "description": "Customer identity fixture.",
                "temporal_start": "2020-01-01",
                "temporal_end": "2020-12-31",
            },
            "relations": {
                "person.person": {
                    "description": "People with stable identity and names.",
                    "domain": "person",
                    "aliases": ["people"],
                    "object_type": "table",
                    "columns": {
                        "businessentityid": {"description": "Shared person identifier."},
                        "created_at": {"description": "Person creation date."},
                    },
                },
                "sales.customer": {
                    "description": "Sales customers linked to an individual person.",
                    "domain": "sales",
                    "aliases": ["buyer", "client"],
                    "object_type": "table",
                    "columns": {
                        "customerid": {"description": "Customer identifier."},
                        "personid": {"description": "Optional person identifier."},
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
                    "description": "Join customer.personid to person.businessentityid.",
                }
            },
            "join_paths": {
                "customer_identity": {
                    "description": "Resolve customer identity to a person.",
                    "relationships": ["customer_identity"],
                    "trigger_terms": ["customer", "buyer"],
                }
            },
            "metrics": {
                "customer_count": {
                    "description": "Count of unique customers.",
                    "expression": "COUNT(DISTINCT sales.customer.customerid)",
                    "aliases": ["buyers"],
                    "grain": "one customer",
                    "column_references": ["sales.customer.customerid"],
                    "join_path": "customer_identity",
                }
            },
            "date_columns": {
                "person_created": {
                    "description": "Canonical person creation date.",
                    "column_reference": "person.person.created_at",
                    "aliases": ["created date"],
                }
            },
            "terminology": {
                "customer": {
                    "description": "Buyer represented in the sales system.",
                    "synonyms": ["buyers", "buyer", "client"],
                    "related_object_references": ["sales.customer"],
                },
                "quantity": {
                    "description": "Unit count.",
                    "synonyms": ["qty"],
                    "related_object_references": ["sales.customer.customerid"],
                },
            },
            "ambiguous_terms": {
                "date": {
                    "description": "Date depends on the entity being analyzed.",
                    "candidate_references": ["person.person.created_at"],
                    "clarification": "Use created_at for person creation dates.",
                }
            },
            "routines": {
                "sales.customer_summary()": {
                    "description": "Returns an approved customer summary.",
                    "aliases": ["customer summary"],
                }
            },
        }


class SemanticCatalogContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.physical = SemanticCatalogFixture.physical_catalog()
        self.document = SemanticCatalogFixture.semantic_document()

    def test_validates_every_semantic_reference_with_complete_coverage(self) -> None:
        semantic = SemanticCatalog.model_validate(self.document)

        report = semantic.validate_against(self.physical, require_complete=True)

        self.assertEqual(report.relation_count, 2)
        self.assertEqual(report.column_count, 4)
        self.assertEqual(report.relationship_count, 1)
        self.assertEqual(report.routine_count, 1)
        self.assertEqual(report.uncovered_relations, ())

    def test_rejects_unknown_metric_column(self) -> None:
        document = copy.deepcopy(self.document)
        document["metrics"]["customer_count"]["column_references"] = [
            "sales.customer.missing_column"
        ]
        semantic = SemanticCatalog.model_validate(document)

        with self.assertRaisesRegex(SemanticMetadataError, "unknown column"):
            semantic.validate_against(self.physical)

    def test_rejects_relationship_definition_that_does_not_match_constraint(self) -> None:
        document = copy.deepcopy(self.document)
        document["relationships"]["customer_identity"]["target_columns"] = ["customerid"]
        semantic = SemanticCatalog.model_validate(document)

        with self.assertRaisesRegex(SemanticMetadataError, "does not match physical constraint"):
            semantic.validate_against(self.physical)

    def test_rejects_unapproved_routine_description(self) -> None:
        document = copy.deepcopy(self.document)
        physical = self.physical.model_copy(deep=True)
        physical.routines[0].read_only_approved = False
        semantic = SemanticCatalog.model_validate(document)

        with self.assertRaisesRegex(SemanticMetadataError, "not approved for read-only use"):
            semantic.validate_against(physical)

    def test_complete_validation_rejects_uncovered_physical_relation(self) -> None:
        document = copy.deepcopy(self.document)
        del document["relations"]["person.person"]
        semantic = SemanticCatalog.model_validate(document)

        with self.assertRaisesRegex(SemanticMetadataError, "coverage is incomplete"):
            semantic.validate_against(self.physical, require_complete=True)

    def test_normalizes_synonyms_and_builds_join_metric_guidance(self) -> None:
        semantic = SemanticCatalog.model_validate(self.document)

        normalized = semantic.normalize_query_terms("How many buyers ordered qty 10?")
        guidance = semantic.guidance_for_query("How many buyers ordered qty 10 by date?")

        self.assertEqual(normalized, "How many customer ordered quantity 10?")
        self.assertIn("APPROVED JOIN PATH customer_identity", guidance)
        self.assertIn("METRIC customer_count", guidance)
        self.assertIn("AMBIGUOUS TERM date", guidance)

    @patch("retriever.ollama_embeddings.embed_documents")
    def test_retriever_projects_searchable_semantic_descriptions(
        self,
        embed_documents,
    ) -> None:
        embed_documents.side_effect = lambda texts: [[1.0] for _ in texts]
        semantic = SemanticCatalog.model_validate(self.document)

        retriever = SchemaRetriever(self.physical, semantic)

        self.assertEqual(retriever.semantic_validation.routine_count, 1)
        description = retriever.catalog["sales.customer"]["description"]
        self.assertIn("Sales customers linked to an individual person.", description)
        self.assertIn("Join customer.personid to person.businessentityid", description)
        self.assertIn("Curated columns", description)
        self.assertEqual(
            retriever.routine_catalog["sales.customer_summary()"]["description"],
            "Returns an approved customer summary. Common names: customer summary.",
        )
        embed_documents.assert_called_once()
        self.assertEqual(len(embed_documents.call_args.args[0]), 7)

    @patch("retriever.ollama_embeddings.embed_documents")
    def test_view_metadata_validates_and_contributes_searchable_description(
        self,
        embed_documents,
    ) -> None:
        embed_documents.side_effect = lambda texts: [[1.0] for _ in texts]
        physical = SchemaCatalog(
            relations={
                "analytics.customer_summary": RelationMetadata(
                    schema_name="analytics",
                    table_name="customer_summary",
                    object_type=RelationKind.VIEW,
                    columns=[
                        ColumnMetadata(
                            name="customerid",
                            ordinal_position=1,
                            data_type="integer",
                            udt_name="int4",
                            is_nullable=False,
                        )
                    ],
                    description="Generic view structure.",
                )
            }
        )
        semantic = SemanticCatalog.model_validate(
            {
                "version": "1.0.0",
                "dataset": {
                    "name": "View fixture",
                    "description": "View validation fixture.",
                    "temporal_start": "2020-01-01",
                    "temporal_end": "2020-12-31",
                },
                "relations": {
                    "analytics.customer_summary": {
                        "description": "One approved row per summarized customer.",
                        "domain": "analytics",
                        "aliases": ["customer view"],
                        "object_type": "view",
                        "columns": {
                            "customerid": {"description": "Summarized customer identifier."}
                        },
                    }
                },
            }
        )

        retriever = SchemaRetriever(physical, semantic)

        self.assertEqual(retriever.semantic_validation.relation_count, 1)
        self.assertIn(
            "One approved row per summarized customer.",
            retriever.catalog["analytics.customer_summary"]["description"],
        )
        embed_documents.assert_called_once()
        self.assertEqual(len(embed_documents.call_args.args[0]), 2)

    def test_default_catalog_is_versioned_and_complete_for_demo_objects(self) -> None:
        semantic = get_default_semantic_catalog()

        self.assertEqual(semantic.version, "1.0.0")
        self.assertEqual(len(semantic.relations), 12)
        self.assertEqual(len(semantic.relationships), 14)
        self.assertEqual(len(semantic.metrics), 7)
        self.assertEqual(semantic.dataset.temporal_start, "2011-05-31")


if __name__ == "__main__":
    unittest.main()
