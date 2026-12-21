import unittest
from unittest.mock import call, patch

from models import (
    ColumnMetadata,
    RelationKind,
    RelationMetadata,
    RelationshipMetadata,
    SchemaCatalog,
)
from retriever import SchemaRetriever


class SchemaRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = {
            "humanresources.department": {
                "schema": "humanresources",
                "table_name": "department",
                "columns": ["departmentid (integer)", "name (character varying)"],
                "description": "Departments and organizational groups",
            },
            "sales.salesorderheader": {
                "schema": "sales",
                "table_name": "salesorderheader",
                "columns": ["salesorderid (integer)", "orderdate (timestamp)"],
                "description": "Sales order headers and dates",
            },
            "person.person": {
                "schema": "person",
                "table_name": "person",
                "columns": ["businessentityid (integer)", "firstname (character varying)"],
                "description": "Person identity and names",
            },
        }

    @patch("retriever.get_embedding")
    def test_initialization_caches_one_embedding_per_table(self, get_embedding) -> None:
        get_embedding.side_effect = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

        retriever = SchemaRetriever(self.catalog)

        self.assertEqual(
            retriever.cached_embeddings,
            {
                "humanresources.department": [1.0, 0.0],
                "sales.salesorderheader": [0.0, 1.0],
                "person.person": [1.0, 1.0],
            },
        )
        self.assertEqual(
            get_embedding.call_args_list,
            [
                call("Departments and organizational groups"),
                call("Sales order headers and dates"),
                call("Person identity and names"),
            ],
        )

    @patch("retriever.get_embedding", return_value=[1.0, 0.0])
    def test_initialization_accepts_typed_catalog_and_exposes_graph_metadata(
        self, get_embedding
    ) -> None:
        person_id = ColumnMetadata(
            name="businessentityid",
            ordinal_position=1,
            data_type="integer",
            udt_name="int4",
            is_nullable=False,
        )
        customer_id = ColumnMetadata(
            name="personid",
            ordinal_position=1,
            data_type="integer",
            udt_name="int4",
            is_nullable=False,
        )
        person = RelationMetadata(
            schema_name="person",
            table_name="person",
            object_type=RelationKind.TABLE,
            columns=[person_id],
            description="Person records.",
        )
        customer = RelationMetadata(
            schema_name="sales",
            table_name="customer",
            object_type=RelationKind.TABLE,
            columns=[customer_id],
            description="Customer records.",
        )
        relationship = RelationshipMetadata(
            source_relation="sales.customer",
            target_relation="person.person",
            source_columns=["personid"],
            target_columns=["businessentityid"],
            constraint_name="customer_personid_fkey",
        )
        catalog = SchemaCatalog(
            relations={"person.person": person, "sales.customer": customer},
            relationships=[relationship],
        )

        retriever = SchemaRetriever(catalog)

        self.assertIs(retriever.schema_catalog, catalog)
        self.assertEqual(retriever.relationships, [relationship])
        self.assertEqual(retriever.routines, [])
        self.assertIn("column_metadata", retriever.catalog["person.person"])
        self.assertEqual(
            get_embedding.call_args_list,
            [call("Person records."), call("Customer records.")],
        )

    @patch("retriever.calculate_similarity")
    @patch("retriever.get_embedding")
    def test_retrieve_top_tables_ranks_and_limits_results(
        self,
        get_embedding,
        calculate_similarity,
    ) -> None:
        get_embedding.side_effect = [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 0.0],
        ]
        calculate_similarity.side_effect = [0.2, 0.9, 0.5]
        retriever = SchemaRetriever(self.catalog)

        results = retriever.retrieve_top_tables("recent sales", top_k=2)

        self.assertEqual(
            results,
            [
                self.catalog["sales.salesorderheader"],
                self.catalog["person.person"],
            ],
        )
        self.assertEqual(
            calculate_similarity.call_args_list,
            [
                call([2.0, 0.0], [1.0, 0.0]),
                call([2.0, 0.0], [0.0, 1.0]),
                call([2.0, 0.0], [1.0, 1.0]),
            ],
        )

    @patch("retriever.calculate_similarity", side_effect=[0.1, 0.3, 0.2])
    @patch("retriever.get_embedding", side_effect=[[1.0], [2.0], [3.0], [4.0]])
    def test_retrieve_top_tables_uses_configured_default_limit(
        self,
        _,
        calculate_similarity,
    ) -> None:
        retriever = SchemaRetriever(self.catalog)

        results = retriever.retrieve_top_tables("query")

        self.assertEqual(len(results), 3)
        self.assertEqual(calculate_similarity.call_count, 3)

    @patch("retriever.get_embedding")
    def test_initialization_propagates_embedding_failure(self, get_embedding) -> None:
        source_error = RuntimeError("embedding backend unavailable")
        get_embedding.side_effect = source_error

        with self.assertRaisesRegex(RuntimeError, "embedding backend unavailable") as error:
            SchemaRetriever(self.catalog)

        self.assertIs(error.exception, source_error)


if __name__ == "__main__":
    unittest.main()
