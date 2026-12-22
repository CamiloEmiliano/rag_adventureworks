import unittest
from unittest.mock import Mock, call, patch

from few_shot import FewShotCatalog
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
from semantic_layer import SemanticCatalog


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

    def test_initialization_caches_table_vectors_from_document_batch(self) -> None:
        embedding_model = Mock()
        embedding_model.embed_documents.return_value = [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]

        retriever = SchemaRetriever(self.catalog, embedding_model=embedding_model)

        self.assertEqual(
            retriever.cached_embeddings,
            {
                "humanresources.department": [1.0, 0.0],
                "sales.salesorderheader": [0.0, 1.0],
                "person.person": [1.0, 1.0],
            },
        )
        self.assertEqual(embedding_model.embed_documents.call_count, 1)
        self.assertEqual(
            embedding_model.embed_documents.call_args.args[0][:3],
            [
                "Departments and organizational groups",
                "Sales order headers and dates",
                "Person identity and names",
            ],
        )

    def test_initialization_accepts_typed_catalog_and_exposes_graph_metadata(self) -> None:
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

        embedding_model = Mock()
        embedding_model.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]

        retriever = SchemaRetriever(catalog, embedding_model=embedding_model)

        self.assertIs(retriever.schema_catalog, catalog)
        self.assertEqual(retriever.relationships, [relationship])
        self.assertEqual(retriever.routines, [])
        self.assertIn("column_metadata", retriever.catalog["person.person"])
        self.assertEqual(
            embedding_model.embed_documents.call_args.args[0][:2],
            ["Person records.", "Customer records."],
        )

    def test_retrieves_physical_documents_by_granularity_with_source_traceability(self) -> None:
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
                )
            ],
            description="Person records.",
        )
        customer = RelationMetadata(
            schema_name="sales",
            table_name="customer",
            object_type=RelationKind.TABLE,
            columns=[
                ColumnMetadata(
                    name="personid",
                    ordinal_position=1,
                    data_type="integer",
                    udt_name="int4",
                    is_nullable=True,
                )
            ],
            description="Customer records.",
        )
        customer_view = RelationMetadata(
            schema_name="sales",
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
            description="Approved customer summary view.",
        )
        relationship = RelationshipMetadata(
            source_relation="sales.customer",
            target_relation="person.person",
            source_columns=["personid"],
            target_columns=["businessentityid"],
            constraint_name="customer_personid_fkey",
        )
        catalog = SchemaCatalog(
            relations={
                "person.person": person,
                "sales.customer": customer,
                "sales.customer_summary": customer_view,
            },
            relationships=[relationship],
        )
        embedding_model = Mock()
        embedding_model.embed_documents.side_effect = lambda texts: [
            [float(index + 1), 1.0] for index, _ in enumerate(texts)
        ]
        embedding_model.embed_query.return_value = [1.0, 1.0]
        retriever = SchemaRetriever(catalog, embedding_model=embedding_model)

        documents = retriever.retrieve_documents(
            "customer identity",
            top_k=20,
            kinds={"view", "column_group", "relationship"},
        )

        self.assertEqual(
            {document.metadata["document_kind"] for document in documents},
            {"view", "column_group", "relationship"},
        )
        relationship_document = next(
            document
            for document in documents
            if document.metadata["document_kind"] == "relationship"
        )
        self.assertEqual(relationship_document.metadata["source_id"], "customer_personid_fkey")
        self.assertEqual(
            relationship_document.metadata["relations"],
            ["sales.customer", "person.person"],
        )
        column_groups = [
            document
            for document in documents
            if document.metadata["document_kind"] == "column_group"
        ]
        self.assertTrue(column_groups)
        self.assertTrue(all("source_relation" in document.metadata for document in column_groups))
        view_document = next(
            document for document in documents if document.metadata["document_kind"] == "view"
        )
        self.assertEqual(view_document.metadata["source_id"], "sales.customer_summary")

    def test_builds_semantic_function_and_example_documents_with_provenance(self) -> None:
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
                )
            ],
            description="Person records.",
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
                ),
                ColumnMetadata(
                    name="personid",
                    ordinal_position=2,
                    data_type="integer",
                    udt_name="int4",
                    is_nullable=True,
                ),
            ],
            description="Customer records.",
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
        physical = SchemaCatalog(
            relations={"person.person": person, "sales.customer": customer},
            relationships=[relationship],
            routines=[routine],
        )
        semantic = SemanticCatalog.model_validate(
            {
                "version": "1.0.0",
                "dataset": {
                    "name": "Fixture",
                    "description": "Customer fixture.",
                    "temporal_start": "2020-01-01",
                    "temporal_end": "2020-12-31",
                },
                "relations": {
                    "person.person": {
                        "description": "People with names.",
                        "domain": "person",
                        "columns": {"businessentityid": {"description": "Person identifier."}},
                    },
                    "sales.customer": {
                        "description": "Sales customers.",
                        "domain": "sales",
                        "aliases": ["buyer"],
                        "columns": {
                            "customerid": {"description": "Customer identifier."},
                            "personid": {"description": "Person reference."},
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
                        "description": "Resolve a customer to a person identity.",
                    }
                },
                "join_paths": {
                    "customer_identity": {
                        "description": "Resolve customer identity.",
                        "relationships": ["customer_identity"],
                        "trigger_terms": ["customer"],
                    }
                },
                "metrics": {
                    "customer_count": {
                        "description": "Count unique customers.",
                        "expression": "COUNT(DISTINCT sales.customer.customerid)",
                        "aliases": ["buyers"],
                        "grain": "one customer",
                        "column_references": ["sales.customer.customerid"],
                        "join_path": "customer_identity",
                    }
                },
                "routines": {
                    "sales.customer_summary()": {
                        "description": "Returns a customer summary.",
                        "aliases": ["customer report"],
                    }
                },
            }
        )
        few_shot = FewShotCatalog.model_validate(
            {
                "version": "1.0.0",
                "description": "Customer fixture examples.",
                "examples": [
                    {
                        "id": "customer_ids",
                        "categories": ["simple_filter"],
                        "question": "List customer identifiers.",
                        "sql": "SELECT customerid FROM sales.customer",
                        "description": "Selects customer IDs.",
                        "tags": ["customer"],
                        "required_relations": ["sales.customer"],
                        "expected_output_columns": ["customerid"],
                    }
                ],
            }
        )
        embedding_model = Mock()
        embedding_model.embed_documents.side_effect = lambda texts: [
            [float(index + 1)] for index, _ in enumerate(texts)
        ]
        embedding_model.embed_query.return_value = [1.0]

        with patch(
            "retriever.get_default_few_shot_catalog",
            return_value=few_shot,
        ) as load_few_shot:
            retriever = SchemaRetriever(
                physical,
                semantic,
                embedding_model=embedding_model,
            )
        load_few_shot.assert_called_once_with()
        documents = retriever.retrieve_documents(
            "customer",
            top_k=20,
            kinds={"metric", "approved_function", "few_shot_example"},
        )

        self.assertEqual(
            {document.metadata["document_kind"] for document in documents},
            {"metric", "approved_function", "few_shot_example"},
        )
        metric = next(
            document for document in documents if document.metadata["document_kind"] == "metric"
        )
        self.assertEqual(metric.metadata["source_id"], "customer_count")
        self.assertEqual(metric.metadata["relations"], ["sales.customer"])
        self.assertEqual(metric.metadata["source_catalog"], "semantic_catalog")
        customer_columns = next(
            document
            for document in retriever.documents
            if document.metadata["document_kind"] == "column_group"
            and document.metadata["source_relation"] == "sales.customer"
        )
        self.assertIn("Customer identifier.", customer_columns.page_content)
        approved_function = next(
            document
            for document in documents
            if document.metadata["document_kind"] == "approved_function"
        )
        self.assertEqual(approved_function.metadata["source_id"], "sales.customer_summary()")
        example = next(
            document
            for document in documents
            if document.metadata["document_kind"] == "few_shot_example"
        )
        self.assertEqual(example.metadata["source_id"], "customer_ids")
        self.assertEqual(example.metadata["relations"], ["sales.customer"])

    def test_exposes_langchain_retriever_with_granularity_filtering(self) -> None:
        embedding_model = Mock()
        embedding_model.embed_documents.side_effect = lambda texts: [
            [float(index + 1), 1.0] for index, _ in enumerate(texts)
        ]
        embedding_model.embed_query.return_value = [1.0, 1.0]
        retriever = SchemaRetriever(self.catalog, embedding_model=embedding_model)

        langchain_retriever = retriever.as_langchain_retriever(
            top_k=2,
            kinds={"table"},
        )
        documents = langchain_retriever.invoke("departments")

        self.assertEqual(len(documents), 2)
        self.assertTrue(
            all(document.metadata["document_kind"] == "table" for document in documents)
        )

    def test_langchain_embeddings_preserve_table_ranking(self) -> None:
        embedding_model = Mock()
        embedding_model.embed_documents.return_value = [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
        embedding_model.embed_query.return_value = [2.0, 0.0]
        retriever = SchemaRetriever(self.catalog, embedding_model=embedding_model)

        with patch(
            "retriever.calculate_similarity",
            side_effect=[0.2, 0.9, 0.5],
        ) as calculate_similarity:
            results = retriever.retrieve_top_tables("recent sales", top_k=2)

        self.assertEqual(
            results,
            [
                self.catalog["sales.salesorderheader"],
                self.catalog["person.person"],
            ],
        )
        embedding_model.embed_documents.assert_called_once_with(
            [
                "Departments and organizational groups",
                "Sales order headers and dates",
                "Person identity and names",
                (
                    "Columns in humanresources.department: departmentid (integer); "
                    "name (character varying)"
                ),
                (
                    "Columns in sales.salesorderheader: salesorderid (integer); "
                    "orderdate (timestamp)"
                ),
                (
                    "Columns in person.person: businessentityid (integer); "
                    "firstname (character varying)"
                ),
            ]
        )
        embedding_model.embed_query.assert_called_once_with("recent sales")
        self.assertEqual(
            calculate_similarity.call_args_list,
            [
                call([2.0, 0.0], [1.0, 0.0]),
                call([2.0, 0.0], [0.0, 1.0]),
                call([2.0, 0.0], [1.0, 1.0]),
            ],
        )

    @patch("retriever.calculate_similarity", return_value=0.5)
    def test_table_ranking_preserves_catalog_order_for_equal_scores(
        self,
        calculate_similarity,
    ) -> None:
        embedding_model = Mock()
        embedding_model.embed_documents.side_effect = lambda texts: [
            [float(index + 1)] for index, _ in enumerate(texts)
        ]
        embedding_model.embed_query.return_value = [1.0]
        retriever = SchemaRetriever(self.catalog, embedding_model=embedding_model)

        results = retriever.retrieve_top_tables("query", top_k=3)

        self.assertEqual(results, list(self.catalog.values()))
        self.assertEqual(calculate_similarity.call_count, 3)

    @patch("retriever.calculate_similarity")
    def test_retrieve_top_tables_ranks_and_limits_results(
        self,
        calculate_similarity,
    ) -> None:
        embedding_model = Mock()
        embedding_model.embed_documents.return_value = [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
        embedding_model.embed_query.return_value = [2.0, 0.0]
        calculate_similarity.side_effect = [0.2, 0.9, 0.5]
        retriever = SchemaRetriever(self.catalog, embedding_model=embedding_model)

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
    def test_retrieve_top_tables_uses_configured_default_limit(
        self,
        calculate_similarity,
    ) -> None:
        embedding_model = Mock()
        embedding_model.embed_documents.side_effect = lambda texts: [
            [float(index + 1)] for index, _ in enumerate(texts)
        ]
        embedding_model.embed_query.return_value = [4.0]
        retriever = SchemaRetriever(self.catalog, embedding_model=embedding_model)

        results = retriever.retrieve_top_tables("query")

        self.assertEqual(len(results), 3)
        self.assertEqual(calculate_similarity.call_count, 3)

    def test_initialization_rejects_incomplete_embedding_batch(self) -> None:
        embedding_model = Mock()
        embedding_model.embed_documents.return_value = [[1.0, 0.0]]

        with self.assertRaisesRegex(ValueError, "different number of vectors"):
            SchemaRetriever(self.catalog, embedding_model=embedding_model)

    def test_initialization_propagates_embedding_failure(self) -> None:
        source_error = RuntimeError("embedding backend unavailable")
        embedding_model = Mock()
        embedding_model.embed_documents.side_effect = source_error

        with self.assertRaisesRegex(RuntimeError, "embedding backend unavailable") as error:
            SchemaRetriever(self.catalog, embedding_model=embedding_model)

        self.assertIs(error.exception, source_error)


if __name__ == "__main__":
    unittest.main()
