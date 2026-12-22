import unittest
from unittest.mock import patch

import ollama
from langchain_core.embeddings import Embeddings

import database
import embeddings
import generator
from adapters.ollama_embeddings import ollama_embeddings
from adapters.ollama_model import ollama_chat_model
from adapters.query_interpretation import ollama_query_analyzer
from enrichment import ContextEnrichmentEngine
from models import SchemaCatalog
from protocols import (
    ChatModelClient,
    ContextEnrichmentProvider,
    DatabaseExecutionProvider,
    EmbeddingModelClient,
    EmbeddingProvider,
    PagedDatabaseExecutionProvider,
    QueryAnalysisProvider,
    ReadOnlySqlValidator,
    SchemaCatalogProvider,
    SchemaRecord,
    SchemaRetrievalProvider,
    SchemaSqlValidator,
    SemanticSqlValidator,
    SimilarityProvider,
    SqlGenerationProvider,
)
from retriever import SchemaRetriever


class FakeChatModelClient:
    def chat(self, *, model, messages, options=None):
        return {"message": {"content": f"reply:{model}:{len(messages)}"}}


class FakeEmbeddingModelClient:
    def embeddings(self, *, model, prompt):
        return {"embedding": [float(len(model)), float(len(prompt))]}


class FakeSchemaRetriever:
    def __init__(self) -> None:
        self.catalog = {
            "sales.customer": {
                "schema": "sales",
                "table_name": "customer",
                "columns": ["customerid (integer)"],
            }
        }

    def retrieve_top_tables(self, user_query, top_k):
        return list(self.catalog.values())[:top_k]


class ProtocolRuntimeContractTests(unittest.TestCase):
    def test_ollama_adapters_satisfy_model_client_protocols(self) -> None:
        self.assertIsInstance(ollama_chat_model, ChatModelClient)
        self.assertIsInstance(ollama_query_analyzer, QueryAnalysisProvider)
        self.assertIsInstance(ollama_embeddings, Embeddings)
        self.assertIsInstance(ollama, EmbeddingModelClient)

    def test_minimal_model_clients_satisfy_protocols(self) -> None:
        chat_client: ChatModelClient = FakeChatModelClient()
        embedding_client: EmbeddingModelClient = FakeEmbeddingModelClient()

        self.assertEqual(
            chat_client.chat(
                model="local-model",
                messages=[{"role": "user", "content": "hello"}],
            )["message"]["content"],
            "reply:local-model:1",
        )
        self.assertEqual(
            embedding_client.embeddings(model="embed-model", prompt="schema"),
            {"embedding": [11.0, 6.0]},
        )

    def test_current_embedding_callables_satisfy_protocols(self) -> None:
        embedding_provider: EmbeddingProvider = embeddings.get_embedding
        similarity_provider: SimilarityProvider = embeddings.calculate_similarity

        self.assertIsInstance(embedding_provider, EmbeddingProvider)
        self.assertIsInstance(similarity_provider, SimilarityProvider)
        self.assertEqual(similarity_provider([1.0, 0.0], [1.0, 0.0]), 1.0)

    @patch(
        "retriever.ollama_embeddings.embed_documents",
        return_value=[[1.0, 0.0], [1.0, 0.0]],
    )
    @patch(
        "retriever.ollama_embeddings.embed_query",
        return_value=[1.0, 0.0],
    )
    def test_current_schema_retriever_satisfies_protocol(self, _, __) -> None:
        retriever = SchemaRetriever(
            {
                "sales.customer": {
                    "schema": "sales",
                    "table_name": "customer",
                    "columns": ["customerid (integer)"],
                    "description": "Customer records.",
                }
            }
        )
        provider: SchemaRetrievalProvider = retriever

        self.assertIsInstance(provider, SchemaRetrievalProvider)
        self.assertEqual(
            provider.retrieve_top_tables("customers", 1),
            [provider.catalog["sales.customer"]],
        )

    def test_fake_schema_retriever_satisfies_protocol(self) -> None:
        provider: SchemaRetrievalProvider = FakeSchemaRetriever()

        self.assertIsInstance(provider, SchemaRetrievalProvider)
        self.assertEqual(len(provider.retrieve_top_tables("customer", 1)), 1)

    def test_current_context_enricher_satisfies_protocol(self) -> None:
        provider: ContextEnrichmentProvider = ContextEnrichmentEngine()

        self.assertIsInstance(provider, ContextEnrichmentProvider)

    def test_current_catalog_and_sql_callables_satisfy_protocols(self) -> None:
        catalog_provider: SchemaCatalogProvider = database.harvest_database_schema
        generation_provider: SqlGenerationProvider = generator.generate_postgres_sql
        read_only_validator: ReadOnlySqlValidator = database.validate_sql_query
        schema_validator: SchemaSqlValidator = generator.validate_sql_references
        semantic_validator: SemanticSqlValidator = generator.validate_sql_semantics
        execution_provider: DatabaseExecutionProvider = database.execute_query
        paged_execution_provider: PagedDatabaseExecutionProvider = database.execute_query_page

        self.assertIsInstance(catalog_provider, SchemaCatalogProvider)
        self.assertIsInstance(generation_provider, SqlGenerationProvider)
        self.assertIsInstance(read_only_validator, ReadOnlySqlValidator)
        self.assertIsInstance(schema_validator, SchemaSqlValidator)
        self.assertIsInstance(semantic_validator, SemanticSqlValidator)
        self.assertIsInstance(execution_provider, DatabaseExecutionProvider)
        self.assertIsInstance(paged_execution_provider, PagedDatabaseExecutionProvider)

    def test_callable_protocols_support_minimal_injected_fakes(self) -> None:
        schema_catalog = SchemaCatalog(relations={})

        def provide_catalog(**_: object) -> SchemaCatalog:
            return schema_catalog

        def generate_sql(
            enriched_query: str,
            retrieved_tables: list[SchemaRecord],
            full_catalog_tables: list[SchemaRecord] | None = None,
        ) -> str:
            return "SELECT 1"

        def validate_read_only(sql_query: str) -> str:
            return sql_query

        def validate_schema(
            sql_query: str,
            retrieved_tables: list[SchemaRecord],
            full_catalog_tables: list[SchemaRecord] | None = None,
        ) -> None:
            return None

        def validate_semantics(enriched_query: str, sql_query: str) -> None:
            return None

        def execute_sql(sql_query: str) -> tuple[list[str], list[tuple[int]]]:
            return (["result"], [(1,)])

        catalog_provider: SchemaCatalogProvider = provide_catalog
        generation_provider: SqlGenerationProvider = generate_sql
        read_only_validator: ReadOnlySqlValidator = validate_read_only
        schema_validator: SchemaSqlValidator = validate_schema
        semantic_validator: SemanticSqlValidator = validate_semantics
        execution_provider: DatabaseExecutionProvider = execute_sql

        self.assertIs(catalog_provider(), schema_catalog)
        self.assertEqual(generation_provider("question", [], []), "SELECT 1")
        self.assertEqual(read_only_validator("SELECT 1"), "SELECT 1")
        schema_validator("SELECT 1", [], [])
        semantic_validator("question", "SELECT 1")
        self.assertEqual(execution_provider("SELECT 1"), (["result"], [(1,)]))


if __name__ == "__main__":
    unittest.main()
