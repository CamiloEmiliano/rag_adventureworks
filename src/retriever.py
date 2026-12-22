from collections.abc import Collection
from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore

from adapters.ollama_embeddings import ollama_embeddings
from config import TOP_K_TABLES
from embeddings import calculate_similarity
from few_shot import FewShotCatalog, get_default_few_shot_catalog
from models import SchemaCatalog
from protocols import SchemaRecord
from semantic_layer import SemanticCatalog, SemanticValidationReport

if TYPE_CHECKING:
    from protocols import SchemaRetrievalProvider

COLUMN_GROUP_SIZE = 8
TABLE_DOCUMENT_KINDS = frozenset({"table", "view"})


class SchemaRetriever:
    def __init__(
        self,
        db_catalog: SchemaCatalog | dict[str, dict[str, Any]],
        semantic_catalog: SemanticCatalog | None = None,
        *,
        embedding_model: Embeddings | None = None,
        few_shot_catalog: FewShotCatalog | None = None,
    ):
        """Build an embedding index from a typed or legacy schema catalog."""
        self.semantic_catalog = semantic_catalog
        self.semantic_validation: SemanticValidationReport | None = None
        self.few_shot_catalog = few_shot_catalog
        self.catalog: dict[str, SchemaRecord]
        self.routine_catalog: dict[str, dict[str, Any]] = {}
        if isinstance(db_catalog, SchemaCatalog):
            self.schema_catalog: SchemaCatalog | None = db_catalog
            if semantic_catalog is not None:
                self.semantic_validation = semantic_catalog.validate_against(
                    db_catalog,
                    require_complete=True,
                )
                self.catalog = semantic_catalog.enrich_retriever_catalog(db_catalog)
                self.routine_catalog = semantic_catalog.enrich_routine_catalog(db_catalog)
            else:
                self.catalog = db_catalog.to_retriever_catalog()
            self.relationships = list(db_catalog.relationships)
            self.routines = list(db_catalog.routines)
            if self.few_shot_catalog is None and semantic_catalog is not None:
                self.few_shot_catalog = get_default_few_shot_catalog()
        else:
            if semantic_catalog is not None:
                raise ValueError("Semantic metadata requires a typed SchemaCatalog")
            self.schema_catalog = None
            self.catalog = db_catalog
            self.relationships = []
            self.routines = []
        self.embedding_model: Embeddings = embedding_model or ollama_embeddings
        self.documents: list[Document] = self._build_retrieval_documents()
        self.vector_store = InMemoryVectorStore(self.embedding_model)
        self.cached_embeddings: dict[str, list[float]] = {}
        self.document_embeddings: dict[str, list[float]] = {}
        self._bootstrap_vector_cache()

    def _bootstrap_vector_cache(self) -> None:
        """Embed every searchable document once and retain compatibility caches."""
        print("Initializing schema vector index... (Generating retrieval embeddings)")
        if self.documents:
            vectors = self.embedding_model.embed_documents(
                [document.page_content for document in self.documents]
            )
            if len(vectors) != len(self.documents):
                raise ValueError(
                    "Embedding provider returned a different number of vectors than documents."
                )
            for document, vector in zip(self.documents, vectors, strict=True):
                document_id = str(document.id)
                self.vector_store.store[document_id] = {
                    "id": document_id,
                    "vector": vector,
                    "text": document.page_content,
                    "metadata": document.metadata,
                }
        for stored in self.vector_store.store.values():
            document_id = str(stored["id"])
            vector = list(stored["vector"])
            metadata = dict(stored["metadata"])
            self.document_embeddings[document_id] = vector
            if metadata.get("document_kind") in TABLE_DOCUMENT_KINDS:
                self.cached_embeddings[str(metadata["source_id"])] = vector
        print(f"Successfully cached embeddings for {len(self.documents)} retrieval documents.")

    def _build_retrieval_documents(self) -> list[Document]:
        """Build independently retrievable relation, column, and relationship documents."""
        documents: list[Document] = []
        for relation_name, details in self.catalog.items():
            kind = "view" if details.get("object_type") == "view" else "table"
            documents.append(
                Document(
                    id=f"relation:{relation_name}",
                    page_content=str(details["description"]),
                    metadata={
                        "document_kind": kind,
                        "source_catalog": "schema_catalog",
                        "source_type": "database_relation",
                        "source_id": relation_name,
                        "relations": [relation_name],
                        "schema": details.get("schema"),
                        "table_name": details.get("table_name"),
                    },
                )
            )

        for relation_name, details in self.catalog.items():
            columns = details.get("column_metadata") or details.get("columns", [])
            semantic_metadata = details.get("semantic_metadata") or {}
            semantic_columns = semantic_metadata.get("columns") or {}
            for group_index, start in enumerate(range(0, len(columns), COLUMN_GROUP_SIZE), 1):
                column_group = list(columns[start : start + COLUMN_GROUP_SIZE])
                column_names = [
                    str(column.get("name") if isinstance(column, dict) else column).split(" (", 1)[
                        0
                    ]
                    for column in column_group
                ]
                descriptions = []
                for column in column_group:
                    if isinstance(column, dict):
                        name = str(column.get("name", ""))
                        data_type = str(column.get("data_type", ""))
                        semantic_description = (
                            semantic_columns.get(name, {}).get("description")
                            if isinstance(semantic_columns.get(name), dict)
                            else None
                        )
                        base_description = f"{name} ({data_type})" if data_type else name
                        descriptions.append(
                            f"{base_description}: {semantic_description}"
                            if semantic_description
                            else base_description
                        )
                    else:
                        descriptions.append(str(column))
                group_id = f"column_group:{relation_name}:{group_index}"
                documents.append(
                    Document(
                        id=group_id,
                        page_content=(f"Columns in {relation_name}: " + "; ".join(descriptions)),
                        metadata={
                            "document_kind": "column_group",
                            "source_catalog": "schema_catalog",
                            "source_type": "relation_columns",
                            "source_id": group_id,
                            "source_relation": relation_name,
                            "relations": [relation_name],
                            "columns": column_names,
                            "group_index": group_index,
                        },
                    )
                )

        semantic_relationships = (
            self.semantic_catalog.relationships if self.semantic_catalog is not None else {}
        )
        for relationship in self.relationships:
            constraint_name = relationship.constraint_name
            semantic_entry = next(
                (
                    (semantic_id, metadata)
                    for semantic_id, metadata in semantic_relationships.items()
                    if metadata.constraint_name == constraint_name
                ),
                None,
            )
            source_id = semantic_entry[0] if semantic_entry is not None else constraint_name
            description = (
                semantic_entry[1].description
                if semantic_entry is not None
                else (
                    f"Join {relationship.source_relation} on "
                    f"{', '.join(relationship.source_columns)} to "
                    f"{relationship.target_relation} on "
                    f"{', '.join(relationship.target_columns)}."
                )
            )
            documents.append(
                Document(
                    id=f"relationship:{source_id}",
                    page_content=description,
                    metadata={
                        "document_kind": "relationship",
                        "source_catalog": (
                            "semantic_catalog" if semantic_entry is not None else "schema_catalog"
                        ),
                        "source_type": (
                            "semantic_relationship"
                            if semantic_entry is not None
                            else "database_relationship"
                        ),
                        "source_id": source_id,
                        "constraint_name": constraint_name,
                        "relations": [
                            relationship.source_relation,
                            relationship.target_relation,
                        ],
                        "source_relation": relationship.source_relation,
                        "target_relation": relationship.target_relation,
                        "source_columns": list(relationship.source_columns),
                        "target_columns": list(relationship.target_columns),
                    },
                )
            )

        if self.semantic_catalog is not None:
            for metric_id, metric in sorted(self.semantic_catalog.metrics.items()):
                relations = sorted(
                    {reference.rsplit(".", 1)[0] for reference in metric.column_references}
                )
                aliases = f" Aliases: {', '.join(metric.aliases)}." if metric.aliases else ""
                documents.append(
                    Document(
                        id=f"metric:{metric_id}",
                        page_content=(
                            f"Metric {metric_id}: {metric.description} Expression: "
                            f"{metric.expression}. Grain: {metric.grain}.{aliases}"
                        ),
                        metadata={
                            "document_kind": "metric",
                            "source_catalog": "semantic_catalog",
                            "source_type": "semantic_metric",
                            "source_id": metric_id,
                            "relations": relations,
                            "column_references": list(metric.column_references),
                            "join_path": metric.join_path,
                        },
                    )
                )

        for signature, routine in sorted(self.routine_catalog.items()):
            documents.append(
                Document(
                    id=f"approved_function:{signature}",
                    page_content=str(routine["description"]),
                    metadata={
                        "document_kind": "approved_function",
                        "source_catalog": "semantic_catalog",
                        "source_type": "approved_read_only_function",
                        "source_id": signature,
                        "relations": [],
                        "schema": routine.get("schema"),
                        "routine_name": routine.get("name"),
                        "signature": signature,
                        "result_type": routine.get("result_type"),
                    },
                )
            )

        if self.few_shot_catalog is not None:
            for example in self.few_shot_catalog.examples:
                if not set(example.required_relations).issubset(self.catalog):
                    continue
                searchable_question = example.standalone_question or example.question
                categories = [category.value for category in example.categories]
                documents.append(
                    Document(
                        id=f"few_shot_example:{example.id}",
                        page_content=(
                            f"{searchable_question} {example.description} "
                            f"Categories: {', '.join(categories)}. "
                            f"Tags: {', '.join(example.tags)}."
                        ),
                        metadata={
                            "document_kind": "few_shot_example",
                            "source_catalog": "few_shot_catalog",
                            "source_type": "validated_sql_example",
                            "source_id": example.id,
                            "relations": list(example.required_relations),
                            "relationships": list(example.required_relationships),
                            "join_paths": list(example.required_join_paths),
                            "categories": categories,
                            "expected_output_columns": list(example.expected_output_columns),
                        },
                    )
                )
        return documents

    def retrieve_documents_with_scores(
        self,
        user_query: str,
        top_k: int = TOP_K_TABLES,
        *,
        kinds: Collection[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Rank LangChain documents with deterministic stable tie ordering."""
        if not self.vector_store.store:
            return []
        query_vector = self.embedding_model.embed_query(user_query)
        allowed_kinds = set(kinds) if kinds is not None else None
        scored_documents: list[tuple[Document, float]] = []
        for stored in self.vector_store.store.values():
            metadata = dict(stored["metadata"])
            if allowed_kinds is not None and metadata.get("document_kind") not in allowed_kinds:
                continue
            document = Document(
                id=str(stored["id"]),
                page_content=str(stored["text"]),
                metadata=metadata,
            )
            scored_documents.append(
                (
                    document,
                    calculate_similarity(query_vector, list(stored["vector"])),
                )
            )
        scored_documents.sort(key=lambda item: item[1], reverse=True)
        return scored_documents[:top_k]

    def retrieve_documents(
        self,
        user_query: str,
        top_k: int = TOP_K_TABLES,
        *,
        kinds: Collection[str] | None = None,
    ) -> list[Document]:
        """Return independently retrievable documents at the requested granularity."""
        return [
            document
            for document, _ in self.retrieve_documents_with_scores(
                user_query,
                top_k,
                kinds=kinds,
            )
        ]

    def as_langchain_retriever(
        self,
        *,
        top_k: int = TOP_K_TABLES,
        kinds: Collection[str] | None = None,
    ) -> BaseRetriever:
        """Return a standard LangChain retriever over the indexed documents."""
        search_kwargs: dict[str, Any] = {"k": top_k}
        if kinds is not None:
            allowed_kinds = set(kinds)
            search_kwargs["filter"] = lambda document: (
                document.metadata.get("document_kind") in allowed_kinds
            )
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)

    def retrieve_top_tables(
        self,
        user_query: str,
        top_k: int = TOP_K_TABLES,
    ) -> list[SchemaRecord]:
        """Return ranked table/view records while preserving the public contract."""
        return [
            self.catalog[str(document.metadata["source_id"])]
            for document in self.retrieve_documents(
                user_query,
                top_k,
                kinds=TABLE_DOCUMENT_KINDS,
            )
        ]


if TYPE_CHECKING:

    def _schema_retrieval_contract(value: SchemaRetriever) -> SchemaRetrievalProvider:
        return value


# Quick verification test to run retriever.py directly
if __name__ == "__main__":
    from database import harvest_database_schema
    from semantic_layer import get_default_semantic_catalog

    print("Running end-to-end retrieval validation test...")
    try:
        # 1. Harvest schemas from live PG instance
        catalog = harvest_database_schema()
        # 2. Spin up retriever and build memory cache
        retriever = SchemaRetriever(catalog, get_default_semantic_catalog())
        # 3. Test a query
        test_query = "Who are our top salespeople based on total sales quota?"
        print(f"\nUser Query: '{test_query}'")
        results = retriever.retrieve_top_tables(test_query, top_k=2)
        print("\nTop Matches Isolated:")
        for table in results:
            print(f" -> {table['schema']}.{table['table_name']}")
    except Exception as e:
        print(f"Retrieval Test Failed: {e}")
