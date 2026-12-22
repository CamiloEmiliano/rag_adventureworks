"""Structural runtime boundaries for swappable application adapters."""

from collections.abc import Collection, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from models import DatabaseQueryPage, QueryAnalysis, SchemaCatalog

type ChatMessage = dict[str, str]
type SchemaRecord = dict[str, Any]
type DatabaseRow = tuple[Any, ...]
type DatabaseColumns = list[str]
type DatabaseExecutionResult = tuple[DatabaseColumns, list[DatabaseRow]] | tuple[None, str]
type DatabasePageExecutionResult = DatabaseQueryPage | tuple[None, str]
type ChatModelResponse = Mapping[str, Any]
type EmbeddingModelResponse = Mapping[str, Any]


@runtime_checkable
class ChatModelClient(Protocol):
    """Model client capable of producing chat completions."""

    def chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        options: Mapping[str, Any] | None = None,
    ) -> ChatModelResponse:
        """Return a provider response containing a model chat completion."""
        ...


@runtime_checkable
class EmbeddingModelClient(Protocol):
    """Model client capable of producing one prompt embedding."""

    def embeddings(self, *, model: str, prompt: str) -> EmbeddingModelResponse:
        """Return a provider response containing an embedding vector."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Application-level text embedding function."""

    def __call__(self, text: str) -> list[float]:
        """Embed text into a numeric vector."""
        ...


@runtime_checkable
class SimilarityProvider(Protocol):
    """Application-level vector similarity function."""

    def __call__(self, vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
        """Return a normalized similarity score."""
        ...


@runtime_checkable
class ContextEnrichmentProvider(Protocol):
    """Transforms conversational prompts into schema-ready analytics context."""

    def rewrite_conversational_query(
        self,
        current_prompt: str,
        chat_history: list[dict[str, str]],
    ) -> str:
        """Return a standalone request derived from the current prompt and history."""
        ...

    def normalize_business_terms(self, query_text: str) -> str:
        """Normalize accepted business synonyms into canonical analytics terms."""
        ...

    def get_temporal_context(self) -> str:
        """Return dataset-aware temporal guidance."""
        ...

    def fetch_domain_guidance_hints(self, query_text: str) -> str:
        """Return deterministic domain and relationship guidance."""
        ...


@runtime_checkable
class QueryAnalysisProvider(Protocol):
    """Interpret one normalized analytics request into a typed semantic plan."""

    def analyze(
        self,
        *,
        original_query: str,
        normalized_query: str,
    ) -> QueryAnalysis:
        """Return a validated plan while preserving exact caller intent."""
        ...


@runtime_checkable
class SchemaCatalogProvider(Protocol):
    """Source of one validated physical database schema snapshot."""

    def __call__(
        self,
        *,
        include_samples: bool = False,
        max_samples: int = 3,
        approved_read_only_functions: Collection[str] = (),
    ) -> SchemaCatalog:
        """Harvest a typed catalog from the configured database."""
        ...


@runtime_checkable
class SchemaRetrievalProvider(Protocol):
    """Searchable schema adapter consumed by SQL generation orchestration."""

    catalog: dict[str, SchemaRecord]

    def retrieve_top_tables(self, user_query: str, top_k: int) -> list[SchemaRecord]:
        """Return the highest-ranked schema records for a user query."""
        ...


@runtime_checkable
class SqlGenerationProvider(Protocol):
    """Model-backed SQL generation function with schema context."""

    def __call__(
        self,
        enriched_query: str,
        retrieved_tables: list[SchemaRecord],
        full_catalog_tables: list[SchemaRecord] | None = None,
    ) -> str:
        """Generate one schema-scoped SQL statement."""
        ...


@runtime_checkable
class ReadOnlySqlValidator(Protocol):
    """Validator that normalizes one read-only SQL statement."""

    def __call__(self, sql_query: str) -> str:
        """Return normalized SQL or raise for unsafe or malformed input."""
        ...


@runtime_checkable
class SchemaSqlValidator(Protocol):
    """Validator for table, column, CTE, and alias references."""

    def __call__(
        self,
        sql_query: str,
        retrieved_tables: list[SchemaRecord],
        full_catalog_tables: list[SchemaRecord] | None = None,
    ) -> None:
        """Raise when SQL references schema objects outside the catalog."""
        ...


@runtime_checkable
class SemanticSqlValidator(Protocol):
    """Validator for prompt-specific SQL semantics."""

    def __call__(self, enriched_query: str, sql_query: str) -> None:
        """Raise when SQL violates explicit requirements in the enriched query."""
        ...


@runtime_checkable
class DatabaseExecutionProvider(Protocol):
    """Legacy read-only SQL execution boundary with normalized tuples."""

    def __call__(self, sql_query: str) -> DatabaseExecutionResult:
        """Execute validated SQL or return a sanitized failure message."""
        ...


@runtime_checkable
class PagedDatabaseExecutionProvider(Protocol):
    """Bounded SQL execution boundary with independent total-count metadata."""

    def __call__(
        self,
        sql_query: str,
        *,
        offset: int = 0,
        limit: int = 25,
    ) -> DatabasePageExecutionResult:
        """Return one server-limited page or a sanitized failure message."""
        ...


__all__ = [
    "ChatMessage",
    "ChatModelClient",
    "ChatModelResponse",
    "ContextEnrichmentProvider",
    "DatabaseColumns",
    "DatabaseExecutionProvider",
    "DatabaseExecutionResult",
    "DatabasePageExecutionResult",
    "PagedDatabaseExecutionProvider",
    "DatabaseRow",
    "EmbeddingModelClient",
    "EmbeddingModelResponse",
    "EmbeddingProvider",
    "ReadOnlySqlValidator",
    "QueryAnalysisProvider",
    "SchemaCatalogProvider",
    "SchemaRecord",
    "SchemaRetrievalProvider",
    "SchemaSqlValidator",
    "SemanticSqlValidator",
    "SimilarityProvider",
    "SqlGenerationProvider",
]
