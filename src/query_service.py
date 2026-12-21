"""Application service for the analytics Text-to-SQL workflow."""

from typing import cast

from config import INTENT_ANALYTICS, TOP_K_TABLES
from models import QueryPayload, StandardResponse
from protocols import (
    ContextEnrichmentProvider,
    DatabaseExecutionProvider,
    DatabaseRow,
    SchemaRetrievalProvider,
    SqlGenerationProvider,
)


class QueryService:
    """Coordinate the analytics pipeline through injected runtime adapters."""

    def __init__(
        self,
        *,
        schema_retriever: SchemaRetrievalProvider | None,
        sql_generator: SqlGenerationProvider,
        database_executor: DatabaseExecutionProvider,
        context_enricher: ContextEnrichmentProvider,
        base_top_k: int = TOP_K_TABLES,
        analytics_route: str = INTENT_ANALYTICS,
        result_limit: int = 25,
    ) -> None:
        self.schema_retriever = schema_retriever
        self.sql_generator = sql_generator
        self.database_executor = database_executor
        self.context_enricher = context_enricher
        self.base_top_k = base_top_k
        self.analytics_route = analytics_route
        self.result_limit = result_limit

    def process_analytics(self, request: QueryPayload, query_id: str) -> StandardResponse:
        """Process one analytics request and return the characterized API response."""
        rewritten_query = self.context_enricher.rewrite_conversational_query(
            current_prompt=request.prompt,
            chat_history=request.history or [],
        )
        target_query = self.context_enricher.normalize_business_terms(rewritten_query)
        temporal_context = self.context_enricher.get_temporal_context()
        domain_hints = self.context_enricher.fetch_domain_guidance_hints(target_query)
        enriched_prompt = (
            f"{temporal_context}\n{domain_hints}\nNormalized User Question: {target_query}"
        )

        schema_retriever = self.schema_retriever
        if schema_retriever is None:
            raise RuntimeError("Schema vector retrieval index is offline.")

        base_top_k = max(self.base_top_k, 8)
        matched_schemas = schema_retriever.retrieve_top_tables(
            enriched_prompt,
            top_k=base_top_k,
        )

        try:
            compiled_sql = self.sql_generator(
                enriched_prompt,
                matched_schemas,
                full_catalog_tables=list(schema_retriever.catalog.values()),
            )
        except RuntimeError:
            retry_top_k = max(base_top_k + 7, 15)
            expanded_schemas = schema_retriever.retrieve_top_tables(
                enriched_prompt,
                top_k=retry_top_k,
            )
            try:
                compiled_sql = self.sql_generator(
                    enriched_prompt,
                    expanded_schemas,
                    full_catalog_tables=list(schema_retriever.catalog.values()),
                )
            except RuntimeError:
                return StandardResponse(
                    query_id=query_id,
                    session_id=request.session_id,
                    status="SQL Generation Error",
                    route=self.analytics_route,
                    payload={
                        "generated_sql": None,
                        "execution_error": "SQL generation failed.",
                    },
                )

        columns, data_records = self.database_executor(compiled_sql)
        if columns is None:
            corrective_prompt = (
                f"{enriched_prompt}\n"
                "Previous SQL failed during PostgreSQL compilation/execution. "
                "The query violated execution constraints or failed database validation. "
                "Failed SQL:\n"
                f"{compiled_sql}\n"
                "Regenerate a corrected SQL query that fixes the error and remains "
                "within the provided schemas."
            )
            try:
                corrected_sql = self.sql_generator(
                    corrective_prompt,
                    matched_schemas,
                    full_catalog_tables=list(schema_retriever.catalog.values()),
                )
                retry_columns, retry_records = self.database_executor(corrected_sql)
                if retry_columns is not None:
                    formatted_retry_rows = self._format_rows(
                        retry_columns,
                        cast(list[DatabaseRow], retry_records),
                    )
                    return StandardResponse(
                        query_id=query_id,
                        session_id=request.session_id,
                        status="Query executed successfully after automatic correction.",
                        route=self.analytics_route,
                        payload={
                            "generated_sql": corrected_sql,
                            "execution_results": formatted_retry_rows[: self.result_limit],
                            "total_records": len(formatted_retry_rows),
                            "auto_corrected": True,
                        },
                    )
                compiled_sql = corrected_sql
            except RuntimeError:
                pass

            return StandardResponse(
                query_id=query_id,
                session_id=request.session_id,
                status="SQL Execution Error",
                route=self.analytics_route,
                payload={
                    "generated_sql": compiled_sql,
                    "execution_error": "SQL execution failed.",
                },
            )

        formatted_rows = self._format_rows(
            columns,
            cast(list[DatabaseRow], data_records),
        )
        return StandardResponse(
            query_id=query_id,
            session_id=request.session_id,
            status="Query executed successfully.",
            route=self.analytics_route,
            payload={
                "generated_sql": compiled_sql,
                "execution_results": formatted_rows[: self.result_limit],
                "total_records": len(formatted_rows),
            },
        )

    @staticmethod
    def _format_rows(columns: list[str], rows: list[DatabaseRow]) -> list[dict[str, object]]:
        """Convert database tuples into key-value records for API serialization."""
        return [dict(zip(columns, row, strict=True)) for row in rows]
