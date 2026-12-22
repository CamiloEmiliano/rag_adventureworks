"""Application service for the analytics Text-to-SQL workflow."""

from typing import Any, cast

from config import DB_DEFAULT_PAGE_SIZE, INTENT_ANALYTICS, TOP_K_TABLES
from models import DatabaseQueryPage, QueryAnalysis, QueryPayload, StandardResponse
from protocols import (
    ContextEnrichmentProvider,
    DatabasePageExecutionResult,
    DatabaseRow,
    PagedDatabaseExecutionProvider,
    QueryAnalysisProvider,
    SchemaRecord,
    SchemaRetrievalProvider,
    SqlGenerationProvider,
)
from retry_policy import (
    DEFAULT_QUERY_RETRY_POLICY,
    QueryAmbiguityError,
    QueryFailureKind,
    QueryRetryPolicy,
    RetryAction,
    RetryStage,
)


class QueryService:
    """Coordinate the analytics pipeline through injected runtime adapters."""

    def __init__(
        self,
        *,
        schema_retriever: SchemaRetrievalProvider | None,
        sql_generator: SqlGenerationProvider,
        database_executor: PagedDatabaseExecutionProvider,
        context_enricher: ContextEnrichmentProvider,
        query_analyzer: QueryAnalysisProvider | None = None,
        base_top_k: int = TOP_K_TABLES,
        analytics_route: str = INTENT_ANALYTICS,
        result_limit: int = DB_DEFAULT_PAGE_SIZE,
        retry_policy: QueryRetryPolicy | None = None,
    ) -> None:
        self.schema_retriever = schema_retriever
        self.sql_generator = sql_generator
        self.database_executor = database_executor
        self.context_enricher = context_enricher
        self.query_analyzer = query_analyzer
        self.base_top_k = base_top_k
        self.analytics_route = analytics_route
        self.result_limit = result_limit
        self.retry_policy = retry_policy or DEFAULT_QUERY_RETRY_POLICY

    def process_analytics(self, request: QueryPayload, query_id: str) -> StandardResponse:
        """Process one analytics request under explicit retry and terminal-state policy."""
        try:
            enriched_prompt, retrieval_query = self._build_query_context(request)
        except QueryAmbiguityError as error:
            decision = self.retry_policy.decide(
                QueryFailureKind.AMBIGUITY,
                stage=RetryStage.RETRIEVAL,
            )
            if decision.action is RetryAction.CLARIFY:
                return self._clarification_response(request, query_id, error.clarification)
            raise

        schema_retriever = self.schema_retriever
        if schema_retriever is None:
            raise RuntimeError("Schema vector retrieval index is offline.")

        initial_top_k = self.retry_policy.initial_top_k(self.base_top_k)
        matched_schemas = schema_retriever.retrieve_top_tables(
            retrieval_query,
            top_k=initial_top_k,
        )
        compiled_sql, failure_kind = self._generate_sql_with_policy(
            enriched_prompt,
            retrieval_query,
            initial_top_k,
            matched_schemas,
            schema_retriever,
        )
        if compiled_sql is None:
            return self._generation_failure_response(
                request,
                query_id,
                failure_kind or QueryFailureKind.TERMINAL_EXHAUSTION,
            )

        page_result = self._execute_page(compiled_sql)
        if isinstance(page_result, DatabaseQueryPage):
            return self._success_response(request, query_id, compiled_sql, page_result)

        execution_decision = self.retry_policy.decide(
            QueryFailureKind.SQL_EXECUTION,
            stage=RetryStage.EXECUTION,
            correction_attempts=0,
        )
        if execution_decision.action is not RetryAction.RETRY_CORRECTED_SQL:
            return self._execution_failure_response(request, query_id, compiled_sql)

        corrective_prompt = self._build_corrective_prompt(enriched_prompt, compiled_sql)
        try:
            corrected_sql = self.sql_generator(
                corrective_prompt,
                matched_schemas,
                full_catalog_tables=list(schema_retriever.catalog.values()),
            )
        except RuntimeError as error:
            self.retry_policy.decide(
                self.retry_policy.classify_generation_error(error),
                stage=RetryStage.CORRECTION,
                generation_attempts=1,
                correction_attempts=1,
            )
            return self._execution_failure_response(request, query_id, compiled_sql)

        corrected_page_result = self._execute_page(corrected_sql)
        if isinstance(corrected_page_result, DatabaseQueryPage):
            return self._corrected_success_response(
                request,
                query_id,
                corrected_sql,
                corrected_page_result,
            )

        self.retry_policy.decide(
            QueryFailureKind.SQL_EXECUTION,
            stage=RetryStage.EXECUTION,
            correction_attempts=1,
        )
        return self._execution_failure_response(request, query_id, corrected_sql)

    def _build_query_context(self, request: QueryPayload) -> tuple[str, str]:
        """Resolve one request into generation context and one retrieval query."""
        rewritten_query = self.context_enricher.rewrite_conversational_query(
            current_prompt=request.prompt,
            chat_history=request.history or [],
        )
        normalized_query = self.context_enricher.normalize_business_terms(rewritten_query)

        analysis: QueryAnalysis | None = None
        if self.query_analyzer is not None:
            analysis = self.query_analyzer.analyze(
                original_query=request.prompt,
                normalized_query=normalized_query,
            )
            if analysis.requires_clarification:
                raise QueryAmbiguityError(" ".join(analysis.unresolved_ambiguities))

        temporal_context = self.context_enricher.get_temporal_context()
        domain_hints = self.context_enricher.fetch_domain_guidance_hints(normalized_query)
        enriched_prompt = (
            f"{temporal_context}\n{domain_hints}\nNormalized User Question: {normalized_query}"
        )
        if analysis is None:
            return enriched_prompt, enriched_prompt

        enriched_prompt = (
            f"{enriched_prompt}\nStructured Query Analysis:\n{analysis.model_dump_json()}"
        )
        return enriched_prompt, analysis.build_retrieval_query()

    def _generate_sql_with_policy(
        self,
        enriched_prompt: str,
        retrieval_query: str,
        initial_top_k: int,
        initial_schemas: list[SchemaRecord],
        schema_retriever: SchemaRetrievalProvider,
    ) -> tuple[str | None, QueryFailureKind | None]:
        """Generate once or broaden retrieval once according to the retry policy."""
        schema_candidates = initial_schemas
        for attempt_number in range(1, self.retry_policy.generation_attempt_limit + 1):
            if not self.retry_policy.has_sufficient_schema(len(schema_candidates)):
                decision = self.retry_policy.decide(
                    QueryFailureKind.RETRIEVAL_INSUFFICIENCY,
                    stage=RetryStage.RETRIEVAL,
                )
                if decision.action is RetryAction.ABSTAIN:
                    return None, QueryFailureKind.RETRIEVAL_INSUFFICIENCY
                return None, QueryFailureKind.TERMINAL_EXHAUSTION

            try:
                return (
                    self.sql_generator(
                        enriched_prompt,
                        schema_candidates,
                        full_catalog_tables=list(schema_retriever.catalog.values()),
                    ),
                    None,
                )
            except RuntimeError as error:
                failure_kind = self.retry_policy.classify_generation_error(error)
                decision = self.retry_policy.decide(
                    failure_kind,
                    stage=RetryStage.GENERATION,
                    generation_attempts=attempt_number,
                )
                if decision.action is not RetryAction.RETRY_WITH_BROADER_RETRIEVAL:
                    return None, failure_kind
                schema_candidates = schema_retriever.retrieve_top_tables(
                    retrieval_query,
                    top_k=self.retry_policy.expanded_top_k(initial_top_k),
                )
        return None, QueryFailureKind.TERMINAL_EXHAUSTION

    def _execute_page(self, sql_query: str) -> DatabasePageExecutionResult:
        """Execute one bounded page and normalize legacy tuple test adapters."""
        raw_result = cast(
            Any,
            self.database_executor(
                sql_query,
                offset=0,
                limit=self.result_limit,
            ),
        )
        if isinstance(raw_result, DatabaseQueryPage):
            return raw_result
        if isinstance(raw_result, tuple) and len(raw_result) == 2:
            columns, rows_or_error = raw_result
            if columns is None:
                return None, cast(str, rows_or_error)
            rows = cast(list[DatabaseRow], rows_or_error)
            return DatabaseQueryPage(
                columns=columns,
                rows=rows[: self.result_limit],
                total_records=len(rows),
                offset=0,
                limit=self.result_limit,
            )
        raise TypeError("Database execution adapter returned an unsupported result type")

    @staticmethod
    def _build_corrective_prompt(enriched_prompt: str, compiled_sql: str) -> str:
        """Build the characterized one-pass database correction prompt."""
        return (
            f"{enriched_prompt}\n"
            "Previous SQL failed during PostgreSQL compilation/execution. "
            "The query violated execution constraints or failed database validation. "
            "Failed SQL:\n"
            f"{compiled_sql}\n"
            "Regenerate a corrected SQL query that fixes the error and remains "
            "within the provided schemas."
        )

    def _clarification_response(
        self,
        request: QueryPayload,
        query_id: str,
        clarification: str,
    ) -> StandardResponse:
        """Return one clarification without generating or executing SQL."""
        return StandardResponse(
            query_id=query_id,
            session_id=request.session_id,
            status="Clarification required.",
            route=self.analytics_route,
            payload={"clarification": clarification},
        )

    def _generation_failure_response(
        self,
        request: QueryPayload,
        query_id: str,
        failure_kind: QueryFailureKind,
    ) -> StandardResponse:
        """Return a sanitized terminal response for bounded generation failure."""
        if failure_kind in {
            QueryFailureKind.RETRIEVAL_INSUFFICIENCY,
            QueryFailureKind.SCHEMA_VALIDATION,
        }:
            return StandardResponse(
                query_id=query_id,
                session_id=request.session_id,
                status="Insufficient schema context.",
                route=self.analytics_route,
                payload={
                    "generated_sql": None,
                    "execution_error": "Insufficient schema context.",
                },
            )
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

    def _execution_failure_response(
        self,
        request: QueryPayload,
        query_id: str,
        compiled_sql: str,
    ) -> StandardResponse:
        """Return the characterized sanitized execution failure response."""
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

    def _success_response(
        self,
        request: QueryPayload,
        query_id: str,
        compiled_sql: str,
        page: DatabaseQueryPage,
    ) -> StandardResponse:
        """Return the standard successful execution response."""
        formatted_rows = self._format_rows(page.columns, page.rows)
        return StandardResponse(
            query_id=query_id,
            session_id=request.session_id,
            status="Query executed successfully.",
            route=self.analytics_route,
            payload={
                "generated_sql": compiled_sql,
                "execution_results": formatted_rows,
                "total_records": page.total_records,
            },
        )

    def _corrected_success_response(
        self,
        request: QueryPayload,
        query_id: str,
        corrected_sql: str,
        page: DatabaseQueryPage,
    ) -> StandardResponse:
        """Return the characterized successful auto-correction response."""
        formatted_rows = self._format_rows(page.columns, page.rows)
        return StandardResponse(
            query_id=query_id,
            session_id=request.session_id,
            status="Query executed successfully after automatic correction.",
            route=self.analytics_route,
            payload={
                "generated_sql": corrected_sql,
                "execution_results": formatted_rows,
                "total_records": page.total_records,
                "auto_corrected": True,
            },
        )

    @staticmethod
    def _format_rows(columns: list[str], rows: list[DatabaseRow]) -> list[dict[str, object]]:
        """Convert database tuples into key-value records for API serialization."""
        return [dict(zip(columns, row, strict=True)) for row in rows]
