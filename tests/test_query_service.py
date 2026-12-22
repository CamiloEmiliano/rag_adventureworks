import unittest
from unittest.mock import Mock, call

from models import DatabaseQueryPage, QueryAnalysis, QueryPayload
from query_service import QueryService
from retry_policy import (
    ModelGenerationError,
    QueryAmbiguityError,
    QueryRetryPolicy,
    SchemaValidationGenerationError,
)


class QueryServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.request = QueryPayload(
            prompt="Compare recent product sales",
            session_id="session-123",
            history=[{"role": "user", "content": "Show revenue"}],
        )
        self.schema = {
            "schema": "sales",
            "table_name": "salesorderheader",
            "columns": ["salesorderid (integer)", "orderdate (timestamp)"],
        }
        self.expanded_schema = {
            "schema": "production",
            "table_name": "product",
            "columns": ["productid (integer)", "name (character varying)"],
        }
        self.retriever = Mock()
        self.retriever.catalog = {
            "sales.salesorderheader": self.schema,
            "production.product": self.expanded_schema,
        }
        self.retriever.retrieve_top_tables.return_value = [self.schema]
        self.generator = Mock(return_value="SELECT salesorderid FROM sales.salesorderheader")
        self.executor = Mock(return_value=(["salesorderid"], [(1,), (2,)]))
        self.enricher = Mock()
        self.enricher.rewrite_conversational_query.return_value = "Show recent product sales"
        self.enricher.normalize_business_terms.return_value = "Show recent product revenue"
        self.enricher.get_temporal_context.return_value = "Temporal context"
        self.enricher.fetch_domain_guidance_hints.return_value = "Domain guidance"
        self.service = QueryService(
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
            base_top_k=5,
            analytics_route="ANALYTICS",
        )

    def test_process_analytics_injects_enrichment_retrieval_and_execution(self) -> None:
        self.executor.return_value = DatabaseQueryPage(
            columns=["salesorderid"],
            rows=[(index,) for index in range(25)],
            total_records=250,
            offset=0,
            limit=25,
        )

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.query_id, "query-123")
        self.assertEqual(response.session_id, "session-123")
        self.assertEqual(response.status, "Query executed successfully.")
        self.assertEqual(response.route, "ANALYTICS")
        self.assertEqual(response.payload["total_records"], 250)
        self.assertEqual(len(response.payload["execution_results"]), 25)
        self.enricher.rewrite_conversational_query.assert_called_once_with(
            current_prompt="Compare recent product sales",
            chat_history=[{"role": "user", "content": "Show revenue"}],
        )
        self.enricher.normalize_business_terms.assert_called_once_with("Show recent product sales")
        self.enricher.fetch_domain_guidance_hints.assert_called_once_with(
            "Show recent product revenue"
        )
        enriched_prompt = (
            "Temporal context\nDomain guidance\n"
            "Normalized User Question: Show recent product revenue"
        )
        self.retriever.retrieve_top_tables.assert_called_once_with(enriched_prompt, top_k=8)
        self.generator.assert_called_once_with(
            enriched_prompt,
            [self.schema],
            full_catalog_tables=[self.schema, self.expanded_schema],
        )
        self.executor.assert_called_once_with(
            "SELECT salesorderid FROM sales.salesorderheader",
            offset=0,
            limit=25,
        )

    def test_process_analytics_uses_structured_plan_for_retrieval_and_generation(self) -> None:
        analysis = QueryAnalysis(
            original_query="Compare recent product sales",
            normalized_query="Show recent product revenue",
            requested_entities=("production.product", "sales.salesorderdetail"),
            requested_metrics=("revenue",),
            dimensions=("product",),
            date_windows=("recent",),
            grouping=("product",),
            ordering=("revenue descending",),
        )
        analyzer = Mock()
        analyzer.analyze.return_value = analysis
        service = QueryService(
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
            query_analyzer=analyzer,
        )

        service.process_analytics(self.request, "query-123")

        analyzer.analyze.assert_called_once_with(
            original_query="Compare recent product sales",
            normalized_query="Show recent product revenue",
        )
        self.retriever.retrieve_top_tables.assert_called_once_with(
            analysis.build_retrieval_query(),
            top_k=8,
        )
        generation_prompt = self.generator.call_args.args[0]
        self.assertIn("Structured Query Analysis", generation_prompt)
        self.assertIn("production.product", generation_prompt)
        self.assertIn("Show recent product revenue", generation_prompt)

    def test_process_analytics_reuses_structured_retrieval_query_on_broader_retry(self) -> None:
        analysis = QueryAnalysis(
            original_query="Compare revenue by territory",
            normalized_query="Compare revenue by territory",
            requested_entities=("sales.salesorderdetail", "sales.salesterritory"),
            requested_metrics=("revenue",),
            dimensions=("territory",),
            grouping=("territory",),
        )
        analyzer = Mock()
        analyzer.analyze.return_value = analysis
        self.generator.side_effect = [RuntimeError("schema context too narrow"), "SELECT 1"]
        self.retriever.retrieve_top_tables.side_effect = [
            [self.schema],
            [self.schema, self.expanded_schema],
        ]
        service = QueryService(
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
            query_analyzer=analyzer,
        )

        service.process_analytics(self.request, "query-123")

        self.assertEqual(
            self.retriever.retrieve_top_tables.call_args_list,
            [
                call(analysis.build_retrieval_query(), top_k=8),
                call(analysis.build_retrieval_query(), top_k=15),
            ],
        )

    def test_process_analytics_clarifies_structured_ambiguity_before_retrieval(self) -> None:
        analyzer = Mock()
        analyzer.analyze.return_value = QueryAnalysis(
            original_query="Show quantity by product",
            normalized_query="Show quantity by product",
            unresolved_ambiguities=(
                "Specify whether quantity means units sold or inventory on hand.",
            ),
        )
        service = QueryService(
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
            query_analyzer=analyzer,
        )
        request = QueryPayload(prompt="Show quantity by product")

        response = service.process_analytics(request, "query-123")

        self.assertEqual(response.status, "Clarification required.")
        self.assertEqual(
            response.payload,
            {"clarification": ("Specify whether quantity means units sold or inventory on hand.")},
        )
        self.retriever.retrieve_top_tables.assert_not_called()
        self.generator.assert_not_called()

    def test_process_analytics_clarifies_ambiguity_without_retrying(self) -> None:
        self.enricher.rewrite_conversational_query.side_effect = QueryAmbiguityError(
            "Specify whether quantity means units sold or inventory on hand."
        )

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "Clarification required.")
        self.assertEqual(
            response.payload,
            {"clarification": "Specify whether quantity means units sold or inventory on hand."},
        )
        self.retriever.retrieve_top_tables.assert_not_called()
        self.generator.assert_not_called()
        self.executor.assert_not_called()

    def test_process_analytics_abstains_when_initial_retrieval_is_empty(self) -> None:
        self.retriever.retrieve_top_tables.return_value = []

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "Insufficient schema context.")
        self.assertEqual(response.payload["execution_error"], "Insufficient schema context.")
        self.generator.assert_not_called()
        self.executor.assert_not_called()

    def test_process_analytics_abstains_when_broader_retrieval_is_empty(self) -> None:
        self.generator.side_effect = ModelGenerationError("first model failure")
        self.retriever.retrieve_top_tables.side_effect = [[self.schema], []]

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "Insufficient schema context.")
        self.generator.assert_called_once()
        self.assertEqual(self.retriever.retrieve_top_tables.call_count, 2)
        self.executor.assert_not_called()

    def test_process_analytics_retries_generation_with_broader_schema(self) -> None:
        self.generator.side_effect = [
            RuntimeError("first schema set was incomplete"),
            "SELECT productid FROM production.product",
        ]
        self.retriever.retrieve_top_tables.side_effect = [
            [self.schema],
            [self.schema, self.expanded_schema],
        ]
        self.executor.return_value = (["productid"], [(1001,)])

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "Query executed successfully.")
        self.assertEqual(
            self.retriever.retrieve_top_tables.call_args_list,
            [
                call(
                    "Temporal context\nDomain guidance\n"
                    "Normalized User Question: Show recent product revenue",
                    top_k=8,
                ),
                call(
                    "Temporal context\nDomain guidance\n"
                    "Normalized User Question: Show recent product revenue",
                    top_k=15,
                ),
            ],
        )
        self.assertEqual(self.generator.call_count, 2)
        self.assertEqual(
            self.generator.call_args_list[1].args[1],
            [self.schema, self.expanded_schema],
        )

    def test_process_analytics_returns_generation_error_after_retry(self) -> None:
        self.generator.side_effect = ModelGenerationError("model failure")

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "SQL Generation Error")
        self.assertIsNone(response.payload["generated_sql"])
        self.assertEqual(response.payload["execution_error"], "SQL generation failed.")
        self.assertEqual(self.generator.call_count, 2)
        self.executor.assert_not_called()

    def test_process_analytics_respects_custom_generation_attempt_limit(self) -> None:
        policy = QueryRetryPolicy(generation_attempt_limit=1)
        service = QueryService(
            schema_retriever=self.retriever,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
            retry_policy=policy,
        )
        self.generator.side_effect = ModelGenerationError("model failure")

        response = service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "SQL Generation Error")
        self.generator.assert_called_once()
        self.retriever.retrieve_top_tables.assert_called_once()
        self.executor.assert_not_called()

    def test_process_analytics_abstains_after_schema_validation_exhaustion(self) -> None:
        self.generator.side_effect = SchemaValidationGenerationError(
            "required join columns remain unavailable"
        )

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "Insufficient schema context.")
        self.assertIsNone(response.payload["generated_sql"])
        self.assertEqual(response.payload["execution_error"], "Insufficient schema context.")
        self.assertEqual(self.generator.call_count, 2)
        self.executor.assert_not_called()

    def test_process_analytics_auto_corrects_database_failure(self) -> None:
        self.generator.side_effect = [
            "SELECT missing FROM sales.salesorderheader",
            "SELECT salesorderid FROM sales.salesorderheader",
        ]
        self.executor.side_effect = [
            (None, "database error"),
            DatabaseQueryPage(
                columns=["salesorderid"],
                rows=[(43659,), (43660,)],
                total_records=48,
                offset=0,
                limit=25,
            ),
        ]

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(
            response.status,
            "Query executed successfully after automatic correction.",
        )
        self.assertTrue(response.payload["auto_corrected"])
        self.assertEqual(response.payload["total_records"], 48)
        self.assertEqual(len(response.payload["execution_results"]), 2)
        self.assertEqual(self.executor.call_count, 2)
        corrective_prompt = self.generator.call_args_list[1].args[0]
        self.assertIn("Failed SQL:", corrective_prompt)
        self.assertIn("SELECT missing FROM sales.salesorderheader", corrective_prompt)

    def test_process_analytics_preserves_corrected_sql_when_correction_execution_fails(
        self,
    ) -> None:
        self.generator.side_effect = ["SELECT broken", "SELECT still_broken"]
        self.executor.side_effect = [
            (None, "first database error"),
            (None, "second database error"),
        ]

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "SQL Execution Error")
        self.assertEqual(response.payload["generated_sql"], "SELECT still_broken")
        self.assertEqual(response.payload["execution_error"], "SQL execution failed.")

    def test_process_analytics_preserves_original_sql_when_correction_generation_fails(
        self,
    ) -> None:
        self.generator.side_effect = ["SELECT broken", RuntimeError("correction failed")]
        self.executor.return_value = (None, "database error")

        response = self.service.process_analytics(self.request, "query-123")

        self.assertEqual(response.status, "SQL Execution Error")
        self.assertEqual(response.payload["generated_sql"], "SELECT broken")
        self.executor.assert_called_once_with("SELECT broken", offset=0, limit=25)

    def test_process_analytics_reports_offline_retriever_after_enrichment(self) -> None:
        service = QueryService(
            schema_retriever=None,
            sql_generator=self.generator,
            database_executor=self.executor,
            context_enricher=self.enricher,
        )

        with self.assertRaisesRegex(RuntimeError, "retrieval index is offline"):
            service.process_analytics(self.request, "query-123")

        self.enricher.rewrite_conversational_query.assert_called_once()
        self.generator.assert_not_called()
        self.executor.assert_not_called()

    def test_process_analytics_propagates_unexpected_executor_failure(self) -> None:
        self.executor.side_effect = RuntimeError("unexpected adapter failure")

        with self.assertRaisesRegex(RuntimeError, "unexpected adapter failure"):
            self.service.process_analytics(self.request, "query-123")


if __name__ == "__main__":
    unittest.main()
