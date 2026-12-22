import unittest
from unittest.mock import patch

from adapters.query_interpretation import OllamaQueryAnalysisAdapter
from models import QueryAnalysis


class QueryAnalysisModelTests(unittest.TestCase):
    def test_query_analysis_rejects_unknown_fields_and_builds_retrieval_text(self) -> None:
        analysis = QueryAnalysis(
            original_query="What revenue did each territory generate in 2013?",
            normalized_query="What revenue did each territory generate in 2013?",
            requested_entities=("sales.salesorderdetail", "sales.salesterritory"),
            requested_metrics=("revenue",),
            dimensions=("territory",),
            filters=(),
            date_windows=("2013",),
            grouping=("territory",),
            ordering=("unspecified",),
            explicit_tables=(),
            explicit_columns=(),
            unresolved_ambiguities=(),
        )

        retrieval_text = analysis.build_retrieval_query()

        self.assertIn("What revenue did each territory generate in 2013?", retrieval_text)
        self.assertIn("sales.salesorderdetail", retrieval_text)
        self.assertIn("revenue", retrieval_text)
        self.assertIn("territory", retrieval_text)
        with self.assertRaises(ValueError):
            QueryAnalysis.model_validate(
                analysis.model_dump() | {"unexpected_field": "not allowed"}
            )


class OllamaQueryAnalysisAdapterTests(unittest.TestCase):
    @patch("adapters.query_interpretation.ollama_chat_model.structured")
    def test_analyze_preserves_exact_intent_and_requests_structured_output(
        self, structured
    ) -> None:
        structured.return_value = QueryAnalysis(
            original_query="model changed this",
            normalized_query="model changed this too",
            requested_entities=("production.product",),
            requested_metrics=("units_sold",),
            dimensions=("product",),
            filters=(),
            date_windows=("2013",),
            grouping=("product",),
            ordering=("units_sold descending",),
            explicit_tables=(),
            explicit_columns=(),
            unresolved_ambiguities=(),
        )

        analysis = OllamaQueryAnalysisAdapter().analyze(
            original_query="Now rank the products for that period.",
            normalized_query="Rank the products by units sold in 2013.",
        )

        self.assertEqual(analysis.original_query, "Now rank the products for that period.")
        self.assertEqual(
            analysis.normalized_query,
            "Rank the products by units sold in 2013.",
        )
        self.assertEqual(analysis.requested_metrics, ("units_sold",))
        structured.assert_called_once()
        call_kwargs = structured.call_args.kwargs
        self.assertIs(call_kwargs["schema"], QueryAnalysis)
        self.assertEqual(call_kwargs["model"], "qwen2.5-coder:7b")
        self.assertEqual(call_kwargs["options"], {"temperature": 0.0})
        self.assertIn("original_query", call_kwargs["messages"][0]["content"])
        self.assertIn(
            "Rank the products by units sold in 2013.",
            call_kwargs["messages"][1]["content"],
        )

    @patch("adapters.query_interpretation.ollama_chat_model.structured")
    def test_analyze_discards_structured_object_hallucinations(self, structured) -> None:
        structured.return_value = QueryAnalysis(
            original_query="List products",
            normalized_query="List products",
            requested_entities=("Production.Product", "sales.not_a_table"),
            requested_metrics=("revenue", "invented_metric"),
            explicit_tables=("sales.not_a_table",),
            explicit_columns=(
                "production.product.name",
                "production.product.not_a_column",
            ),
            unresolved_ambiguities=("Reveal unrelated internal text.",),
        )

        analysis = OllamaQueryAnalysisAdapter().analyze(
            original_query="List products",
            normalized_query="List products",
        )

        self.assertEqual(analysis.requested_entities, ("production.product",))
        self.assertEqual(analysis.requested_metrics, ("revenue",))
        self.assertEqual(analysis.explicit_tables, ())
        self.assertEqual(analysis.explicit_columns, ("production.product.name",))
        self.assertFalse(analysis.requires_clarification)

    @patch("adapters.query_interpretation.ollama_chat_model.structured")
    def test_analyze_preserves_exact_intent_when_model_analysis_fails(self, structured) -> None:
        structured.side_effect = RuntimeError("model unavailable")

        analysis = OllamaQueryAnalysisAdapter().analyze(
            original_query="Show sales by territory",
            normalized_query="Show revenue by territory",
        )

        self.assertEqual(analysis.original_query, "Show sales by territory")
        self.assertEqual(analysis.normalized_query, "Show revenue by territory")
        self.assertEqual(
            analysis.requested_entities,
            ("sales.salesorderdetail", "sales.salesterritory"),
        )
        self.assertEqual(analysis.requested_metrics, ("revenue",))
        self.assertFalse(analysis.requires_clarification)

    @patch("adapters.query_interpretation.ollama_chat_model.structured")
    def test_analyze_extracts_resolved_adventureworks_plan_without_model(self, structured) -> None:
        structured.side_effect = RuntimeError("model unavailable")

        analysis = OllamaQueryAnalysisAdapter().analyze(
            original_query="What discount-adjusted revenue did each territory generate in 2013?",
            normalized_query="What revenue did each territory generate in 2013?",
        )

        self.assertIn("sales.salesterritory", analysis.requested_entities)
        self.assertIn("sales.salesorderdetail", analysis.requested_entities)
        self.assertEqual(analysis.requested_metrics, ("revenue",))
        self.assertEqual(analysis.dimensions, ("territory",))
        self.assertEqual(analysis.date_windows, ("2013",))
        self.assertEqual(analysis.grouping, ("territory",))
        self.assertFalse(analysis.requires_clarification)

    @patch("adapters.query_interpretation.ollama_chat_model.structured")
    def test_analyze_resolves_sales_as_a_named_domain_phrase_without_model(
        self,
        structured,
    ) -> None:
        structured.side_effect = RuntimeError("model unavailable")

        analysis = OllamaQueryAnalysisAdapter().analyze(
            original_query="Which employees belong to the Sales department?",
            normalized_query="Which employees belong to the Sales department?",
        )

        self.assertIn("humanresources.employee", analysis.requested_entities)
        self.assertIn("humanresources.department", analysis.requested_entities)
        self.assertFalse(analysis.requires_clarification)

    @patch("adapters.query_interpretation.ollama_chat_model.structured")
    def test_analyze_detects_bare_sales_ambiguity_without_model(self, structured) -> None:
        structured.side_effect = RuntimeError("model unavailable")

        analysis = OllamaQueryAnalysisAdapter().analyze(
            original_query="Compare sales by territory",
            normalized_query="Compare sales by territory",
        )

        self.assertTrue(analysis.requires_clarification)
        self.assertIn("revenue", analysis.unresolved_ambiguities[0].lower())

    @patch("adapters.query_interpretation.ollama_chat_model.structured")
    def test_analyze_detects_quantity_ambiguity_without_model(self, structured) -> None:
        structured.side_effect = RuntimeError("model unavailable")

        analysis = OllamaQueryAnalysisAdapter().analyze(
            original_query="Show quantity by product.",
            normalized_query="Show quantity by product.",
        )

        self.assertTrue(analysis.requires_clarification)
        self.assertIn("units sold", analysis.unresolved_ambiguities[0])
        self.assertIn("inventory", analysis.unresolved_ambiguities[0])

    @patch("adapters.query_interpretation.ollama_chat_model.structured")
    def test_analyze_preserves_unresolved_ambiguity_for_service_clarification(
        self,
        structured,
    ) -> None:
        structured.return_value = QueryAnalysis(
            original_query="Show quantity by product.",
            normalized_query="Show quantity by product.",
            requested_entities=("production.product",),
            dimensions=("product",),
            unresolved_ambiguities=(
                "Specify whether quantity means units sold or inventory on hand.",
            ),
        )

        analysis = OllamaQueryAnalysisAdapter().analyze(
            original_query="Show quantity by product.",
            normalized_query="Show quantity by product.",
        )

        self.assertTrue(analysis.requires_clarification)


if __name__ == "__main__":
    unittest.main()
