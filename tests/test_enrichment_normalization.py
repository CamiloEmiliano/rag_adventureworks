import unittest
from unittest.mock import patch

from enrichment import ContextEnrichmentEngine


class EnrichmentNormalizationTests(unittest.TestCase):
    @patch("enrichment.ollama_chat_model.chat")
    def test_rewrites_follow_up_through_chat_model_adapter(self, chat_model):
        chat_model.return_value = {"message": {"content": "  Show sales by territory.  "}}

        rewritten = ContextEnrichmentEngine.rewrite_conversational_query(
            "Show it by territory",
            [{"role": "user", "content": "Show revenue"}],
        )

        self.assertEqual(rewritten, "Show sales by territory.")
        chat_model.assert_called_once()
        call_kwargs = chat_model.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "qwen2.5-coder:7b")
        self.assertEqual(call_kwargs["options"], {"temperature": 0.0})
        self.assertEqual(call_kwargs["messages"][0]["role"], "user")
        self.assertIn("Show it by territory", call_kwargs["messages"][0]["content"])

    def test_normalizes_common_sales_synonyms(self):
        query = "Top products by line amount and qty with YoY growth"
        normalized = ContextEnrichmentEngine.normalize_business_terms(query)

        self.assertIn("revenue", normalized.lower())
        self.assertIn("quantity", normalized.lower())
        self.assertIn("year over year", normalized.lower())

    def test_preserves_unrelated_queries(self):
        query = "List all departments in research"
        normalized = ContextEnrichmentEngine.normalize_business_terms(query)

        self.assertEqual(query, normalized)

    def test_returns_versioned_join_and_metric_guidance(self):
        guidance = ContextEnrichmentEngine.fetch_domain_guidance_hints(
            "Show revenue by territory for each product"
        )

        self.assertIn("APPROVED JOIN PATH sales_order_fulfillment", guidance)
        self.assertIn("METRIC revenue", guidance)
        self.assertIn("salesorderdetail.orderqty", guidance)
        self.assertIn("salesorderdetail.unitprice", guidance)

    def test_returns_ambiguous_quantity_guidance(self):
        guidance = ContextEnrichmentEngine.fetch_domain_guidance_hints(
            "Compare quantity sold with quantity on hand"
        )

        self.assertIn("AMBIGUOUS TERM quantity", guidance)
        self.assertIn("salesorderdetail.orderqty", guidance)
        self.assertIn("productinventory.quantity", guidance)

    def test_temporal_context_uses_semantic_dataset_bounds(self):
        context = ContextEnrichmentEngine.get_temporal_context()

        self.assertIn("2011-05-31", context)
        self.assertIn("2014-06-30", context)
        self.assertIn("AdventureWorks local demo", context)


if __name__ == "__main__":
    unittest.main()
