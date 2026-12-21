import unittest

from enrichment import ContextEnrichmentEngine


class EnrichmentNormalizationTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
