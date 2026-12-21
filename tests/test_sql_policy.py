import unittest

from sql_policy import validate_read_only_sql


class SqlAstPolicyTests(unittest.TestCase):
    def test_allows_catalog_relation_cte_and_approved_functions(self) -> None:
        query = (
            "WITH recent AS (SELECT orderid FROM sales.orders) "
            "SELECT COALESCE(MAX(orderid), 0) FROM recent"
        )

        validated = validate_read_only_sql(
            query,
            approved_relations={"sales.orders"},
        )

        self.assertEqual(validated, query)

    def test_allows_common_safe_syntax_rewritten_by_postgres(self) -> None:
        query = (
            "SELECT TRIM(name), OVERLAY(name PLACING 'X' FROM 1 FOR 1), "
            "created_at AT TIME ZONE 'UTC' FROM sales.customer"
        )

        self.assertEqual(validate_read_only_sql(query), query)

    def test_allows_an_explicitly_approved_catalog_view(self) -> None:
        query = "SELECT * FROM reporting.sales_totals"

        self.assertEqual(
            validate_read_only_sql(
                query,
                approved_relations={"reporting.sales_totals"},
            ),
            query,
        )

    def test_allows_an_explicitly_approved_custom_function(self) -> None:
        query = "SELECT analytics.safe_metric(value) FROM sales.orders"

        self.assertEqual(
            validate_read_only_sql(
                query,
                approved_relations={"sales.orders"},
                approved_functions={"analytics.safe_metric(numeric)"},
            ),
            query,
        )

    def test_rejects_unknown_or_unqualified_catalog_relation(self) -> None:
        cases = (
            "SELECT * FROM analytics.unknown_view",
            "SELECT * FROM sales_orders",
        )

        for query in cases:
            with (
                self.subTest(query=query),
                self.assertRaisesRegex(
                    ValueError,
                    "table reference",
                ),
            ):
                validate_read_only_sql(query, approved_relations={"sales.orders"})

    def test_rejects_real_comments_but_allows_comment_markers_in_literals(self) -> None:
        with self.assertRaisesRegex(ValueError, "comments"):
            validate_read_only_sql("SEL/**/ECT 1")

        query = "SELECT 'literal -- and /* markers */ are data' AS description"
        self.assertEqual(validate_read_only_sql(query), query)

    def test_rejects_stored_procedure_call(self) -> None:
        with self.assertRaisesRegex(ValueError, "SELECT/WITH"):
            validate_read_only_sql("CALL analytics.refresh_report()")

    def test_rejects_locking_select(self) -> None:
        with self.assertRaisesRegex(ValueError, "read-only"):
            validate_read_only_sql("SELECT * FROM sales.orders FOR UPDATE")

    def test_rejects_unapproved_schema_qualified_function(self) -> None:
        cases = (
            "SELECT public.pg_sleep(1)",
            "SELECT pg_catalog.pg_sleep(1)",
            "SELECT analytics.unknown_metric(1)",
        )

        for query in cases:
            with self.subTest(query=query), self.assertRaisesRegex(ValueError, "function"):
                validate_read_only_sql(query)


if __name__ == "__main__":
    unittest.main()
