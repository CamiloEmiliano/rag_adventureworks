import unittest
from unittest.mock import patch

import generator
from retry_policy import (
    ModelGenerationError,
    QueryRetryPolicy,
    SchemaValidationGenerationError,
)


class GeneratorSchemaValidationTests(unittest.TestCase):
    def setUp(self):
        self.retrieved_tables = [
            {
                "schema": "sales",
                "table_name": "salesorderdetail",
                "columns": [
                    "salesorderid (integer)",
                    "productid (integer)",
                    "orderqty (smallint)",
                    "unitprice (numeric)",
                    "unitpricediscount (numeric)",
                ],
            },
            {
                "schema": "sales",
                "table_name": "salesorderheader",
                "columns": ["salesorderid (integer)", "orderdate (timestamp)"],
            },
        ]
        self.edge_prompt = (
            "For each sales territory, return the top 3 products by year-over-year "
            "revenue growth from 2012 to 2013. Include product name, territory name, "
            "units sold in 2012 and 2013, revenue in 2012 and 2013, and growth percent. "
            "Treat products with zero 2012 revenue as null growth (not infinity), keep ties "
            "with dense ranking, and only include territory-product pairs with at least 20 "
            "total order lines across both years."
        )

    def test_validate_sql_references_accepts_valid_query(self):
        sql = (
            "SELECT SUM(sod.orderqty) "
            "FROM sales.salesorderdetail sod "
            "JOIN sales.salesorderheader soh ON soh.salesorderid = sod.salesorderid "
            "WHERE soh.orderdate >= DATE '2013-01-01'"
        )

        generator.validate_sql_references(sql, self.retrieved_tables)

    def test_validate_sql_references_rejects_unknown_column(self):
        sql = "SELECT SUM(sod.quantity) FROM sales.salesorderdetail sod"

        with self.assertRaises(ValueError) as err:
            generator.validate_sql_references(sql, self.retrieved_tables)

        self.assertIn("Unknown column reference", str(err.exception))
        self.assertIn("sod.quantity", str(err.exception))

    def test_validate_sql_references_rejects_unknown_table(self):
        sql = "SELECT * FROM sales.salesperson sp"

        with self.assertRaises(ValueError) as err:
            generator.validate_sql_references(sql, self.retrieved_tables)

        self.assertIn("Unknown table reference", str(err.exception))
        self.assertIn("sales.salesperson", str(err.exception))

    def test_validate_sql_references_accepts_schema_and_table_with_same_name(self):
        sql = (
            "SELECT identity.firstname "
            "FROM person.person AS identity "
            "JOIN humanresources.employee AS employee "
            "ON identity.businessentityid = employee.businessentityid"
        )
        tables = self.retrieved_tables + [
            {
                "schema": "person",
                "table_name": "person",
                "columns": ["businessentityid (integer)", "firstname (character varying)"],
            },
            {
                "schema": "humanresources",
                "table_name": "employee",
                "columns": ["businessentityid (integer)"],
            },
        ]

        generator.validate_sql_references(sql, tables)

    def test_validate_sql_references_accepts_extract_from_syntax(self):
        sql = (
            "SELECT SUM(sod.orderqty * sod.unitprice * (1 - sod.unitpricediscount)) "
            "FROM sales.salesorderdetail sod "
            "JOIN sales.salesorderheader soh ON soh.salesorderid = sod.salesorderid "
            "WHERE EXTRACT(YEAR FROM soh.orderdate) = 2013"
        )

        generator.validate_sql_references(sql, self.retrieved_tables)

    def test_validate_sql_references_rejects_undefined_cte_alias(self):
        sql = (
            "WITH revenue_2012 AS ("
            "SELECT p.productid, "
            "SUM(sod.orderqty * sod.unitprice * (1 - sod.unitpricediscount)) AS revenue "
            "FROM sales.salesorderdetail sod "
            "JOIN sales.salesorderheader soh ON sod.salesorderid = soh.salesorderid "
            "WHERE EXTRACT(YEAR FROM soh.orderdate) = 2012 "
            "GROUP BY p.productid"
            ") "
            "SELECT * FROM revenue_2012"
        )

        with self.assertRaises(ValueError) as err:
            generator.validate_sql_references(sql, self.retrieved_tables)

        self.assertIn("Unknown alias reference: p.productid", str(err.exception))

    def test_validate_sql_references_rejects_missing_cte_output_column(self):
        sql = (
            "WITH sales_data AS ("
            "SELECT o.salesorderid, od.productid, "
            "SUM(od.orderqty) AS units_sold_2012 "
            "FROM sales.salesorderheader o "
            "JOIN sales.salesorderdetail od ON o.salesorderid = od.salesorderid "
            "GROUP BY o.salesorderid, od.productid"
            "), growth_data AS ("
            "SELECT salesorderid, productid, 1 AS growth_percent FROM sales_data"
            ") "
            "SELECT sd.growth_percent FROM sales_data sd "
            "JOIN growth_data gd ON sd.productid = gd.productid"
        )

        with self.assertRaises(ValueError) as err:
            generator.validate_sql_references(sql, self.retrieved_tables)

        self.assertIn(
            "Unknown column reference: sd.growth_percent (cte sales_data)", str(err.exception)
        )

    def test_validate_sql_semantics_rejects_missing_requested_measures(self):
        sql = (
            "WITH sales_data AS ("
            "SELECT o.territoryid, od.productid, "
            "SUM(CASE WHEN EXTRACT(YEAR FROM o.orderdate) = 2012 THEN od.orderqty * od.unitprice * (1 - od.unitpricediscount) ELSE 0 END) AS revenue_2012, "
            "SUM(CASE WHEN EXTRACT(YEAR FROM o.orderdate) = 2013 THEN od.orderqty * od.unitprice * (1 - od.unitpricediscount) ELSE 0 END) AS revenue_2013 "
            "FROM sales.salesorderheader o "
            "JOIN sales.salesorderdetail od ON o.salesorderid = od.salesorderid "
            "GROUP BY o.territoryid, od.productid"
            ") "
            "SELECT territoryid, productid, revenue_2012, revenue_2013 FROM sales_data"
        )

        with self.assertRaises(ValueError) as err:
            generator.validate_sql_semantics(self.edge_prompt, sql)

        self.assertIn("units sold", str(err.exception).lower())

    def test_validate_sql_semantics_rejects_zero_coalesced_growth(self):
        sql = (
            "WITH growth_data AS ("
            "SELECT territoryid, productid, revenue_2012, revenue_2013, "
            "COALESCE((revenue_2013 - revenue_2012) / NULLIF(revenue_2012, 0), 0) AS growth_percent "
            "FROM some_cte"
            ") SELECT * FROM growth_data"
        )

        with self.assertRaises(ValueError) as err:
            generator.validate_sql_semantics(self.edge_prompt, sql)

        self.assertIn("null growth", str(err.exception).lower())

    def test_validate_sql_semantics_rejects_revenue_based_order_line_threshold(self):
        sql = (
            "WITH ranked_growth AS ("
            "SELECT territoryid, productid, revenue_2012, revenue_2013, units_sold_2012, units_sold_2013, "
            "(revenue_2013 - revenue_2012) / NULLIF(revenue_2012, 0) AS growth_percent "
            "FROM some_cte"
            ") "
            "SELECT * FROM ranked_growth WHERE (revenue_2012 + revenue_2013) >= 20"
        )

        with self.assertRaises(ValueError) as err:
            generator.validate_sql_semantics(self.edge_prompt, sql)

        self.assertIn("order lines", str(err.exception).lower())

    def test_validate_sql_semantics_rejects_missing_requested_names(self):
        sql = (
            "WITH growth_data AS ("
            "SELECT territoryid, productid, units_sold_2012, units_sold_2013, revenue_2012, revenue_2013, "
            "(revenue_2013 - revenue_2012) / NULLIF(revenue_2012, 0) AS growth_percent, total_order_lines "
            "FROM some_cte"
            ") "
            "SELECT territoryid, productid, units_sold_2012, units_sold_2013, revenue_2012, revenue_2013, growth_percent "
            "FROM growth_data WHERE total_order_lines >= 20"
        )

        with self.assertRaises(ValueError) as err:
            generator.validate_sql_semantics(self.edge_prompt, sql)

        self.assertIn("territory name", str(err.exception).lower())
        self.assertIn("product name", str(err.exception).lower())

    def test_validate_sql_semantics_accepts_compliant_query_shape(self):
        sql = (
            "WITH sales_data AS ("
            "SELECT o.territoryid, od.productid, "
            "SUM(CASE WHEN EXTRACT(YEAR FROM o.orderdate) = 2012 THEN od.orderqty ELSE 0 END) AS units_sold_2012, "
            "SUM(CASE WHEN EXTRACT(YEAR FROM o.orderdate) = 2013 THEN od.orderqty ELSE 0 END) AS units_sold_2013, "
            "SUM(CASE WHEN EXTRACT(YEAR FROM o.orderdate) = 2012 THEN od.orderqty * od.unitprice * (1 - od.unitpricediscount) ELSE 0 END) AS revenue_2012, "
            "SUM(CASE WHEN EXTRACT(YEAR FROM o.orderdate) = 2013 THEN od.orderqty * od.unitprice * (1 - od.unitpricediscount) ELSE 0 END) AS revenue_2013, "
            "COUNT(CASE WHEN EXTRACT(YEAR FROM o.orderdate) IN (2012, 2013) THEN od.salesorderid END) AS total_order_lines "
            "FROM sales.salesorderheader o "
            "JOIN sales.salesorderdetail od ON o.salesorderid = od.salesorderid "
            "GROUP BY o.territoryid, od.productid"
            "), growth_data AS ("
            "SELECT territoryid, productid, units_sold_2012, units_sold_2013, revenue_2012, revenue_2013, "
            "(revenue_2013 - revenue_2012) / NULLIF(revenue_2012, 0) AS growth_percent, total_order_lines "
            "FROM sales_data"
            ") "
            "SELECT territoryid, productid, 'Northwest' AS territory_name, 'Road-150' AS product_name, "
            "units_sold_2012, units_sold_2013, revenue_2012, revenue_2013, growth_percent "
            "FROM growth_data WHERE total_order_lines >= 20"
        )

        generator.validate_sql_semantics(self.edge_prompt, sql)

    @patch("generator.logger.info")
    @patch("generator.PROMPT_CONTEXT_TOKEN_BUDGET", 60)
    @patch("generator.ollama_chat_model.chat")
    def test_generate_postgres_sql_applies_prompt_context_budget(
        self,
        ollama_chat,
        logger_info,
    ) -> None:
        ollama_chat.return_value = {
            "message": {"content": ("SELECT sod.orderqty FROM sales.salesorderdetail sod")}
        }

        generator.generate_postgres_sql(
            "Show sales.salesorderdetail orderqty",
            self.retrieved_tables,
        )

        messages = ollama_chat.call_args.kwargs["messages"]
        self.assertIn("Table: sales.salesorderdetail", messages[0]["content"])
        self.assertNotIn("Table: sales.salesorderheader", messages[0]["content"])
        logger_info.assert_called_once()
        self.assertIn("sales.salesorderheader", logger_info.call_args.args[1])

    @patch(
        "generator.ollama_chat_model.chat",
        side_effect=RuntimeError("ollama is offline"),
    )
    def test_generate_postgres_sql_classifies_model_failure(self, ollama_chat):
        with self.assertRaises(ModelGenerationError) as error:
            generator.generate_postgres_sql("List recent orders", self.retrieved_tables)

        self.assertIn("Ollama interface", str(error.exception))
        self.assertIsInstance(error.exception, RuntimeError)
        ollama_chat.assert_called_once()

    @patch(
        "generator.ollama_chat_model.chat",
        return_value={"message": {"content": "SELECT sod.missing FROM sales.salesorderdetail sod"}},
    )
    def test_generate_postgres_sql_classifies_schema_validation_exhaustion(self, ollama_chat):
        with self.assertRaises(SchemaValidationGenerationError) as error:
            generator.generate_postgres_sql("List recent orders", self.retrieved_tables)

        self.assertIn("schema-invalid SQL", str(error.exception))
        self.assertIsInstance(error.exception, RuntimeError)
        self.assertEqual(ollama_chat.call_count, 3)

    @patch(
        "generator.DEFAULT_QUERY_RETRY_POLICY",
        QueryRetryPolicy(schema_repair_attempt_limit=2),
    )
    @patch(
        "generator.ollama_chat_model.chat",
        return_value={"message": {"content": "SELECT sod.missing FROM sales.salesorderdetail sod"}},
    )
    def test_generate_postgres_sql_uses_shared_schema_repair_budget(self, ollama_chat):
        with self.assertRaises(SchemaValidationGenerationError):
            generator.generate_postgres_sql("List recent orders", self.retrieved_tables)

        self.assertEqual(ollama_chat.call_count, 2)

    def test_clean_llm_output_normalizes_unicode_comparators(self):
        cleaned = generator.clean_llm_output("SELECT * FROM foo WHERE rank ≤ 3 AND score ≥ 10")

        self.assertIn("<=", cleaned)
        self.assertIn(">=", cleaned)


if __name__ == "__main__":
    unittest.main()
