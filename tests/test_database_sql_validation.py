import unittest

import database
from database import validate_sql_query


class DatabaseSqlValidationTests(unittest.TestCase):
    def test_allows_read_only_select_statement(self):
        query = "SELECT name FROM humanresources.department LIMIT 5"
        self.assertEqual(validate_sql_query(query), query)

    def test_allows_single_statement_with_trailing_semicolon(self):
        query = "SELECT name FROM humanresources.department LIMIT 5;"
        self.assertEqual(
            validate_sql_query(query),
            "SELECT name FROM humanresources.department LIMIT 5",
        )

    def test_rejects_overlong_read_only_statement(self):
        with self.assertRaisesRegex(ValueError, "maximum permitted length"):
            validate_sql_query("SELECT " + ("x" * database.DB_MAX_QUERY_LENGTH))

    def test_rejects_dml_statements(self):
        with self.assertRaises(ValueError):
            validate_sql_query("UPDATE sales.salesorderheader SET status = 3")

    def test_rejects_multiple_statements(self):
        with self.assertRaises(ValueError):
            validate_sql_query("SELECT 1; DROP TABLE sales.salesorderheader")

    def test_allows_read_only_query_with_cte_and_approved_functions(self):
        query = (
            "WITH recent AS (SELECT customerid FROM sales.salesorderheader) "
            "SELECT COALESCE(customerid, 0) FROM recent"
        )
        self.assertEqual(validate_sql_query(query), query)

    def test_rejects_data_modifying_cte(self):
        with self.assertRaisesRegex(ValueError, "read-only"):
            validate_sql_query(
                "WITH changed AS (DELETE FROM sales.salesorderheader RETURNING salesorderid) "
                "SELECT * FROM changed"
            )

    def test_rejects_select_into(self):
        with self.assertRaisesRegex(ValueError, "read-only"):
            validate_sql_query("SELECT 1 INTO temporary_result")

    def test_rejects_parser_invalid_statement_with_unicode_confusable(self):
        with self.assertRaisesRegex(ValueError, "valid PostgreSQL"):
            validate_sql_query("SELECT name FROM humanresources.department WHERE name ＝ 'Sales'")

    def test_rejects_unapproved_side_effecting_function(self):
        with self.assertRaisesRegex(ValueError, "function"):
            validate_sql_query("SELECT pg_sleep(1)")


if __name__ == "__main__":
    unittest.main()
