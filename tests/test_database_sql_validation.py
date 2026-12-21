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


if __name__ == "__main__":
    unittest.main()
