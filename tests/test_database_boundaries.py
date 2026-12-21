import unittest
from unittest.mock import Mock, call, patch

import psycopg2

import config
import database


class DatabaseHostConfigurationTests(unittest.TestCase):
    def test_parse_host_allowlist_normalizes_and_deduplicates_values(self) -> None:
        self.assertEqual(
            config.parse_host_allowlist(" postgres, DB.INTERNAL,postgres "),
            {"postgres", "db.internal"},
        )

    def test_parse_host_allowlist_returns_empty_set_for_missing_value(self) -> None:
        self.assertEqual(config.parse_host_allowlist(None), set())
        self.assertEqual(config.parse_host_allowlist(""), set())

    def test_compatibility_settings_preserve_string_port(self) -> None:
        self.assertIsInstance(config.DB_PORT, str)
        self.assertEqual(config.DB_PARAMS["port"], config.DB_PORT)


class DatabaseConnectionTests(unittest.TestCase):
    @patch("database.psycopg2.connect")
    def test_get_db_connection_uses_configured_parameters(self, connect) -> None:
        connection = Mock()
        connect.return_value = connection

        result = database.get_db_connection()

        self.assertIs(result, connection)
        connect.assert_called_once_with(**database.DB_PARAMS)

    @patch("database.psycopg2.connect")
    def test_get_db_connection_hides_operational_error_details(self, connect) -> None:
        source_error = psycopg2.OperationalError("password and host details")
        connect.side_effect = source_error

        with self.assertRaisesRegex(RuntimeError, "Database connection failure") as error:
            database.get_db_connection()

        self.assertIs(error.exception.__cause__, source_error)
        self.assertNotIn("password and host details", str(error.exception))


class DatabaseSchemaHarvestTests(unittest.TestCase):
    @patch("database.get_db_connection")
    def test_harvest_database_schema_builds_catalog_and_closes_resources(
        self, get_db_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection
        cursor.fetchall.side_effect = [
            [("humanresources", "department"), ("sales", "salesorderheader")],
            [("departmentid", "integer"), ("name", "character varying")],
            [("salesorderid", "integer"), ("orderdate", "timestamp")],
        ]

        catalog = database.harvest_database_schema()

        self.assertEqual(
            catalog,
            {
                "humanresources.department": {
                    "schema": "humanresources",
                    "table_name": "department",
                    "columns": [
                        "departmentid (integer)",
                        "name (character varying)",
                    ],
                    "description": (
                        "Table humanresources.department containing columns: "
                        "departmentid, name. This table belongs to the business "
                        "domain of humanresources."
                    ),
                },
                "sales.salesorderheader": {
                    "schema": "sales",
                    "table_name": "salesorderheader",
                    "columns": [
                        "salesorderid (integer)",
                        "orderdate (timestamp)",
                    ],
                    "description": (
                        "Table sales.salesorderheader containing columns: "
                        "salesorderid, orderdate. This table belongs to the business "
                        "domain of sales."
                    ),
                },
            },
        )
        self.assertIn("information_schema.tables", cursor.execute.call_args_list[0].args[0])
        self.assertEqual(
            cursor.execute.call_args_list[1].args[1],
            ("humanresources", "department"),
        )
        self.assertEqual(
            cursor.execute.call_args_list[2].args[1],
            ("sales", "salesorderheader"),
        )
        cursor.close.assert_called_once_with()
        connection.close.assert_called_once_with()


class DatabaseExecutionTests(unittest.TestCase):
    @patch("database.get_db_connection")
    def test_execute_query_returns_columns_and_rows_in_read_only_session(
        self, get_db_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.description = [("departmentid",), ("name",)]
        cursor.fetchall.return_value = [(1, "Engineering")]
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = database.execute_query("SELECT departmentid, name FROM humanresources.department;")

        self.assertEqual(result, (["departmentid", "name"], [(1, "Engineering")]))
        connection.set_session.assert_called_once_with(readonly=True, autocommit=False)
        self.assertEqual(
            cursor.execute.call_args_list,
            [
                call("SET LOCAL statement_timeout = %s", (1000,)),
                call("SELECT departmentid, name FROM humanresources.department"),
            ],
        )
        cursor.fetchall.assert_called_once_with()
        connection.rollback.assert_called_once_with()
        cursor.close.assert_called_once_with()
        connection.close.assert_called_once_with()

    @patch("database.get_db_connection")
    def test_execute_query_rejects_invalid_sql_before_connecting(self, get_db_connection) -> None:
        result = database.execute_query("SELECT 1; DROP TABLE sales.salesorderheader")

        self.assertEqual(result, (None, "Only a single SQL statement is allowed."))
        get_db_connection.assert_not_called()

    @patch("database.get_db_connection")
    def test_execute_query_handles_statement_without_result_set(self, get_db_connection) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.description = None
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = database.execute_query("SELECT 1")

        self.assertEqual(result, ([], []))
        cursor.fetchall.assert_not_called()
        connection.rollback.assert_called_once_with()
        cursor.close.assert_called_once_with()
        connection.close.assert_called_once_with()

    @patch("database.logger.warning")
    @patch("database.get_db_connection")
    def test_execute_query_rolls_back_and_hides_database_error(
        self, get_db_connection, warning
    ) -> None:
        connection = Mock()
        cursor = Mock()
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection
        cursor.execute.side_effect = [None, RuntimeError("sensitive database detail")]

        result = database.execute_query("SELECT 1")

        self.assertEqual(result, (None, "Database query failed."))
        connection.rollback.assert_called_once_with()
        cursor.close.assert_called_once_with()
        connection.close.assert_called_once_with()
        warning.assert_called_once_with("Database query execution failed", exc_info=True)


if __name__ == "__main__":
    unittest.main()
