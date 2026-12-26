import unittest
from unittest.mock import Mock, call, patch

import psycopg2

import config
import database
from models import RelationKind, RoutineKind


class DatabaseHostConfigurationTests(unittest.TestCase):
    def test_parse_host_allowlist_normalizes_and_deduplicates_values(self) -> None:
        self.assertEqual(
            config.parse_host_allowlist(" postgres, DB.INTERNAL,postgres "),
            {"postgres", "db.internal"},
        )

    def test_parse_host_allowlist_returns_empty_set_for_missing_value(self) -> None:
        self.assertEqual(config.parse_host_allowlist(None), set())
        self.assertEqual(config.parse_host_allowlist(""), set())

    def test_compatibility_settings_preserve_database_exports(self) -> None:
        self.assertIsInstance(config.DB_PORT, str)
        self.assertEqual(config.DB_PARAMS["port"], config.DB_PORT)
        self.assertEqual(config.DB_USER, "adventureworks_readonly")
        self.assertEqual(config.DB_PSWD, "runtime-password")
        self.assertEqual(config.DB_PARAMS["user"], config.DB_USER)
        self.assertEqual(config.DB_PARAMS["password"], config.DB_PSWD)
        self.assertGreater(config.DB_POOL_MIN_SIZE, 0)
        self.assertGreaterEqual(config.DB_POOL_MAX_SIZE, config.DB_POOL_MIN_SIZE)
        self.assertGreater(config.DB_MAX_QUERY_LENGTH, 0)
        self.assertGreater(config.DB_MAX_RESULT_ROWS, 0)
        self.assertLessEqual(config.DB_DEFAULT_PAGE_SIZE, config.DB_MAX_RESULT_ROWS)
        self.assertEqual(config.PROMPT_CONTEXT_TOKEN_BUDGET, 6_000)


class DatabaseConnectionTests(unittest.TestCase):
    @patch("database.initialize_connection_pool")
    def test_get_db_connection_borrows_from_initialized_pool(self, initialize_pool) -> None:
        connection = Mock()
        pool = Mock()
        pool.getconn.return_value = connection
        initialize_pool.return_value = pool

        result = database.get_db_connection()

        self.assertIs(result, connection)
        pool.getconn.assert_called_once_with()

    @patch("database.psycopg2_pool.ThreadedConnectionPool")
    def test_initialize_connection_pool_uses_configured_sizes_and_parameters(
        self, thread_pool
    ) -> None:
        pool = Mock()
        thread_pool.return_value = pool

        with patch.object(database, "_connection_pool", None):
            first = database.initialize_connection_pool()
            second = database.initialize_connection_pool()

        self.assertIs(first, pool)
        self.assertIs(second, pool)
        thread_pool.assert_called_once_with(
            database.DB_POOL_MIN_SIZE,
            database.DB_POOL_MAX_SIZE,
            **database.DB_PARAMS,
        )

    @patch("database.psycopg2_pool.ThreadedConnectionPool")
    def test_get_db_connection_hides_operational_error_details(self, thread_pool) -> None:
        source_error = psycopg2.OperationalError("password and host details")
        thread_pool.side_effect = source_error

        with patch.object(database, "_connection_pool", None):
            with self.assertRaisesRegex(RuntimeError, "Database connection failure") as error:
                database.get_db_connection()

        self.assertIs(error.exception.__cause__, source_error)
        self.assertNotIn("password and host details", str(error.exception))

    def test_release_db_connection_returns_or_discards_borrowed_session(self) -> None:
        pool = Mock()
        connection = Mock()

        with patch.object(database, "_connection_pool", pool):
            database.release_db_connection(connection)
            database.release_db_connection(connection, discard=True)

        self.assertEqual(connection.rollback.call_count, 1)
        connection.set_session.assert_called_once_with(
            readonly=True,
            autocommit=False,
            isolation_level="READ COMMITTED",
        )
        self.assertEqual(
            pool.putconn.call_args_list,
            [call(connection, close=False), call(connection, close=True)],
        )

    def test_release_untracked_connection_closes_directly(self) -> None:
        pool = Mock()
        pool.putconn.side_effect = RuntimeError("unkeyed connection")
        connection = Mock()

        with patch.object(database, "_connection_pool", pool):
            database.release_db_connection(connection)

        connection.close.assert_called_once_with()

    def test_close_connection_pool_closes_all_and_resets_lazy_pool(self) -> None:
        pool = Mock()

        with patch.object(database, "_connection_pool", pool):
            database.close_connection_pool()
            self.assertIsNone(database._connection_pool)

        pool.closeall.assert_called_once_with()


class DatabaseSchemaHarvestTests(unittest.TestCase):
    @staticmethod
    def build_rich_metadata_rows() -> list[list[tuple]]:
        relation_rows = [
            (
                "sales",
                "employee_order_summary",
                "v",
                "Employee order totals by year.",
                None,
                "employeeid",
                1,
                "integer",
                "int4",
                True,
                None,
                None,
            ),
            (
                "humanresources",
                "employee",
                "r",
                "Employment records.",
                8,
                "nationalidnumber",
                2,
                "character varying(15)",
                "varchar",
                False,
                None,
                8,
            ),
            (
                "person",
                "person",
                "r",
                "Business entities representing people.",
                50,
                "businessentityid",
                1,
                "integer",
                "int4",
                False,
                None,
                50,
            ),
            (
                "humanresources",
                "employee",
                "r",
                "Employment records.",
                8,
                "jobtitle",
                3,
                "character varying(100)",
                "varchar",
                False,
                None,
                7,
            ),
            (
                "humanresources",
                "employee",
                "r",
                "Employment records.",
                8,
                "businessentityid",
                1,
                "integer",
                "int4",
                False,
                None,
                8,
            ),
        ]
        constraint_rows = [
            (
                "humanresources",
                "employee",
                "employee_pkey",
                "p",
                ["businessentityid"],
                None,
                None,
                [],
                "PRIMARY KEY (businessentityid)",
                True,
                False,
                False,
                None,
                None,
                None,
            ),
            (
                "humanresources",
                "employee",
                "employee_businessentityid_fkey",
                "f",
                ["businessentityid"],
                "person",
                "person",
                ["businessentityid"],
                "FOREIGN KEY (businessentityid) REFERENCES person.person(businessentityid)",
                True,
                False,
                False,
                "a",
                "a",
                "s",
            ),
            (
                "humanresources",
                "employee",
                "employee_jobtitle_check",
                "c",
                ["jobtitle"],
                None,
                None,
                [],
                "CHECK (jobtitle <> '')",
                True,
                False,
                False,
                None,
                None,
                None,
            ),
            (
                "humanresources",
                "employee",
                "employee_nationalidnumber_key",
                "u",
                ["nationalidnumber"],
                None,
                None,
                [],
                "UNIQUE (nationalidnumber)",
                True,
                False,
                False,
                None,
                None,
                None,
            ),
            (
                "person",
                "person",
                "person_pkey",
                "p",
                ["businessentityid"],
                None,
                None,
                [],
                "PRIMARY KEY (businessentityid)",
                True,
                False,
                False,
                None,
                None,
                None,
            ),
        ]
        index_rows = [
            (
                "humanresources",
                "employee",
                "employee_jobtitle_idx",
                False,
                False,
                True,
                True,
                ["jobtitle"],
                "CREATE INDEX employee_jobtitle_idx ON humanresources.employee (jobtitle)",
                None,
            ),
            (
                "humanresources",
                "employee",
                "employee_pkey",
                True,
                True,
                True,
                True,
                ["businessentityid"],
                "CREATE UNIQUE INDEX employee_pkey ON humanresources.employee (businessentityid)",
                None,
            ),
        ]
        routine_rows = [
            (
                "sales",
                "get_order_total",
                "f",
                "order_id integer",
                "numeric",
                "sql",
                "i",
                "s",
                False,
                "CREATE FUNCTION sales.get_order_total(integer) RETURNS numeric AS "
                "'SELECT sum(totaldue) FROM sales.salesorderheader WHERE salesorderid = $1' "
                "LANGUAGE SQL IMMUTABLE",
            ),
            (
                "sales",
                "refresh_order_totals",
                "p",
                "",
                "void",
                "plpgsql",
                "v",
                "u",
                True,
                "CREATE PROCEDURE sales.refresh_order_totals() AS "
                "'BEGIN UPDATE work SET x = 1; END'",
            ),
        ]
        return [relation_rows, constraint_rows, index_rows, routine_rows]

    @patch("database.release_db_connection")
    @patch("database.get_db_connection")
    def test_harvest_database_schema_builds_deterministic_catalog_and_releases_resources(
        self, get_db_connection, release_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection
        cursor.fetchall.side_effect = self.build_rich_metadata_rows()

        catalog = database.harvest_database_schema(
            approved_read_only_functions={"sales.get_order_total(order_id integer)"}
        )

        self.assertEqual(
            list(catalog.relations),
            [
                "humanresources.employee",
                "person.person",
                "sales.employee_order_summary",
            ],
        )
        employee = catalog.relations["humanresources.employee"]
        self.assertEqual(employee.object_type, RelationKind.TABLE)
        self.assertEqual(employee.primary_key, ["businessentityid"])
        self.assertEqual(
            [column.name for column in employee.columns],
            ["businessentityid", "nationalidnumber", "jobtitle"],
        )
        self.assertTrue(employee.columns[0].is_primary_key)
        self.assertTrue(employee.columns[1].is_unique)
        self.assertEqual(
            [item.name for item in employee.indexes], sorted(item.name for item in employee.indexes)
        )
        self.assertEqual(
            {item.constraint_type.value for item in employee.constraints},
            {"primary_key", "foreign_key", "check", "unique"},
        )
        self.assertEqual(
            catalog.relations["sales.employee_order_summary"].object_type, RelationKind.VIEW
        )

        self.assertEqual(len(catalog.relationships), 1)
        relationship = catalog.relationships[0]
        self.assertEqual(relationship.source_relation, "humanresources.employee")
        self.assertEqual(relationship.target_relation, "person.person")
        self.assertEqual(relationship.source_columns, ["businessentityid"])
        self.assertEqual(relationship.target_columns, ["businessentityid"])

        self.assertEqual(len(catalog.routines), 2)
        function, procedure = catalog.routines
        self.assertEqual(function.routine_type, RoutineKind.FUNCTION)
        self.assertTrue(function.read_only_approved)
        self.assertEqual(procedure.routine_type, RoutineKind.PROCEDURE)
        self.assertFalse(procedure.read_only_approved)
        connection.set_session.assert_called_once_with(readonly=True, autocommit=False)

        legacy_document = catalog.to_retriever_catalog()["humanresources.employee"]
        self.assertEqual(legacy_document["schema"], "humanresources")
        self.assertEqual(legacy_document["table_name"], "employee")
        self.assertEqual(
            legacy_document["columns"],
            [
                "businessentityid (integer)",
                "nationalidnumber (character varying(15))",
                "jobtitle (character varying(100))",
            ],
        )
        self.assertEqual(legacy_document["relationships"][0]["target_relation"], "person.person")
        self.assertEqual(
            [call.args[0] for call in cursor.execute.call_args_list],
            [
                database.RELATION_METADATA_QUERY,
                database.CONSTRAINT_METADATA_QUERY,
                database.INDEX_METADATA_QUERY,
                database.ROUTINE_METADATA_QUERY,
            ],
        )
        cursor.close.assert_called_once_with()
        release_connection.assert_called_once_with(connection)

    @patch("database.get_db_connection")
    def test_harvest_database_schema_does_not_approve_unlisted_function(
        self, get_db_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection
        cursor.fetchall.side_effect = self.build_rich_metadata_rows()

        catalog = database.harvest_database_schema()

        function = next(
            routine for routine in catalog.routines if routine.routine_type is RoutineKind.FUNCTION
        )
        self.assertFalse(function.read_only_approved)
        self.assertIn("not explicitly approved", function.approval_reason)

    @patch("database.get_db_connection")
    def test_harvest_database_schema_is_deterministic_for_large_catalog(
        self, get_db_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection
        relation_rows = [
            (
                f"domain_{index % 4:02d}",
                f"table_{index:03d}",
                "r",
                None,
                index,
                "id",
                1,
                "integer",
                "int4",
                False,
                None,
                index,
            )
            for index in reversed(range(70))
        ]
        cursor.fetchall.side_effect = [relation_rows, [], [], []]

        catalog = database.harvest_database_schema()

        expected_names = sorted(f"domain_{index % 4:02d}.table_{index:03d}" for index in range(70))
        self.assertEqual(list(catalog.relations), expected_names)
        self.assertEqual(len(catalog.to_retriever_catalog()), 70)
        self.assertTrue(all(relation.columns for relation in catalog.relations.values()))

    @patch("database.get_db_connection")
    def test_harvest_database_schema_samples_only_safe_columns(self, get_db_connection) -> None:
        connection = Mock()
        cursor = Mock()
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection
        relation_rows = [
            (
                "sales",
                "order_status",
                "r",
                None,
                2,
                "customer_email",
                1,
                "character varying(100)",
                "varchar",
                False,
                None,
                2,
            ),
            (
                "sales",
                "order_status",
                "r",
                None,
                2,
                "status",
                2,
                "character varying(20)",
                "varchar",
                False,
                None,
                2,
            ),
        ]
        cursor.fetchall.side_effect = [
            relation_rows,
            [("  In\nProgress  ",)],
            [],
            [],
            [],
        ]

        catalog = database.harvest_database_schema(include_samples=True, max_samples=1)

        columns = {
            column.name: column for column in catalog.relations["sales.order_status"].columns
        }
        self.assertEqual(columns["customer_email"].sample_values, [])
        self.assertEqual(columns["status"].sample_values, ["In Progress"])
        sample_query = cursor.execute.call_args_list[1]
        self.assertIn("SELECT DISTINCT", str(sample_query.args[0]))
        self.assertEqual(sample_query.args[1], (1,))

    @patch("database.get_db_connection")
    def test_harvest_database_schema_rejects_invalid_sample_limit(self, get_db_connection) -> None:
        with self.assertRaisesRegex(ValueError, "max_samples"):
            database.harvest_database_schema(max_samples=0)

        get_db_connection.assert_not_called()


class DatabaseExecutionTests(unittest.TestCase):
    @patch("database.release_db_connection")
    @patch("database.get_db_connection")
    def test_execute_query_page_counts_and_fetches_only_requested_rows(
        self, get_db_connection, release_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.description = [("departmentid",), ("name",)]
        cursor.fetchone.side_effect = [([{"Plan": {}}],), (100,)]
        cursor.fetchmany.return_value = [(25, "Engineering"), (26, "Tool Design")]
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = database.execute_query_page(
            "SELECT departmentid, name FROM humanresources.department;",
            offset=25,
            limit=2,
        )

        self.assertEqual(result.columns, ["departmentid", "name"])
        self.assertEqual(result.rows, [(25, "Engineering"), (26, "Tool Design")])
        self.assertEqual(result.total_records, 100)
        self.assertEqual(result.offset, 25)
        self.assertEqual(result.limit, 2)
        self.assertTrue(result.has_more)
        connection.set_session.assert_called_once_with(
            readonly=True,
            autocommit=False,
            isolation_level="REPEATABLE READ",
        )
        explain_statement = str(cursor.execute.call_args_list[1].args[0])
        self.assertIn("EXPLAIN (FORMAT JSON)", explain_statement)
        self.assertNotIn("ANALYZE", explain_statement)
        self.assertIn("SELECT COUNT(*)", str(cursor.execute.call_args_list[2].args[0]))
        page_statement = cursor.execute.call_args_list[3]
        rendered = str(page_statement.args[0])
        self.assertIn("OFFSET", rendered)
        self.assertIn("Literal(25)", rendered)
        self.assertIn("LIMIT", rendered)
        self.assertIn("Literal(2)", rendered)
        self.assertEqual(len(page_statement.args), 1)
        self.assertEqual(cursor.fetchone.call_count, 2)
        cursor.fetchmany.assert_called_once_with(2)
        cursor.fetchall.assert_not_called()
        cursor.close.assert_called_once_with()
        release_connection.assert_called_once_with(connection, discard=False)

    @patch("database.release_db_connection")
    @patch("database.get_db_connection")
    def test_execute_query_page_keeps_percent_wildcards_out_of_bound_parameters(
        self, get_db_connection, release_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.description = [("name",)]
        cursor.fetchone.side_effect = [([{"Plan": {}}],), (1,)]
        cursor.fetchmany.return_value = [("Sales",)]
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = database.execute_query_page(
            "SELECT name FROM humanresources.department WHERE name ILIKE '%sales%'"
        )

        self.assertIsInstance(result, database.DatabaseQueryPage)
        page_statement = cursor.execute.call_args_list[3]
        self.assertIn("'%sales%'", str(page_statement.args[0]))
        self.assertEqual(len(page_statement.args), 1)
        release_connection.assert_called_once_with(connection, discard=False)

    @patch("database.release_db_connection")
    @patch("database.get_db_connection")
    def test_execute_query_preserves_legacy_tuple_shape_with_bounded_rows(
        self, get_db_connection, release_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.description = [("departmentid",), ("name",)]
        cursor.fetchone.return_value = (1,)
        cursor.fetchmany.return_value = [(1, "Engineering")]
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = database.execute_query("SELECT departmentid, name FROM humanresources.department;")

        self.assertEqual(result, (["departmentid", "name"], [(1, "Engineering")]))
        cursor.fetchmany.assert_called_once_with(database.DB_MAX_RESULT_ROWS)
        cursor.fetchall.assert_not_called()
        release_connection.assert_called_once_with(connection, discard=False)

    @patch("database.get_db_connection")
    def test_execute_query_rejects_invalid_sql_before_connecting(self, get_db_connection) -> None:
        result = database.execute_query("SELECT 1; DROP TABLE sales.salesorderheader")

        self.assertEqual(result, (None, "Only a single SQL statement is allowed."))
        get_db_connection.assert_not_called()

    @patch("database.get_db_connection")
    def test_execute_query_rejects_overlong_sql_before_connecting(self, get_db_connection) -> None:
        result = database.execute_query("SELECT " + ("x" * database.DB_MAX_QUERY_LENGTH))

        self.assertEqual(result, (None, "SQL query exceeds the maximum permitted length."))
        get_db_connection.assert_not_called()

    @patch("database.get_db_connection")
    def test_execute_query_rejects_invalid_pagination_before_connecting(
        self, get_db_connection
    ) -> None:
        invalid_cases = (
            ({"offset": -1, "limit": 25}, "non-negative"),
            ({"offset": 0, "limit": 0}, "positive"),
            ({"offset": 1.5, "limit": 25}, "non-negative integer"),
        )

        for arguments, expected_message in invalid_cases:
            with self.subTest(arguments=arguments):
                result = database.execute_query_page("SELECT 1", **arguments)
                self.assertIn(expected_message, result[1])

        get_db_connection.assert_not_called()

    @patch("database.release_db_connection")
    @patch("database.get_db_connection")
    def test_execute_query_page_clamps_limit_to_server_cap(
        self, get_db_connection, release_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.description = [("result",)]
        cursor.fetchone.return_value = (1,)
        cursor.fetchmany.return_value = [(1,)]
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = database.execute_query_page("SELECT 1", limit=database.DB_MAX_RESULT_ROWS * 2)

        self.assertEqual(result.limit, database.DB_MAX_RESULT_ROWS)
        cursor.fetchmany.assert_called_once_with(database.DB_MAX_RESULT_ROWS)
        release_connection.assert_called_once_with(connection, discard=False)

    @patch("database.release_db_connection")
    @patch("database.get_db_connection")
    def test_execute_query_handles_statement_without_result_set(
        self, get_db_connection, release_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.description = None
        cursor.fetchone.side_effect = [([{"Plan": {}}],), (0,)]
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = database.execute_query("SELECT 1")

        self.assertEqual(result, ([], []))
        cursor.fetchmany.assert_not_called()
        cursor.fetchall.assert_not_called()
        cursor.close.assert_called_once_with()
        release_connection.assert_called_once_with(connection, discard=False)

    @patch("database.release_db_connection")
    @patch("database.get_db_connection")
    def test_execute_query_releases_connection_when_cursor_cleanup_fails(
        self, get_db_connection, release_connection
    ) -> None:
        connection = Mock()
        cursor = Mock()
        cursor.description = [("result",)]
        cursor.fetchone.return_value = (1,)
        cursor.fetchmany.return_value = [(1,)]
        cursor.close.side_effect = RuntimeError("cursor cleanup failed")
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection

        result = database.execute_query("SELECT 1")

        self.assertEqual(result, (["result"], [(1,)]))
        release_connection.assert_called_once_with(connection, discard=False)

    @patch("database.logger.warning")
    @patch("database.release_db_connection")
    @patch("database.get_db_connection")
    def test_execute_query_controls_explain_compilation_failure(
        self,
        get_db_connection,
        release_connection,
        warning,
    ) -> None:
        connection = Mock()
        cursor = Mock()
        connection.cursor.return_value = cursor
        get_db_connection.return_value = connection
        cursor.execute.side_effect = [None, RuntimeError("sensitive database detail")]

        result = database.execute_query("SELECT 1")

        self.assertEqual(result, (None, "Database query failed."))
        self.assertEqual(cursor.execute.call_count, 2)
        self.assertIn("EXPLAIN", str(cursor.execute.call_args.args[0]))
        cursor.fetchone.assert_not_called()
        cursor.close.assert_called_once_with()
        release_connection.assert_called_once_with(connection, discard=True)
        warning.assert_called_once_with("Database query execution failed", exc_info=True)


if __name__ == "__main__":
    unittest.main()
