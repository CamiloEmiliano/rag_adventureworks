import os
import unittest

import psycopg2

RUN_DATABASE_ROLE_TESTS = os.environ.get("RUN_DATABASE_ROLE_TESTS") == "1"


@unittest.skipUnless(RUN_DATABASE_ROLE_TESTS, "database role integration opt-in")
class DatabaseRuntimeRoleIntegrationTests(unittest.TestCase):
    connection_params: dict[str, str | int]

    @classmethod
    def setUpClass(cls) -> None:
        cls.connection_params = {
            "dbname": os.environ.get("TEST_DATABASE_NAME", "AdventureWorks"),
            "user": os.environ.get("TEST_APP_DATABASE_USER", "adventureworks_readonly"),
            "password": os.environ.get("TEST_APP_DATABASE_PSWD", "runtime-password"),
            "host": os.environ.get("TEST_POSTGRES_HOST", "127.0.0.1"),
            "port": int(os.environ.get("TEST_POSTGRES_PORT", "5432")),
        }

    def connect(self):
        return psycopg2.connect(**self.connection_params)

    def test_role_has_only_runtime_read_privileges(self) -> None:
        connection = self.connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        current_user,
                        rolsuper,
                        rolinherit,
                        rolcreaterole,
                        rolcreatedb,
                        rolreplication,
                        rolbypassrls,
                        current_setting('default_transaction_read_only') = 'on',
                        NOT EXISTS (
                            SELECT 1
                            FROM pg_catalog.pg_auth_members
                            WHERE member = pg_roles.oid
                        ),
                        has_database_privilege(current_user, current_database(), 'CONNECT'),
                        has_database_privilege(current_user, current_database(), 'CREATE'),
                        has_database_privilege(current_user, current_database(), 'TEMPORARY'),
                        has_schema_privilege(current_user, 'sales', 'USAGE'),
                        has_schema_privilege(current_user, 'sales', 'CREATE'),
                        has_schema_privilege(current_user, 'public', 'USAGE'),
                        has_schema_privilege(current_user, 'public', 'CREATE'),
                        has_table_privilege(
                            current_user,
                            'humanresources.department',
                            'SELECT'
                        ),
                        has_table_privilege(
                            current_user,
                            'humanresources.department',
                            'INSERT'
                        ),
                        has_table_privilege(
                            current_user,
                            'humanresources.department',
                            'UPDATE'
                        ),
                        has_table_privilege(
                            current_user,
                            'humanresources.department',
                            'DELETE'
                        ),
                        has_table_privilege(
                            current_user,
                            'humanresources.department',
                            'TRUNCATE'
                        ),
                        has_table_privilege(
                            current_user,
                            'humanresources.department',
                            'REFERENCES'
                        ),
                        has_table_privilege(
                            current_user,
                            'humanresources.department',
                            'TRIGGER'
                        )
                    FROM pg_catalog.pg_roles
                    WHERE rolname = current_user
                    """
                )
                privileges = cursor.fetchone()
                cursor.execute("SELECT COUNT(*) FROM humanresources.department")
                table_count = cursor.fetchone()

            self.assertEqual(
                privileges,
                (
                    self.connection_params["user"],
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    True,
                    True,
                    True,
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                ),
            )
            self.assertGreater(table_count[0], 0)
        finally:
            connection.close()

    def test_role_cannot_mutate_or_alter_after_read_only_is_disabled(self) -> None:
        blocked_statements = (
            (
                "INSERT INTO humanresources.department "
                "(departmentid, name, groupname) VALUES (-999, 'Forbidden', 'Forbidden')"
            ),
            "ALTER TABLE humanresources.department ADD COLUMN forbidden_probe text",
            "CREATE SCHEMA forbidden_probe",
        )

        for statement in blocked_statements:
            with self.subTest(statement=statement):
                connection = self.connect()
                try:
                    connection.set_session(readonly=False)
                    with connection.cursor() as cursor:
                        with self.assertRaises(psycopg2.errors.InsufficientPrivilege):
                            cursor.execute(statement)
                finally:
                    connection.rollback()
                    connection.close()


if __name__ == "__main__":
    unittest.main()
