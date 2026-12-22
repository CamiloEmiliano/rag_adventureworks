import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from settings import DEFAULT_ALLOWED_HOSTS, AppSettings


class AppSettingsTests(unittest.TestCase):
    @staticmethod
    def build_settings(**overrides: object) -> AppSettings:
        values = {
            "postgres_user": "postgres",
            "postgres_pswd": "admin-password",
            "app_database_user": "adventureworks_readonly",
            "app_database_pswd": "runtime-password",
            "postgres_host": "127.0.0.1",
            "postgres_port": 5432,
            "app_api_key": "test-api-key",
            "_env_file": None,
        }
        values.update(overrides)
        return AppSettings(**values)

    def test_valid_settings_expose_typed_values_without_leaking_secrets(self) -> None:
        settings = self.build_settings()

        self.assertEqual(settings.postgres_port, 5432)
        self.assertEqual(settings.db_pool_min_size, 1)
        self.assertEqual(settings.db_pool_max_size, 5)
        self.assertEqual(settings.db_max_query_length, 20_000)
        self.assertEqual(settings.db_max_result_rows, 1_000)
        self.assertEqual(settings.db_default_page_size, 25)
        self.assertEqual(settings.api_max_history_turns, 6)
        self.assertEqual(settings.runtime_max_concurrency, 4)
        self.assertEqual(settings.runtime_startup_timeout_seconds, 180.0)
        self.assertEqual(settings.runtime_model_timeout_seconds, 120.0)
        self.assertEqual(settings.runtime_analytics_timeout_seconds, 180.0)
        self.assertEqual(settings.runtime_health_timeout_seconds, 3.0)
        self.assertEqual(settings.prompt_context_token_budget, 6_000)
        self.assertEqual(settings.db_params["user"], "adventureworks_readonly")
        self.assertEqual(settings.db_params["password"], "runtime-password")
        self.assertEqual(settings.db_params["password"], settings.db_password)
        self.assertNotEqual(settings.db_params["password"], "admin-password")
        self.assertEqual(settings.api_key, "test-api-key")
        self.assertNotIn("runtime-password", repr(settings.app_database_pswd))
        self.assertNotIn("test-api-key", repr(settings.app_api_key))

    def test_runtime_role_identifier_preserves_postgres_case(self) -> None:
        settings = self.build_settings(app_database_user="AdventureWorks_ReadOnly")

        self.assertEqual(settings.db_params["user"], "AdventureWorks_ReadOnly")

    def test_csv_host_allowlist_is_normalized_and_merged_with_local_hosts(self) -> None:
        settings = self.build_settings(
            postgres_host="POSTGRES",
            db_allowed_hosts=" postgres, DB.INTERNAL,postgres ",
        )

        self.assertEqual(settings.postgres_host, "postgres")
        self.assertEqual(
            settings.db_allowed_hosts,
            DEFAULT_ALLOWED_HOSTS | {"postgres", "db.internal"},
        )

    def test_unlisted_database_host_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "database host is not allowed"):
            self.build_settings(postgres_host="database.example.com")

    def test_empty_database_password_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "APP_DATABASE_PSWD is required"):
            self.build_settings(app_database_pswd="")

    def test_runtime_database_role_cannot_reuse_bootstrap_superuser(self) -> None:
        for role_name in ("postgres", "POSTGRES", "Postgres"):
            with (
                self.subTest(role_name=role_name),
                self.assertRaisesRegex(ValidationError, "must differ from POSTGRES_USER"),
            ):
                self.build_settings(app_database_user=role_name)

    def test_enabled_auth_requires_an_api_key(self) -> None:
        with self.assertRaisesRegex(ValidationError, "APP_API_KEY is required"):
            self.build_settings(app_api_key=None)

    def test_disabled_auth_allows_an_empty_api_key(self) -> None:
        settings = self.build_settings(api_auth_enabled=False, app_api_key=None)

        self.assertEqual(settings.api_key, "")

    def test_port_and_timeout_must_be_positive_and_in_range(self) -> None:
        invalid_values = (
            {"postgres_port": 0},
            {"postgres_port": 65536},
            {"app_database_user": ""},
            {"app_database_pswd": ""},
            {"db_query_timeout_ms": 0},
            {"db_pool_min_size": 0},
            {"db_pool_max_size": 0},
            {"db_max_query_length": 0},
            {"db_max_result_rows": 0},
            {"db_default_page_size": 0},
            {"api_max_history_turns": 0},
            {"runtime_max_concurrency": 0},
            {"runtime_startup_timeout_seconds": 0},
            {"runtime_model_timeout_seconds": 0},
            {"runtime_analytics_timeout_seconds": 0},
            {"runtime_health_timeout_seconds": 0},
            {"prompt_context_token_budget": 0},
            {"top_k_tables": 0},
        )

        for overrides in invalid_values:
            with self.subTest(overrides=overrides), self.assertRaises(ValidationError):
                self.build_settings(**overrides)

    def test_pool_minimum_cannot_exceed_maximum(self) -> None:
        with self.assertRaisesRegex(ValidationError, "minimum cannot exceed maximum"):
            self.build_settings(db_pool_min_size=6, db_pool_max_size=5)

    def test_default_page_size_cannot_exceed_server_cap(self) -> None:
        with self.assertRaisesRegex(ValidationError, "cannot exceed maximum result rows"):
            self.build_settings(db_default_page_size=101, db_max_result_rows=100)

    def test_project_env_file_takes_precedence_over_home_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home_env = root / "home.env"
            project_env = root / "project.env"
            home_env.write_text("POSTGRES_USER=home-user\nAPP_API_KEY=home-key\n", encoding="utf-8")
            project_env.write_text(
                "POSTGRES_USER=project-user\n"
                "APP_DATABASE_USER=adventureworks_readonly\n"
                "APP_DATABASE_PSWD=runtime-password\n"
                "POSTGRES_HOST=127.0.0.1\n"
                "POSTGRES_PORT=5432\n"
                "APP_API_KEY=project-key\n",
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=True):
                settings = AppSettings(_env_file=(home_env, project_env))

        self.assertEqual(settings.postgres_user, "project-user")
        self.assertEqual(settings.db_params["user"], "adventureworks_readonly")
        self.assertEqual(settings.db_password, "runtime-password")
        self.assertEqual(settings.api_key, "project-key")


if __name__ == "__main__":
    unittest.main()
