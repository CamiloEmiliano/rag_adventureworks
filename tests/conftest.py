"""Deterministic environment shared by the test suite."""

import os

os.environ.update(
    {
        "POSTGRES_USER": "postgres",
        "POSTGRES_PSWD": "admin-password",
        "APP_DATABASE_USER": "adventureworks_readonly",
        "APP_DATABASE_PSWD": "runtime-password",
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "5432",
        "APP_API_KEY": "test-api-key",
        "API_AUTH_ENABLED": "true",
        "DB_QUERY_TIMEOUT_MS": "1000",
    }
)
