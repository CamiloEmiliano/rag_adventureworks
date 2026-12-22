"""Typed application settings loaded from environment and dotenv files."""

from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost"})


def parse_host_allowlist(raw_hosts: str | None) -> set[str]:
    """Parse comma-separated host names into a normalized allowlist."""
    if not raw_hosts:
        return set()
    return {host.strip().lower() for host in raw_hosts.split(",") if host.strip()}


class AppSettings(BaseSettings):
    """Validated configuration shared by application entrypoints."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        env_file=(Path.home() / ".env", PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    postgres_user: str = Field(min_length=1)
    postgres_pswd: SecretStr | None = None
    app_database_user: str = Field(min_length=1)
    app_database_pswd: SecretStr
    postgres_host: str = Field(min_length=1)
    postgres_port: int = Field(gt=0, le=65535)
    database_name: str = "AdventureWorks"
    db_query_timeout_ms: int = Field(default=10_000, gt=0)
    db_pool_min_size: int = Field(default=1, ge=1)
    db_pool_max_size: int = Field(default=5, ge=1)
    db_max_query_length: int = Field(default=20_000, gt=0)
    db_max_result_rows: int = Field(default=1_000, gt=0)
    db_default_page_size: int = Field(default=25, gt=0)
    db_allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS

    api_auth_enabled: bool = True
    app_api_key: SecretStr | None = None
    api_max_history_turns: int = Field(default=6, ge=1, le=50)
    runtime_max_concurrency: int = Field(default=4, ge=1, le=32)
    runtime_startup_timeout_seconds: float = Field(default=180.0, gt=0)
    runtime_model_timeout_seconds: float = Field(default=120.0, gt=0)
    runtime_analytics_timeout_seconds: float = Field(default=180.0, gt=0)
    runtime_health_timeout_seconds: float = Field(default=3.0, gt=0)
    prompt_context_token_budget: int = Field(default=6_000, ge=1)

    embedding_model: str = "nomic-embed-text"
    llm_model: str = "qwen2.5-coder:7b"
    top_k_tables: int = Field(default=5, ge=1)
    intent_analytics: str = "ANALYTICS"
    intent_general: str = "GENERAL"
    router_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @field_validator("postgres_host", mode="before")
    @classmethod
    def normalize_postgres_host(cls, value: Any) -> str:
        """Normalize the configured database host before allowlist checks."""
        return str(value).strip().lower()

    @field_validator("postgres_user", "app_database_user", mode="before")
    @classmethod
    def normalize_role_identifiers(cls, value: Any) -> str:
        """Trim role identifiers without changing their quoted case."""
        return str(value).strip()

    @field_validator("db_allowed_hosts", mode="before")
    @classmethod
    def normalize_allowed_hosts(cls, value: Any) -> frozenset[str]:
        """Merge configured CSV host names with mandatory local hosts."""
        if value is None:
            configured_hosts = set()
        elif isinstance(value, str):
            configured_hosts = parse_host_allowlist(value)
        else:
            configured_hosts = {str(host).strip().lower() for host in value if str(host).strip()}
        return frozenset(DEFAULT_ALLOWED_HOSTS | configured_hosts)

    @model_validator(mode="after")
    def validate_security_constraints(self) -> "AppSettings":
        """Reject untrusted database hosts and missing credentials."""
        if not self.app_database_pswd.get_secret_value():
            raise ValueError("APP_DATABASE_PSWD is required")
        if self.app_database_user.casefold() == self.postgres_user.casefold():
            raise ValueError("APP_DATABASE_USER must differ from POSTGRES_USER")
        if self.db_pool_min_size > self.db_pool_max_size:
            raise ValueError("database pool minimum cannot exceed maximum")
        if self.db_default_page_size > self.db_max_result_rows:
            raise ValueError("default database page size cannot exceed maximum result rows")
        if self.postgres_host not in self.db_allowed_hosts:
            raise ValueError("database host is not allowed")
        if self.api_auth_enabled and (
            self.app_api_key is None or not self.app_api_key.get_secret_value()
        ):
            raise ValueError("APP_API_KEY is required when API authentication is enabled")
        return self

    @property
    def db_password(self) -> str:
        """Return the least-privilege runtime password for psycopg."""
        return self.app_database_pswd.get_secret_value()

    @property
    def api_key(self) -> str:
        """Return the API key as a plain string for constant-time comparison."""
        if self.app_api_key is None:
            return ""
        return self.app_api_key.get_secret_value()

    @property
    def db_params(self) -> dict[str, str | int]:
        """Return parameters consumed by psycopg2.connect."""
        return {
            "dbname": self.database_name,
            "user": self.app_database_user,
            "password": self.db_password,
            "host": self.postgres_host,
            "port": self.postgres_port,
        }


def load_settings() -> AppSettings:
    """Load and validate application settings from environment sources."""
    return AppSettings()
