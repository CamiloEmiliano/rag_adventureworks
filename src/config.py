from pydantic import ValidationError

from settings import AppSettings, load_settings
from settings import parse_host_allowlist as parse_host_allowlist

try:
    SETTINGS: AppSettings = load_settings()
except ValidationError as exc:
    raise RuntimeError("CRITICAL CONFIGURATION FAULT: Invalid application settings.") from exc

# Compatibility exports for the current application modules.
DB_USER = SETTINGS.postgres_user
DB_PSWD = SETTINGS.db_password
DB_HOST = SETTINGS.postgres_host
DB_PORT = str(SETTINGS.postgres_port)
DB_NAME = SETTINGS.database_name
DB_QUERY_TIMEOUT_MS = str(SETTINGS.db_query_timeout_ms)
DB_ALLOWED_HOSTS = set(SETTINGS.db_allowed_hosts)
DB_PARAMS = {
    "dbname": DB_NAME,
    "user": DB_USER,
    "password": DB_PSWD,
    "host": DB_HOST,
    "port": DB_PORT,
}

API_AUTH_ENABLED = SETTINGS.api_auth_enabled
APP_API_KEY = SETTINGS.api_key

EMBEDDING_MODEL = SETTINGS.embedding_model
LLM_MODEL = SETTINGS.llm_model
TOP_K_TABLES = SETTINGS.top_k_tables
INTENT_ANALYTICS = SETTINGS.intent_analytics
INTENT_GENERAL = SETTINGS.intent_general
ROUTER_TEMPERATURE = SETTINGS.router_temperature
