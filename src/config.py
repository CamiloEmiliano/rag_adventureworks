from pydantic import ValidationError

from settings import AppSettings, load_settings
from settings import parse_host_allowlist as parse_host_allowlist

try:
    SETTINGS: AppSettings = load_settings()
except ValidationError as exc:
    raise RuntimeError("CRITICAL CONFIGURATION FAULT: Invalid application settings.") from exc

# Compatibility exports for the current application modules.
DB_USER = SETTINGS.app_database_user
DB_PSWD = SETTINGS.db_password
DB_HOST = SETTINGS.postgres_host
DB_PORT = str(SETTINGS.postgres_port)
DB_NAME = SETTINGS.database_name
DB_QUERY_TIMEOUT_MS = str(SETTINGS.db_query_timeout_ms)
DB_POOL_MIN_SIZE = SETTINGS.db_pool_min_size
DB_POOL_MAX_SIZE = SETTINGS.db_pool_max_size
DB_MAX_QUERY_LENGTH = SETTINGS.db_max_query_length
DB_MAX_RESULT_ROWS = SETTINGS.db_max_result_rows
DB_DEFAULT_PAGE_SIZE = SETTINGS.db_default_page_size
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
API_MAX_HISTORY_TURNS = SETTINGS.api_max_history_turns
RUNTIME_MAX_CONCURRENCY = SETTINGS.runtime_max_concurrency
RUNTIME_STARTUP_TIMEOUT_SECONDS = SETTINGS.runtime_startup_timeout_seconds
RUNTIME_MODEL_TIMEOUT_SECONDS = SETTINGS.runtime_model_timeout_seconds
RUNTIME_ANALYTICS_TIMEOUT_SECONDS = SETTINGS.runtime_analytics_timeout_seconds
RUNTIME_HEALTH_TIMEOUT_SECONDS = SETTINGS.runtime_health_timeout_seconds
PROMPT_CONTEXT_TOKEN_BUDGET = SETTINGS.prompt_context_token_budget

EMBEDDING_MODEL = SETTINGS.embedding_model
LLM_MODEL = SETTINGS.llm_model
TOP_K_TABLES = SETTINGS.top_k_tables
INTENT_ANALYTICS = SETTINGS.intent_analytics
INTENT_GENERAL = SETTINGS.intent_general
ROUTER_TEMPERATURE = SETTINGS.router_temperature
