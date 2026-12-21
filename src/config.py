import os
from pathlib import Path

import dotenv

# Load configuration from the workspace .env first, then fall back to ~/.env.
try:
    project_env_path = Path(__file__).resolve().parents[1] / ".env"
    dotenv.load_dotenv(project_env_path, override=False)
    dotenv.load_dotenv(os.path.expanduser("~/.env"), override=False)
except Exception as exc:
    raise RuntimeError("CRITICAL CONFIGURATION FAULT: Failed to load .env file.") from exc


def parse_host_allowlist(raw_hosts: str | None) -> set[str]:
    """Parse comma-separated host names into a normalized allowlist."""
    if not raw_hosts:
        return set()
    return {host.strip().lower() for host in raw_hosts.split(",") if host.strip()}


# Enforce a strict trust boundary on environmental configuration
DB_USER = os.getenv("POSTGRES_USER")
DB_PSWD = os.getenv("POSTGRES_PSWD")
DB_HOST = os.getenv("POSTGRES_HOST")
DB_PORT = os.getenv("POSTGRES_PORT")
DB_NAME = "AdventureWorks"
DB_QUERY_TIMEOUT_MS = os.getenv("DB_QUERY_TIMEOUT_MS", "10000")
DB_ALLOWED_HOSTS = {"127.0.0.1", "localhost"} | parse_host_allowlist(os.getenv("DB_ALLOWED_HOSTS"))

API_AUTH_ENABLED = os.getenv("API_AUTH_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
APP_API_KEY = os.getenv("APP_API_KEY", "")

if not DB_PSWD:
    raise RuntimeError(
        "CRITICAL CONFIGURATION FAULT: The 'POSTGRES_PSWD' environment variable is missing. "
        "Application startup aborted to prevent unauthorized access attempts."
    )
if DB_HOST is None or DB_HOST.lower() not in DB_ALLOWED_HOSTS:
    raise RuntimeError("CRITICAL CONFIGURATION FAULT: Database host is not allowed.")
if not DB_NAME or not DB_USER:
    raise RuntimeError("CRITICAL CONFIGURATION FAULT: Database name and user must be configured.")
if not DB_PORT:
    raise RuntimeError("CRITICAL CONFIGURATION FAULT: Database port must be configured.")
try:
    int(DB_PORT)
except ValueError as exc:
    raise RuntimeError("CRITICAL CONFIGURATION FAULT: Database port must be numeric.") from exc
try:
    if int(DB_QUERY_TIMEOUT_MS) <= 0:
        raise ValueError("timeout must be positive")
except ValueError as exc:
    raise RuntimeError(
        "CRITICAL CONFIGURATION FAULT: DB_QUERY_TIMEOUT_MS must be a positive integer."
    ) from exc

if API_AUTH_ENABLED and not APP_API_KEY:
    raise RuntimeError(
        "CRITICAL CONFIGURATION FAULT: API_AUTH_ENABLED is true but APP_API_KEY is missing."
    )

# Local Database Connection Parameters
DB_PARAMS = {
    "dbname": DB_NAME,
    "user": DB_USER,
    "password": DB_PSWD,
    "host": DB_HOST,
    "port": DB_PORT,
}

# Ollama Local Models
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5-coder:7b"

# RAG Engine Settings - retrieve the top K most relevant tables for context
TOP_K_TABLES = 5

# Router / Classifier Toggles
INTENT_ANALYTICS = "ANALYTICS"
INTENT_GENERAL = "GENERAL"
ROUTER_TEMPERATURE = 0.0
