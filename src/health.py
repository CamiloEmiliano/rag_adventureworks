"""Lightweight dependency probes for liveness and readiness endpoints."""

from collections.abc import Mapping
from typing import Any

import ollama

from async_runtime import AsyncRuntime
from config import EMBEDDING_MODEL, LLM_MODEL
from database import get_db_connection, release_db_connection
from models import DependencyHealth
from protocols import SchemaRetrievalProvider


def healthy_dependency(detail: str = "available") -> DependencyHealth:
    """Build one sanitized healthy dependency result."""
    return DependencyHealth(status="healthy", detail=detail)


def unhealthy_dependency(detail: str = "unavailable") -> DependencyHealth:
    """Build one sanitized unhealthy dependency result."""
    return DependencyHealth(status="unhealthy", detail=detail)


def probe_database_dependency() -> DependencyHealth:
    """Verify the database pool and server with one fixed read-only statement."""
    connection = None
    cursor = None
    discard_connection = False
    try:
        connection = get_db_connection()
        connection.set_session(readonly=True, autocommit=False)
        cursor = connection.cursor()
        cursor.execute("SELECT 1")
        row = cursor.fetchone()
        if row != (1,):
            return unhealthy_dependency("unexpected database response")
        return healthy_dependency("database reachable")
    except Exception:
        discard_connection = True
        return unhealthy_dependency("database unavailable")
    finally:
        try:
            if cursor is not None:
                cursor.close()
        except Exception:
            discard_connection = True
        finally:
            if connection is not None:
                release_db_connection(connection, discard=discard_connection)


def probe_ollama_dependency() -> DependencyHealth:
    """List Ollama models without generating content or embeddings."""
    try:
        response = ollama.list()
        available_models = set(_extract_model_names(response))
        required_models = {EMBEDDING_MODEL, LLM_MODEL}
        if not all(_model_is_available(required, available_models) for required in required_models):
            return unhealthy_dependency("required Ollama models unavailable")
        return healthy_dependency("ollama models available")
    except Exception:
        return unhealthy_dependency("ollama unavailable")


def probe_schema_retriever_dependency(
    retriever: SchemaRetrievalProvider | None,
) -> DependencyHealth:
    """Verify startup populated a searchable schema catalog."""
    if retriever is None:
        return unhealthy_dependency("schema retriever unavailable")
    if not retriever.catalog:
        return unhealthy_dependency("schema catalog empty")
    return healthy_dependency("schema catalog ready")


def probe_async_runtime_dependency(runtime: AsyncRuntime | None) -> DependencyHealth:
    """Verify the bounded worker runtime accepts new operations."""
    if runtime is None:
        return unhealthy_dependency("async runtime unavailable")
    if runtime.is_closed:
        return unhealthy_dependency("async runtime closed")
    return healthy_dependency("async runtime ready")


def _extract_model_names(response: Any) -> list[str]:
    """Normalize supported Ollama list response shapes into model names."""
    if isinstance(response, Mapping):
        models = response.get("models", [])
    else:
        models = getattr(response, "models", [])

    names: list[str] = []
    for model in models:
        if isinstance(model, Mapping):
            name = model.get("name") or model.get("model")
        else:
            name = getattr(model, "name", None) or getattr(model, "model", None)
        if name:
            names.append(str(name).strip())
    return names


def _model_is_available(required: str, available: set[str]) -> bool:
    """Treat Ollama's implicit :latest suffix as equivalent to the configured name."""
    normalized_required = required.strip().lower()
    normalized_available = {name.lower() for name in available}
    return normalized_required in normalized_available or (
        ":" not in normalized_required and f"{normalized_required}:latest" in normalized_available
    )
