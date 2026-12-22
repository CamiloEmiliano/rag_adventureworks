import asyncio
import hmac
import logging
import os
import socket
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Response, status

from adapters.ollama_model import ollama_chat_model
from adapters.query_interpretation import ollama_query_analyzer
from async_runtime import AsyncOperationTimeoutError, AsyncRuntime
from config import (
    API_AUTH_ENABLED,
    APP_API_KEY,
    INTENT_ANALYTICS,
    INTENT_GENERAL,
    LLM_MODEL,
    RUNTIME_ANALYTICS_TIMEOUT_SECONDS,
    RUNTIME_HEALTH_TIMEOUT_SECONDS,
    RUNTIME_MAX_CONCURRENCY,
    RUNTIME_MODEL_TIMEOUT_SECONDS,
    RUNTIME_STARTUP_TIMEOUT_SECONDS,
    TOP_K_TABLES,
)
from database import close_connection_pool, execute_query_page, harvest_database_schema
from enrichment import ContextEnrichmentEngine
from generator import generate_postgres_sql
from guardrails import InputGuardrailEngine
from health import (
    probe_async_runtime_dependency,
    probe_database_dependency,
    probe_ollama_dependency,
    probe_schema_retriever_dependency,
    unhealthy_dependency,
)
from models import (
    DependencyHealth,
    LivenessResponse,
    QueryPayload,
    ReadinessResponse,
    StandardResponse,
)
from prompts import build_general_chat_message
from protocols import SchemaRetrievalProvider
from query_service import QueryService
from retriever import SchemaRetriever
from router import QueryRouterEngine
from semantic_layer import get_default_semantic_catalog

retriever_instance: SchemaRetrievalProvider | None = None
async_runtime: AsyncRuntime | None = None
logger = logging.getLogger(__name__)


def get_async_runtime() -> AsyncRuntime:
    """Return the process runtime, replacing it after a lifespan shutdown."""
    global async_runtime
    if async_runtime is None or async_runtime.is_closed:
        async_runtime = AsyncRuntime(max_concurrency=RUNTIME_MAX_CONCURRENCY)
    return async_runtime


def verify_api_key(x_api_key: str) -> None:
    """Enforce API key authentication when enabled in configuration."""
    if not API_AUTH_ENABLED:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, APP_API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized request.",
        )


def is_port_available(port: int) -> bool:
    """Return True when the given port is free on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def resolve_gateway_port(requested_port: int = 8000) -> int:
    """Return an available port, falling back to the next one if needed."""
    env_port = os.environ.get("GATEWAY_PORT")
    if env_port:
        try:
            requested_port = int(env_port)
        except ValueError:
            requested_port = 8000

    candidate = requested_port
    while not is_port_available(candidate):
        candidate += 1
    return candidate


def resolve_gateway_host() -> str:
    """Return the configured bind host from a constrained local/container set."""
    configured_host = os.environ.get("GATEWAY_BIND_HOST", "127.0.0.1").strip()
    if configured_host not in {"127.0.0.1", "0.0.0.0"}:
        return "127.0.0.1"
    return configured_host


def initialize_runtime_components() -> SchemaRetriever:
    """Build database and embedding state on a worker thread."""
    db_catalog = harvest_database_schema()
    semantic_catalog = get_default_semantic_catalog()
    return SchemaRetriever(db_catalog, semantic_catalog)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Bootstrap runtime state off-loop and drain worker state on shutdown."""
    global retriever_instance
    runtime = get_async_runtime()
    try:
        try:
            print("\n=== SYSTEM INITIALIZATION STARTING ===")
            print("Step 1: Discovering schemas dynamically from local PostgreSQL...")
            retriever_instance = await runtime.run_blocking(
                initialize_runtime_components,
                timeout_seconds=RUNTIME_STARTUP_TIMEOUT_SECONDS,
                operation_name="runtime startup",
            )
            print("=== CHANNELS OPERATIONAL AND SAFE ===\n")
        except Exception as exc:
            print(f"\nCRITICAL INITIALIZATION FAILURE: {exc}\n")
            raise exc
        yield
    finally:
        try:
            await runtime.shutdown()
        finally:
            await asyncio.to_thread(close_connection_pool)


app = FastAPI(
    title="AdventureWorks Orchestration Gateway",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health/live", response_model=LivenessResponse)
async def health_live() -> LivenessResponse:
    """Return process liveness without consulting external dependencies."""
    return LivenessResponse()


async def run_readiness_probe(
    runtime: AsyncRuntime,
    name: str,
    probe: Callable[[], DependencyHealth],
) -> DependencyHealth:
    """Run one blocking dependency probe within the shared runtime deadline."""
    try:
        return await runtime.run_blocking(
            probe,
            timeout_seconds=RUNTIME_HEALTH_TIMEOUT_SECONDS,
            operation_name=f"{name} health check",
        )
    except AsyncOperationTimeoutError:
        return unhealthy_dependency("health check timed out")
    except Exception:
        logger.warning("%s health check failed", name, exc_info=True)
        return unhealthy_dependency("health check failed")


@app.get("/health/ready", response_model=ReadinessResponse)
async def health_ready(response: Response) -> ReadinessResponse:
    """Return sanitized readiness from local state and off-loop dependency probes."""
    local_runtime = async_runtime
    dependencies = {
        "async_runtime": probe_async_runtime_dependency(local_runtime),
        "schema_retriever": probe_schema_retriever_dependency(retriever_instance),
    }

    if local_runtime is not None and not local_runtime.is_closed:
        database_result, ollama_result = await asyncio.gather(
            run_readiness_probe(local_runtime, "database", probe_database_dependency),
            run_readiness_probe(local_runtime, "ollama", probe_ollama_dependency),
        )
        dependencies.update(
            {
                "database": database_result,
                "ollama": ollama_result,
            }
        )
    else:
        dependencies.update(
            {
                "database": unhealthy_dependency("runtime unavailable for database check"),
                "ollama": unhealthy_dependency("runtime unavailable for Ollama check"),
            }
        )

    ready = all(dependency.status == "healthy" for dependency in dependencies.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        dependencies=dependencies,
    )


@app.post("/api/v1/query", response_model=StandardResponse)
async def handle_query_ingress(
    request: QueryPayload,
    x_api_key: str = Header(default="", alias="X-API-Key"),
):
    query_id = str(uuid.uuid4())
    verify_api_key(x_api_key)

    # --- PHASE 1: BOUNDARY GUARDRAILS ---
    is_safe, security_log = InputGuardrailEngine.verify_request_safety(request.prompt)
    if not is_safe:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=security_log,
        )

    try:
        # --- PHASE 2: INTENT CLASSIFICATION ROUTING ---
        selected_route = QueryRouterEngine.classify_intent(request.prompt)

        # --- PHASE 3: GENERAL CHAT PATHWAY ---
        if selected_route == INTENT_GENERAL:
            response = await get_async_runtime().run_blocking(
                ollama_chat_model.chat,
                model=LLM_MODEL,
                messages=[build_general_chat_message(request.prompt)],
                timeout_seconds=RUNTIME_MODEL_TIMEOUT_SECONDS,
                operation_name="general model chat",
            )
            chat_reply = response["message"]["content"].strip()
            return StandardResponse(
                query_id=query_id,
                session_id=request.session_id,
                status="General text response compiled.",
                route=INTENT_GENERAL,
                payload={"text_response": chat_reply},
            )

        # --- PHASE 4: ANALYTICS ORCHESTRATION ---
        query_service = QueryService(
            schema_retriever=retriever_instance,
            sql_generator=generate_postgres_sql,
            database_executor=execute_query_page,
            context_enricher=ContextEnrichmentEngine(),
            query_analyzer=ollama_query_analyzer,
            base_top_k=TOP_K_TABLES,
            analytics_route=INTENT_ANALYTICS,
        )
        return await get_async_runtime().run_blocking(
            query_service.process_analytics,
            request,
            query_id,
            timeout_seconds=RUNTIME_ANALYTICS_TIMEOUT_SECONDS,
            operation_name="analytics pipeline",
        )
    except AsyncOperationTimeoutError as exc:
        logger.warning("Request runtime timeout: %s", exc.operation)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Request timed out.",
        ) from exc
    except Exception as exc:
        logger.exception("Unhandled pipeline orchestration fault")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Pipeline orchestration fault.",
        ) from exc


if __name__ == "__main__":
    import uvicorn

    host = resolve_gateway_host()
    port = resolve_gateway_port()
    print(f"Starting gateway on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
