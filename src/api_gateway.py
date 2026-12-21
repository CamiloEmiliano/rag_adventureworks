import hmac
import logging
import os
import socket
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from config import (
    API_AUTH_ENABLED,
    APP_API_KEY,
    INTENT_ANALYTICS,
    INTENT_GENERAL,
    LLM_MODEL,
    TOP_K_TABLES,
)
from database import execute_query, harvest_database_schema
from enrichment import ContextEnrichmentEngine
from generator import generate_postgres_sql
from guardrails import InputGuardrailEngine
from retriever import SchemaRetriever
from router import QueryRouterEngine

retriever_instance: SchemaRetriever | None = None
logger = logging.getLogger(__name__)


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Bootstrap the schema catalog and vector weights at startup."""
    global retriever_instance
    try:
        print("\n=== SYSTEM INITIALIZATION STARTING ===")
        print("Step 1: Discovering schemas dynamically from local PostgreSQL...")
        db_catalog = harvest_database_schema()

        print("Step 2: Activating local Ollama embedding index...")
        retriever_instance = SchemaRetriever(db_catalog)
        print("=== CHANNELS OPERATIONAL AND SAFE ===\n")
    except Exception as exc:
        print(f"\nCRITICAL INITIALIZATION FAILURE: {exc}\n")
        raise exc
    yield


app = FastAPI(
    title="AdventureWorks Orchestration Gateway",
    version="2.0.0",
    lifespan=lifespan,
)


class QueryPayload(BaseModel):
    prompt: str = Field(..., min_length=5, max_length=600)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    history: list[dict[str, str]] | None = Field(default_factory=list)


class StandardResponse(BaseModel):
    query_id: str
    session_id: str
    status: str
    route: str
    payload: dict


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
            import ollama

            response = ollama.chat(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": request.prompt}],
            )
            chat_reply = response["message"]["content"].strip()
            return StandardResponse(
                query_id=query_id,
                session_id=request.session_id,
                status="General text response compiled.",
                route=INTENT_GENERAL,
                payload={"text_response": chat_reply},
            )

        # --- PHASE 4: CONTEXT ENRICHMENT FOR ANALYTICS ---
        rewritten_query = ContextEnrichmentEngine.rewrite_conversational_query(
            current_prompt=request.prompt, chat_history=request.history or []
        )
        target_query = ContextEnrichmentEngine.normalize_business_terms(rewritten_query)
        temporal_context = ContextEnrichmentEngine.get_temporal_context()
        domain_hints = ContextEnrichmentEngine.fetch_domain_guidance_hints(target_query)
        enriched_prompt = (
            f"{temporal_context}\n{domain_hints}\nNormalized User Question: {target_query}"
        )

        # --- PHASE 5: EXECUTION ORCHESTRATION PATHWAYS ---
        if not retriever_instance:
            raise RuntimeError("Schema vector retrieval index is offline.")

        # Match tables using vector weights from the enriched query context.
        base_top_k = max(TOP_K_TABLES, 8)
        matched_schemas = retriever_instance.retrieve_top_tables(enriched_prompt, top_k=base_top_k)

        # Compile the target question into raw Postgres SQL code.
        try:
            compiled_sql = generate_postgres_sql(
                enriched_prompt,
                matched_schemas,
                full_catalog_tables=list(retriever_instance.catalog.values()),
            )
        except RuntimeError:
            # Retry once with a broader schema candidate set in case retrieval was too narrow.
            retry_top_k = max(base_top_k + 7, 15)
            expanded_schemas = retriever_instance.retrieve_top_tables(
                enriched_prompt, top_k=retry_top_k
            )
            try:
                compiled_sql = generate_postgres_sql(
                    enriched_prompt,
                    expanded_schemas,
                    full_catalog_tables=list(retriever_instance.catalog.values()),
                )
            except RuntimeError:
                return StandardResponse(
                    query_id=query_id,
                    session_id=request.session_id,
                    status="SQL Generation Error",
                    route=INTENT_ANALYTICS,
                    payload={
                        "generated_sql": None,
                        "execution_error": "SQL generation failed.",
                    },
                )

        # Execute the query string on the database safely.
        columns, data_records = execute_query(compiled_sql)

        # Handle runtime database errors (e.g., bad syntax compiled by the model).
        if columns is None:
            # Try one self-heal regeneration pass using database error feedback.
            corrective_prompt = (
                f"{enriched_prompt}\n"
                "Previous SQL failed during PostgreSQL compilation/execution. "
                "The query violated execution constraints or failed database validation. "
                "Failed SQL:\n"
                f"{compiled_sql}\n"
                "Regenerate a corrected SQL query that fixes the error and remains "
                "within the provided schemas."
            )
            try:
                corrected_sql = generate_postgres_sql(
                    corrective_prompt,
                    matched_schemas,
                    full_catalog_tables=list(retriever_instance.catalog.values()),
                )
                retry_columns, retry_records = execute_query(corrected_sql)
                if retry_columns is not None:
                    formatted_retry_rows = [
                        dict(zip(retry_columns, row, strict=True)) for row in retry_records
                    ]
                    return StandardResponse(
                        query_id=query_id,
                        session_id=request.session_id,
                        status="Query executed successfully after automatic correction.",
                        route=INTENT_ANALYTICS,
                        payload={
                            "generated_sql": corrected_sql,
                            "execution_results": formatted_retry_rows[:25],
                            "total_records": len(formatted_retry_rows),
                            "auto_corrected": True,
                        },
                    )
                data_records = retry_records
                compiled_sql = corrected_sql
            except RuntimeError:
                pass

            return StandardResponse(
                query_id=query_id,
                session_id=request.session_id,
                status="SQL Execution Error",
                route=INTENT_ANALYTICS,
                payload={
                    "generated_sql": compiled_sql,
                    "execution_error": "SQL execution failed.",
                },
            )

        # Convert list of tuples into clean, key-value dictionaries for UI rendering.
        formatted_rows = [dict(zip(columns, row, strict=True)) for row in data_records]
        return StandardResponse(
            query_id=query_id,
            session_id=request.session_id,
            status="Query executed successfully.",
            route=INTENT_ANALYTICS,
            payload={
                "generated_sql": compiled_sql,
                "execution_results": formatted_rows[:25],
                "total_records": len(formatted_rows),
            },
        )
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
