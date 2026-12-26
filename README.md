# AdventureWorks Text-to-SQL RAG Copilot

A local, retrieval-augmented Text-to-SQL system that converts natural-language business questions into safe PostgreSQL queries for the AdventureWorks database.

The project combines a FastAPI orchestration gateway, a Streamlit chat UI, an Ollama-powered embedding and SQL-generation pipeline, and multiple SQL/intent guardrails to keep execution read-only and schema-aware.

## Features

- Natural language to SQL translation using a local Ollama code model.
- Retrieval-augmented schema selection with embedding similarity.
- Versioned LangChain prompts with bounded, join-aware schema/example packing and explicit omission reporting.
- LangChain multi-granularity retrieval across tables, views, column groups, relationships, metrics, approved functions, and validated few-shot examples.
- Typed query interpretation for entities, metrics, dimensions, filters, dates, grouping, ordering, explicit references, and unresolved ambiguity.
- A separate 33-case Text-to-SQL evaluation corpus with machine-readable aggregate and per-case benchmark reports.
- A local `ChatOllama` adapter behind the synchronous model protocol for interpretation, generation, conversational rewrite, and general chat.
- Explicit structural protocols for model, embedding, schema, SQL-validation, and database adapters.
- Bounded async offloading for startup, Ollama, retrieval, enrichment, and database work with request deadlines and concurrency limits.
- Dependency-safe liveness/readiness endpoints for process, database, Ollama models, schema catalog, and runtime state.
- A thin FastAPI transport layer backed by an injected analytics query service.
- Pooled PostgreSQL execution through a dedicated least-privilege role with server-side row caps, pagination, independent total counts, and maximum SQL length.
- Database-granted read authority independent of application SQL validation, with runtime DML, DDL, temp-object, and sequence privileges denied.
- PostgreSQL AST policy validation with explicit function/denial allowlists and a no-`ANALYZE` compilation check before execution.
- Dynamic table, view, constraint, index, relationship, and routine harvesting at startup.
- Versioned semantic metadata with schema-validated business descriptions, aliases, metrics, date roles, and approved join paths.
- Multi-turn conversational rewrite to resolve follow-up prompts and pronouns.
- Deterministic business-term normalization and domain join hints.
- Versioned, schema-validated few-shot SQL examples kept separate from evaluation holdout prompts.
- Intent routing between analytics queries and general chat responses.
- SQL safety controls:
  - Input guardrails against mutation keywords, SQL payloads, and jailbreak patterns.
  - Read-only SQL execution policy (SELECT/WITH only, single statement).
  - Schema/column validation against known catalog metadata.
  - Prompt-specific semantic checks for edge analytics requests.
- Auto-correction loop for SQL regeneration when validation fails.
- Localhost-only database host enforcement for safer local execution.
- Streamlit chat experience with rendered SQL and dataframe results.
- Utility scripts for Mermaid architecture image download and README-to-PDF generation.

## Tech Stack

- Language:
  - Python 3.10+
- Backend/API:
  - FastAPI
  - Uvicorn
  - Pydantic
- Frontend:
  - Streamlit
- Data Layer:
  - PostgreSQL
  - psycopg2
  - pglast
- LLM + Retrieval:
  - Ollama
  - LangChain Core
  - LangChain Ollama
  - NumPy (cosine similarity)
- Supporting Libraries:
  - requests
  - python-dotenv
- Testing:
  - unittest (standard library)

## Prerequisites

- Python 3.13 or newer.
- PostgreSQL running locally with an AdventureWorks database.
- Ollama installed and running locally.
- Ollama models pulled:

~~~bash
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:7b
~~~

## Installation & Setup

1. Clone the project locally.

~~~bash
git clone /home/caspe/practice/rag_samples/txt2sql_adventureworks
cd txt2sql_adventureworks
~~~

2. Create and activate a virtual environment.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
~~~

3. Install the locked dependencies and the local project.

Runtime-only installation:

~~~bash
python -m pip install --require-hashes -r requirements.lock.txt
python -m pip install --no-deps -e .
~~~

Development installation, including tests, linting, typing, build, audit, and documentation tools:

~~~bash
python -m pip install --require-hashes -r requirements-dev.lock.txt
python -m pip install --no-deps -e .
~~~

4. Configure environment variables.

The application loads configuration from the workspace `.env` file first, then falls back to `~/.env`. Start by copying the example file and updating the values.

~~~bash
cp .env.example .env
~~~

Expected variables:

- POSTGRES_USER and POSTGRES_PSWD (database bootstrap administrator only)
- APP_DATABASE_USER (runtime login; default: `adventureworks_readonly`)
- APP_DATABASE_PSWD (runtime login password; must be distinct from the admin identity)
- POSTGRES_HOST (local mode: `127.0.0.1`; Compose overrides this to `postgres`)
- POSTGRES_PORT
- POSTGRES_EXPOSE_PORT (Compose host port; default: `55432`)
- DB_ALLOWED_HOSTS (extra trusted database host names, comma-separated)
- APP_API_KEY
- API_AUTH_ENABLED (default: true)
- API_MAX_HISTORY_TURNS (default: 6; retains only the newest configured turns)
- DB_QUERY_TIMEOUT_MS (default: 10000)
- RUNTIME_MAX_CONCURRENCY (bounded blocking-operation concurrency; default: 4)
- RUNTIME_STARTUP_TIMEOUT_SECONDS (default: 180)
- RUNTIME_MODEL_TIMEOUT_SECONDS (default: 120)
- RUNTIME_ANALYTICS_TIMEOUT_SECONDS (default: 180)
- RUNTIME_HEALTH_TIMEOUT_SECONDS (dependency probe deadline; default: 3)
- PROMPT_CONTEXT_TOKEN_BUDGET (hard schema/example context budget; default: 6000 estimated tokens)
- GATEWAY_HEALTH_TIMEOUT (Streamlit readiness discovery timeout; default: 5)
- DB_POOL_MIN_SIZE and DB_POOL_MAX_SIZE (pooled connection bounds; defaults: 1 and 5)
- DB_MAX_QUERY_LENGTH (maximum generated SQL length; default: 20000)
- DB_MAX_RESULT_ROWS (server-side page cap; default: 1000)
- DB_DEFAULT_PAGE_SIZE (default execution page size; default: 25)
- GATEWAY_ALLOWED_HOSTS (extra trusted UI-to-gateway host names, comma-separated)
- GATEWAY_EXPOSE_PORT (default: `8000`)
- UI_EXPOSE_PORT (default: `8501`)
- OLLAMA_EXPOSE_PORT (optional Ollama profile; default: `11434`)

### Run with Docker Compose

The base Compose stack provides PostgreSQL, the FastAPI gateway, and the Streamlit UI. PostgreSQL initializes automatically from the scripts in `db/init/`, and the containers communicate over explicit Compose networks instead of host networking.

1. Prepare environment variables.

~~~bash
cp .env.example .env
~~~

2. Ensure Ollama is running on the host and exposes its API to containers. The default gateway endpoint is `http://host.docker.internal:11434`.

Pull the configured models on the host if needed:

~~~bash
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:7b
~~~

3. Build and start the base stack.

~~~bash
docker compose up --build
~~~

4. Access the application locally.

- Gateway: `http://127.0.0.1:8000/api/v1/query`
- Streamlit UI: `http://127.0.0.1:8501`
- PostgreSQL: `127.0.0.1:55432` with database `AdventureWorks`

The PostgreSQL volume is persisted between runs. To rerun first-run initialization from an empty database, remove the Compose PostgreSQL volume before restarting. For an existing development volume, apply the idempotent role script without resetting data:

~~~bash
docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /docker-entrypoint-initdb.d/003_runtime_role.sql'
~~~

### Run Ollama in Compose

An optional `ollama` profile keeps all model infrastructure inside Docker. Set the internal endpoint in `.env`, start the model service, pull the models, and then start the application services:

~~~bash
# Add to .env:
# OLLAMA_HOST=http://ollama:11434

docker compose --profile ollama up -d ollama
docker compose --profile ollama exec ollama ollama pull nomic-embed-text
docker compose --profile ollama exec ollama ollama pull qwen2.5-coder:7b
docker compose --profile ollama up --build
~~~

The database bootstrap is repeatable and resets only the demo `person`, `humanresources`, `production`, and `sales` schemas. It also creates or hardens a dedicated runtime login with database connect, schema usage, and read-only table/view privileges only. The gateway uses this runtime identity; it never needs the bootstrap administrator password. See [db/README.md](db/README.md) for manual native-PostgreSQL usage, privilege verification, and smoke-test details.

## Usage

### Start the API Gateway

The gateway initializes schema metadata, computes table embeddings, and serves the query endpoint.

~~~bash
python3 src/api_gateway.py
~~~

Default endpoint:

- http://127.0.0.1:8000/api/v1/query

Dependency endpoints:

- `GET /health/live` reports process liveness without consulting external systems.
- `GET /health/ready` checks database, Ollama model availability, schema-retriever state, and runtime state; it returns `503` with sanitized dependency details when not ready.

Health checks never generate SQL or embeddings and never execute analytics queries. The Streamlit client discovers the gateway through readiness GETs rather than a synthetic analytics request.

The port auto-increments if busy; override with GATEWAY_PORT.

### Semantic Metadata

The versioned AdventureWorks semantic catalog lives in `src/semantic_layer/adventureworks_v1.json`. It provides curated relation and column meanings, synonyms, metric definitions, canonical date columns, approved join paths, ambiguity guidance, and searchable relationship descriptions.

Gateway startup validates every semantic relation, column, relationship, metric, date, join path, and approved routine against the live Phase 11 schema snapshot. The application fails fast if a metadata reference is stale. The default catalog and its JSON resource are included in the Python wheel and Docker runtime.

To add new business meaning, create the next semantic version, update the loader's default version only after schema validation passes, and keep prompts and model-client code independent from the catalog format.

### Runtime Adapter Protocols

`src/protocols.py` defines the structural boundaries for chat and embedding model clients, embedding functions, schema harvesting and retrieval, SQL generation, the three SQL-validation stages, and legacy or paged read-only database execution. The protocols mirror the current function and object shapes, so they provide replaceable contracts without adding wrapper layers or changing runtime behavior.

The synchronous `OllamaChatModelAdapter` maps application chat dictionaries to LangChain messages, invokes local `ChatOllama`, and returns the existing nested Ollama response shape. Generation, conversational rewrite, and general chat use this adapter without changing retry budgets, async offloading, or operation deadlines. `OllamaQueryAnalysisAdapter` requests a validated Pydantic `QueryAnalysis` through the same local backend and merges it with deterministic semantic-catalog extraction. Exact user intent is preserved, schema retrieval receives the structured facets, ambiguous requests clarify before retrieval or generation, and provider failure degrades to the semantic-only plan. `OllamaEmbeddingsAdapter` implements LangChain's `Embeddings` interface for local query and batch vectors while preserving the existing callable facade and failure shape. Future orchestration refactors can inject alternate implementations by satisfying these contracts.

`src/query_service.py` owns analytics orchestration: conversational rewriting, structured interpretation, schema retrieval, bounded generation retry, read-only execution, automatic correction, and response assembly. The FastAPI handler handles authentication, request guardrails, route selection, and HTTP error mapping, then injects the current adapters into `QueryService`. `SchemaRetriever` stores LangChain `Document` records in an in-memory vector store at relation, column-group, relationship, metric, approved-function, view, and validated-example granularity. Every document retains its source catalog and relation provenance; the public table retrieval method filters to table/view documents and keeps deterministic table ordering, while `retrieve_documents()` and `as_langchain_retriever()` expose independent granularities.

`src/prompts/` owns versioned LangChain templates for analytics context, conversational rewrite, structured interpretation, SQL generation, schema repair, execution correction, and general chat. The context packer deduplicates schema candidates, prioritizes required relations and relationships, estimates prompt tokens, enforces the configured hard budget, and returns omitted relation/example/relationship identifiers. Required join-path endpoints are retained before optional candidate or example text; omission metadata is logged and remains available for later packing/evaluation consumers.

`src/retry_policy.py` centralizes the Phase 16 attempt budgets and failure classes. Input rejection and ambiguity never trigger SQL generation; insufficient retrieval abstains; schema/model generation receives one broader-retrieval retry after the initial attempt; generated SQL receives up to three in-call schema-repair attempts; database execution receives one correction pass. Exhausted states return sanitized terminal responses, while unexpected adapter faults still propagate to the gateway's 500 boundary.

`src/sql_policy.py` parses generated SQL with PostgreSQL's grammar, requires one read-only `SELECT` tree, rejects comments, mutation/locking clauses, unapproved functions, and uncatalogued relations, and preserves the existing schema/column and semantic checks. `src/database.py` uses `APP_DATABASE_*` for a dedicated runtime login and closes its lazy bounded pool with the FastAPI lifespan. Database authorization independently denies DML, DDL, temporary-object creation, sequence use, and inherited privilege escalation even when application validation is bypassed; transaction-level read-only mode remains an additional boundary. Before counting rows, `execute_query_page()` compiles the validated query with `EXPLAIN (FORMAT JSON)` without `ANALYZE`, then wraps the original read-only SQL in server-side count and paged queries. `QueryService` receives at most its configured page size while retaining the true `total_records` value for the existing API response shape. The older `execute_query()` tuple function remains as a capped compatibility facade.

`src/async_runtime.py` offloads synchronous startup, Ollama, embedding/retrieval, and database orchestration work to a bounded thread pool. Admission and execution share one deadline, timed-out or cancelled callers stop waiting without releasing a worker slot early, and shutdown waits for submitted work before the database pool closes. Deadline failures return a sanitized 504 response while unexpected adapter failures retain the 500 boundary.

~~~bash
GATEWAY_PORT=8001 python3 src/api_gateway.py
~~~

### Curated Few-Shot Examples

The versioned SQL corpus lives in `src/few_shot/adventureworks_v1.json`. Each example declares its capability categories, required relations, relationships, join paths, expected output columns, and standalone question when it represents a conversational follow-up. Examples are validated knowledge and indexed as provenance-bearing retrieval documents, but selection and prompt injection remain controlled by the later few-shot retrieval phase.

The separate evaluation package lives in `src/evaluation/`. Its 33-case corpus includes all reserved holdout questions, representative retrieval/join/aggregation/conversational cases, explicit expected clarifications, and unsupported abstention cases. The runner records retrieval and bridge recall, join correctness, schema hallucination, SQL validity, execution and correction behavior, outcome and result correctness, and p50/p95 latency. See [eval/README.md](eval/README.md) for the static validation and live baseline commands.

Reserved evaluation questions live in the separate `evaluation_holdout_v1.json` manifest. Catalog validation rejects duplicate, undeclared, or holdout-colliding questions. With PostgreSQL running, validate schema references, semantic join paths, read-only SQL, and PostgreSQL explainability in one command:

~~~bash
make validate-few-shot
~~~

### Start the Streamlit UI

Run in a second terminal with the same virtual environment active.

~~~bash
streamlit run src/user_interface.py
~~~

Optional UI runtime variables:

- GATEWAY_URL
- GATEWAY_CONNECT_TIMEOUT (default: 10)
- GATEWAY_READ_TIMEOUT (default: 180)

### Development Quality Commands

Use the project `Makefile` from the repository root:

~~~bash
make test
make coverage
make lint
make format-check
make typecheck
make build
make audit
make validate-database-role  # Requires initialized PostgreSQL runtime credentials
make validate-evaluation
make evaluate  # Requires configured local PostgreSQL and Ollama models
make validate-few-shot  # Requires the configured PostgreSQL database
~~~

Regenerate both hashed dependency lock files after changing dependencies:

~~~bash
make lock
~~~

The combined target runs the complete quality suite. Current lint and typing findings are addressed in the next implementation phase.

~~~bash
make quality
~~~

### Optional documentation utilities

Generate PDF from README:

~~~bash
python3 src/generate_pdf.py
~~~

## Project Structure

~~~text
txt2sql_adventureworks/
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── Dockerfile
├── docker-compose.yml
├── eval/
│   ├── README.md
│   └── baseline_report.json
├── db/
│   ├── README.md
│   ├── bootstrap.sql
│   ├── init/
│   │   ├── 001_schema.sql
│   │   ├── 002_seed.sql
│   │   └── 003_runtime_role.sql
│   └── smoke_test.sql
├── generate_project_uml.py
├── project_uml.png
├── requirements.txt
├── src/
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── ollama_embeddings.py
│   │   ├── ollama_model.py
│   │   └── query_interpretation.py
│   ├── api_gateway.py
│   ├── async_runtime.py
│   ├── config.py
│   ├── database.py
│   ├── embeddings.py
│   ├── enrichment.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── adventureworks_v1.json
│   │   ├── dataset.py
│   │   ├── models.py
│   │   └── runner.py
│   ├── few_shot/
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── adventureworks_v1.json
│   │   ├── catalog.py
│   │   └── evaluation_holdout_v1.json
│   ├── generate_pdf.py
│   ├── generator.py
│   ├── guardrails.py
│   ├── health.py
│   ├── models.py
│   ├── prompt.txt
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── packing.py
│   │   └── templates.py
│   ├── protocols.py
│   ├── query_service.py
│   ├── retriever.py
│   ├── retry_policy.py
│   ├── router.py
│   ├── semantic_layer/
│   │   ├── __init__.py
│   │   ├── adventureworks_v1.json
│   │   └── catalog.py
│   ├── settings.py
│   ├── sql_policy.py
│   └── user_interface.py
└── tests/
    ├── test_api_gateway_port.py
    ├── test_database_role_integration.py
    ├── test_database_sql_validation.py
    ├── test_enrichment_normalization.py
    ├── test_evaluation.py
    ├── test_generator_schema_validation.py
    ├── test_guardrails.py
    ├── test_ollama_embeddings_adapter.py
    ├── test_ollama_model_adapter.py
    ├── test_prompts.py
    ├── test_query_analysis.py
    ├── test_router_classification.py
    ├── test_router_import.py
    ├── test_sql_policy.py
    └── test_user_interface_success_handling.py
~~~
