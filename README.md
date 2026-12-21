# AdventureWorks Text-to-SQL RAG Copilot

A local, retrieval-augmented Text-to-SQL system that converts natural-language business questions into safe PostgreSQL queries for the AdventureWorks database.

The project combines a FastAPI orchestration gateway, a Streamlit chat UI, an Ollama-powered embedding and SQL-generation pipeline, and multiple SQL/intent guardrails to keep execution read-only and schema-aware.

## Features

- Natural language to SQL translation using a local Ollama code model.
- Retrieval-augmented schema selection with embedding similarity.
- Dynamic schema harvesting from PostgreSQL information_schema at startup.
- Multi-turn conversational rewrite to resolve follow-up prompts and pronouns.
- Deterministic business-term normalization and domain join hints.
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
- LLM + Retrieval:
  - Ollama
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

- POSTGRES_USER
- POSTGRES_PSWD
- POSTGRES_HOST (must be localhost or 127.0.0.1)
- POSTGRES_PORT
- APP_API_KEY
- API_AUTH_ENABLED (default: true)
- DB_QUERY_TIMEOUT_MS (default: 10000)

### Run with Docker

This Docker setup is designed for Linux and assumes PostgreSQL and Ollama are already running on the host machine.

1. Prepare environment variables.

~~~bash
cp .env.example .env
~~~

2. Ensure host services are available.

- PostgreSQL must be reachable at `127.0.0.1:5432`
- Ollama must be running at `127.0.0.1:11434`

3. Build and start the containers.

~~~bash
docker compose up --build
~~~

4. Access the application locally.

- Gateway: `http://127.0.0.1:8000/api/v1/query`
- Streamlit UI: `http://127.0.0.1:8501`

The compose file uses `network_mode: host` so the containers can keep using the project’s localhost-only database and gateway restrictions.

5. Create and seed the local AdventureWorks demo database.

~~~bash
psql -U postgres -c 'CREATE DATABASE "AdventureWorks";'
psql -v ON_ERROR_STOP=1 -U postgres -d AdventureWorks -f db/bootstrap.sql
~~~

The bootstrap is repeatable and resets only the demo `person`, `humanresources`, `production`, and `sales` schemas. See [db/README.md](db/README.md) for scope and smoke-test details.

## Usage

### Start the API Gateway

The gateway initializes schema metadata, computes table embeddings, and serves the query endpoint.

~~~bash
python3 src/api_gateway.py
~~~

Default endpoint:

- http://127.0.0.1:8000/api/v1/query

The port auto-increments if busy; override with GATEWAY_PORT.

~~~bash
GATEWAY_PORT=8001 python3 src/api_gateway.py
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
├── calc.py
├── docker-compose.yml
├── db/
│   ├── README.md
│   ├── bootstrap.sql
│   ├── init/
│   │   ├── 001_schema.sql
│   │   └── 002_seed.sql
│   └── smoke_test.sql
├── generate_project_uml.py
├── project_uml.png
├── requirements.txt
├── src/
│   ├── api_gateway.py
│   ├── config.py
│   ├── database.py
│   ├── embeddings.py
│   ├── enrichment.py
│   ├── generate_pdf.py
│   ├── generator.py
│   ├── guardrails.py
│   ├── prompt.txt
│   ├── retriever.py
│   ├── router.py
│   └── user_interface.py
└── tests/
    ├── test_api_gateway_port.py
    ├── test_database_sql_validation.py
    ├── test_enrichment_normalization.py
    ├── test_generator_schema_validation.py
    ├── test_guardrails.py
    ├── test_router_classification.py
    ├── test_router_import.py
    └── test_user_interface_success_handling.py
~~~
