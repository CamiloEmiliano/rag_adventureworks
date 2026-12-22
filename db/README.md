# Local AdventureWorks Demo Database

This directory contains a small, deterministic, relationally faithful subset of AdventureWorks for local development, testing, and portfolio demos. It is not the complete AdventureWorks OLTP dataset.

The bootstrap creates 12 tables across four AdventureWorks domains:

- `person`
- `humanresources`
- `production`
- `sales`

The seed data supports the project’s current demonstration paths, including employee hiring queries, department joins, product inventory, and 2012-2013 territory/product revenue and growth analysis.

## Requirements

- PostgreSQL 16 or newer.
- The `psql` client.
- An existing database named `AdventureWorks`.

## Create the Database

```bash
psql -U postgres -c 'CREATE DATABASE "AdventureWorks";'
```

## Bootstrap and Smoke Test

Set the environment with the admin and runtime identities, then run from the repository root:

```bash
set -a
. ./.env
set +a
PGPASSWORD="$POSTGRES_PSWD" psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d AdventureWorks -f db/bootstrap.sql
```

The bootstrap is intentionally destructive: it drops and recreates the demo `person`, `humanresources`, `production`, and `sales` schemas. Use it only with the local demo database. `003_runtime_role.sql` then creates or hardens `APP_DATABASE_USER`, resets any inherited memberships, revokes direct privileges, grants only database `CONNECT`, schema `USAGE`, and `SELECT` on current and future tables/views, and sets read-only as the role default.

The included smoke test verifies:

- 12 expected base tables.
- 8 employee records.
- 60 order headers and 180 order-detail rows.
- Nine territory-product benchmark pairs.
- At least 20 order lines for each benchmark pair across 2012 and 2013.
- Representative employees hired in 2012.

## Verify Runtime Authorization

The opt-in integration test connects as the runtime role, disables its session-level read-only default, and verifies that DML and DDL still fail through PostgreSQL authorization:

```bash
TEST_APP_DATABASE_USER="$APP_DATABASE_USER" \
TEST_APP_DATABASE_PSWD="$APP_DATABASE_PSWD" \
TEST_POSTGRES_HOST=127.0.0.1 \
TEST_POSTGRES_PORT="${POSTGRES_EXPOSE_PORT:-5432}" \
make validate-database-role
```

Set `TEST_DATABASE_NAME` when validating a database other than `AdventureWorks`.

## Re-run the Smoke Test

```bash
PGPASSWORD="$POSTGRES_PSWD" psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d AdventureWorks -f db/smoke_test.sql
```

## Docker Initialization

The scripts in `db/init/` are mounted into the Compose PostgreSQL service at `/docker-entrypoint-initdb.d` and applied in lexical order when the named database volume is first created. Recreating the volume is destructive and reruns the initialization scripts. To harden an existing volume without replacing data, execute `003_runtime_role.sql` inside the PostgreSQL container with the admin and runtime variables already configured by Compose.
