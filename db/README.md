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

Run from the repository root:

```bash
psql -v ON_ERROR_STOP=1 -U postgres -d AdventureWorks -f db/bootstrap.sql
```

The bootstrap is intentionally destructive: it drops and recreates the demo `person`, `humanresources`, `production`, and `sales` schemas. Use it only with the local demo database.

The included smoke test verifies:

- 12 expected base tables.
- 8 employee records.
- 60 order headers and 180 order-detail rows.
- Nine territory-product benchmark pairs.
- At least 20 order lines for each benchmark pair across 2012 and 2013.
- Representative employees hired in 2012.

## Re-run the Smoke Test

```bash
psql -v ON_ERROR_STOP=1 -U postgres -d AdventureWorks -f db/smoke_test.sql
```

## Docker Initialization

The scripts in `db/init/` are mounted into the Compose PostgreSQL service at `/docker-entrypoint-initdb.d` and applied in lexical order when the named database volume is first created. Recreating the volume is destructive and reruns the initialization scripts.
