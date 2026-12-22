\set ON_ERROR_STOP on

\echo 'Resetting and seeding the local AdventureWorks demo schema...'

BEGIN;
\ir init/001_schema.sql
\ir init/002_seed.sql
\ir init/003_runtime_role.sql
COMMIT;

\ir smoke_test.sql

\echo 'AdventureWorks demo database is ready.'
