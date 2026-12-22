\set ON_ERROR_STOP on

\getenv bootstrap_database_user POSTGRES_USER
\getenv runtime_database_user APP_DATABASE_USER
\getenv runtime_database_password APP_DATABASE_PSWD

SELECT current_database() AS runtime_database \gset
SELECT
    NULLIF(:'bootstrap_database_user', '') IS NOT NULL
    AND NULLIF(:'runtime_database_user', '') IS NOT NULL
    AND NULLIF(:'runtime_database_password', '') IS NOT NULL
    AND lower(:'bootstrap_database_user') <> lower(:'runtime_database_user')
    AS runtime_role_configured
\gset

\if :runtime_role_configured
\else
    \echo 'POSTGRES_USER, APP_DATABASE_USER, and APP_DATABASE_PSWD are required, and application and bootstrap roles must differ.'
    \quit 1
\endif

SELECT format(
    'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT '
    'NOREPLICATION NOBYPASSRLS PASSWORD %L',
    :'runtime_database_user',
    :'runtime_database_password'
)
WHERE NOT EXISTS (
    SELECT 1
    FROM pg_catalog.pg_roles
    WHERE rolname = :'runtime_database_user'
)
\gexec

SELECT format(
    'ALTER ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT '
    'NOREPLICATION NOBYPASSRLS PASSWORD %L',
    :'runtime_database_user',
    :'runtime_database_password'
)
\gexec

SELECT format('REVOKE %I FROM %I', granted_role.rolname, member.rolname)
FROM pg_catalog.pg_auth_members AS membership
JOIN pg_catalog.pg_roles AS granted_role
    ON granted_role.oid = membership.roleid
JOIN pg_catalog.pg_roles AS member
    ON member.oid = membership.member
WHERE member.rolname = :'runtime_database_user'
\gexec

SELECT format(
    'ALTER ROLE %I IN DATABASE %I SET default_transaction_read_only = on',
    :'runtime_database_user',
    :'runtime_database'
)
\gexec

REVOKE ALL PRIVILEGES ON DATABASE :"runtime_database" FROM PUBLIC;
REVOKE ALL PRIVILEGES ON DATABASE :"runtime_database" FROM :"runtime_database_user";
GRANT CONNECT ON DATABASE :"runtime_database" TO :"runtime_database_user";

REVOKE ALL PRIVILEGES ON SCHEMA public, person, humanresources, production, sales FROM PUBLIC;
REVOKE ALL PRIVILEGES ON SCHEMA public, person, humanresources, production, sales
    FROM :"runtime_database_user";
GRANT USAGE ON SCHEMA person, humanresources, production, sales
    TO :"runtime_database_user";

REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA person, humanresources, production, sales
    FROM PUBLIC;
REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA person, humanresources, production, sales
    FROM :"runtime_database_user";
GRANT SELECT ON ALL TABLES IN SCHEMA person, humanresources, production, sales
    TO :"runtime_database_user";

REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA person, humanresources, production, sales
    FROM PUBLIC;
REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA person, humanresources, production, sales
    FROM :"runtime_database_user";

REVOKE ALL PRIVILEGES ON ALL FUNCTIONS IN SCHEMA public, person, humanresources, production, sales
    FROM PUBLIC;
REVOKE ALL PRIVILEGES ON ALL FUNCTIONS IN SCHEMA public, person, humanresources, production, sales
    FROM :"runtime_database_user";

ALTER DEFAULT PRIVILEGES IN SCHEMA person, humanresources, production, sales
    REVOKE ALL ON TABLES FROM PUBLIC;
ALTER DEFAULT PRIVILEGES IN SCHEMA person, humanresources, production, sales
    REVOKE ALL ON TABLES FROM :"runtime_database_user";
ALTER DEFAULT PRIVILEGES IN SCHEMA person, humanresources, production, sales
    GRANT SELECT ON TABLES TO :"runtime_database_user";

ALTER DEFAULT PRIVILEGES IN SCHEMA person, humanresources, production, sales
    REVOKE ALL ON SEQUENCES FROM PUBLIC;
ALTER DEFAULT PRIVILEGES IN SCHEMA person, humanresources, production, sales
    REVOKE ALL ON SEQUENCES FROM :"runtime_database_user";

ALTER DEFAULT PRIVILEGES IN SCHEMA public, person, humanresources, production, sales
    REVOKE ALL ON FUNCTIONS FROM PUBLIC;
ALTER DEFAULT PRIVILEGES IN SCHEMA public, person, humanresources, production, sales
    REVOKE ALL ON FUNCTIONS FROM :"runtime_database_user";
