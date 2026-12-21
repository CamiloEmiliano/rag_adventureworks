import logging
import re

import psycopg2

from config import DB_PARAMS, DB_QUERY_TIMEOUT_MS

logger = logging.getLogger(__name__)

READ_ONLY_SQL_REGEX = re.compile(
    r"^\s*(SELECT|WITH)\b",
    re.IGNORECASE,
)


def validate_sql_query(sql_query: str) -> str:
    """Ensure the generated SQL is a single, read-only SELECT/WITH statement."""
    if not isinstance(sql_query, str) or not sql_query.strip():
        raise ValueError("SQL query must be a non-empty string.")

    normalized = " ".join(sql_query.strip().split())
    if normalized.endswith(";"):
        normalized = normalized[:-1].rstrip()

    if "--" in normalized or "/*" in normalized or "*/" in normalized:
        raise ValueError("Only a single SQL statement is allowed.")

    if ";" in normalized:
        raise ValueError("Only a single SQL statement is allowed.")

    if not READ_ONLY_SQL_REGEX.match(normalized):
        raise ValueError("Only SELECT/WITH read-only queries are allowed.")

    if re.search(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|MERGE|REPLACE|UPSERT)\b",
        normalized,
        re.IGNORECASE,
    ):
        raise ValueError("Dangerous SQL keywords are not permitted.")

    return normalized


def get_db_connection():
    """
    Establishes and returns a connection to the PostgreSQL database.
    """
    try:
        return psycopg2.connect(**DB_PARAMS)
    except psycopg2.OperationalError as exc:
        raise RuntimeError(
            "Database connection failure. Ensure local PostgreSQL is running and "
            "credentials are valid."
        ) from exc


def harvest_database_schema() -> dict:
    """
    Queries the PostgreSQL information schema to extract live definitions
    of all user tables, columns, and data types.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    # Query all non-system tables
    query = """
        SELECT table_schema, table_name
        FROM information_schema.tables
        WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
          AND table_type = 'BASE TABLE';
    """
    cursor.execute(query)
    tables = cursor.fetchall()
    catalog = {}
    for schema, table in tables:
        # Fetch columns and data types for this table
        col_query = """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s
            ORDER BY ordinal_position;
        """
        cursor.execute(col_query, (schema, table))
        columns = cursor.fetchall()
        col_details = [f"{col[0]} ({col[1]})" for col in columns]
        full_name = f"{schema}.{table}"
        # Natural language description used by our semantic vector search
        description = (
            f"Table {full_name} containing columns: {', '.join([col[0] for col in columns])}. "
            f"This table belongs to the business domain of {schema}."
        )
        catalog[full_name] = {
            "schema": schema,
            "table_name": table,
            "columns": col_details,
            "description": description,
        }
    cursor.close()
    conn.close()
    return catalog


def execute_query(sql_query: str):
    """
    Executes a generated read-only SQL query and returns column headers and results."""
    try:
        validated_query = validate_sql_query(sql_query)
    except ValueError as exc:
        return None, str(exc)

    conn = get_db_connection()
    conn.set_session(readonly=True, autocommit=False)
    cursor = conn.cursor()
    try:
        cursor.execute("SET LOCAL statement_timeout = %s", (int(DB_QUERY_TIMEOUT_MS),))
        cursor.execute(validated_query)
        # Extract column headers dynamically from the cursor description
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        results = cursor.fetchall() if cursor.description else []
        conn.rollback()
        cursor.close()
        conn.close()
        return columns, results
    except Exception:
        logger.warning("Database query execution failed", exc_info=True)
        if conn:
            conn.rollback()
        if cursor:
            cursor.close()
        if conn:
            conn.close()
        return None, "Database query failed."


# Quick validation routine to run database.py directly
if __name__ == "__main__":
    print("Testing connection and schema harvest...")
    try:
        schemas = harvest_database_schema()
        print(f"Success! Harvested {len(schemas)} tables dynamically.")

        # Test a quick query execution
        cols, rows = execute_query("SELECT name FROM humanresources.department LIMIT 3;")
        print(f"Query Test (Columns): {cols}")
        print(f"Query Test (Rows): {rows}")
    except Exception as err:
        print(f"Test Failed: {err}")
