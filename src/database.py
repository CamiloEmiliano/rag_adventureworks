import logging
import re
from collections.abc import Collection
from threading import Lock
from typing import TYPE_CHECKING, Any

import psycopg2
from psycopg2 import pool as psycopg2_pool
from psycopg2 import sql

from config import (
    DB_DEFAULT_PAGE_SIZE,
    DB_MAX_QUERY_LENGTH,
    DB_MAX_RESULT_ROWS,
    DB_PARAMS,
    DB_POOL_MAX_SIZE,
    DB_POOL_MIN_SIZE,
    DB_QUERY_TIMEOUT_MS,
)
from models import (
    ColumnMetadata,
    ConstraintKind,
    ConstraintMetadata,
    DatabaseQueryPage,
    IndexMetadata,
    RelationKind,
    RelationMetadata,
    RelationshipMetadata,
    RoutineKind,
    RoutineMetadata,
    SchemaCatalog,
)
from protocols import DatabaseExecutionResult, DatabasePageExecutionResult

if TYPE_CHECKING:
    from protocols import (
        DatabaseExecutionProvider,
        PagedDatabaseExecutionProvider,
        ReadOnlySqlValidator,
        SchemaCatalogProvider,
    )

logger = logging.getLogger(__name__)

_connection_pool: psycopg2_pool.ThreadedConnectionPool | None = None
_connection_pool_lock = Lock()

READ_ONLY_SQL_REGEX = re.compile(
    r"^\s*(SELECT|WITH)\b",
    re.IGNORECASE,
)

RELATION_METADATA_QUERY = """
    SELECT
        namespace.nspname AS schema_name,
        relation.relname AS relation_name,
        relation.relkind::text AS relation_kind,
        obj_description(relation.oid, 'pg_class') AS relation_comment,
        CASE
            WHEN relation.reltuples >= 0 THEN relation.reltuples::bigint
            ELSE NULL
        END AS estimated_row_count,
        attribute.attname AS column_name,
        attribute.attnum AS ordinal_position,
        format_type(attribute.atttypid, attribute.atttypmod) AS data_type,
        column_type.typname AS udt_name,
        NOT attribute.attnotnull AS is_nullable,
        pg_get_expr(default_value.adbin, default_value.adrelid) AS column_default,
        CASE
            WHEN column_stats.n_distinct >= 0
                THEN ceil(column_stats.n_distinct)::bigint
            WHEN column_stats.n_distinct < 0 AND relation.reltuples > 0
                THEN ceil(abs(column_stats.n_distinct) * relation.reltuples)::bigint
            ELSE NULL
        END AS estimated_cardinality
    FROM pg_catalog.pg_class AS relation
    JOIN pg_catalog.pg_namespace AS namespace
        ON namespace.oid = relation.relnamespace
    LEFT JOIN pg_catalog.pg_attribute AS attribute
        ON attribute.attrelid = relation.oid
       AND attribute.attnum > 0
       AND NOT attribute.attisdropped
    LEFT JOIN pg_catalog.pg_type AS column_type
        ON column_type.oid = attribute.atttypid
    LEFT JOIN pg_catalog.pg_attrdef AS default_value
        ON default_value.adrelid = relation.oid
       AND default_value.adnum = attribute.attnum
    LEFT JOIN pg_catalog.pg_stats AS column_stats
        ON column_stats.schemaname = namespace.nspname
       AND column_stats.tablename = relation.relname
       AND column_stats.attname = attribute.attname
    WHERE namespace.nspname NOT IN ('pg_catalog', 'information_schema')
      AND namespace.nspname NOT LIKE 'pg_%'
      AND relation.relkind IN ('r', 'p', 'v', 'm')
    ORDER BY namespace.nspname, relation.relname, attribute.attnum;
"""

CONSTRAINT_METADATA_QUERY = """
    SELECT
        source_namespace.nspname AS source_schema,
        source_relation.relname AS source_relation,
        constraint_definition.conname AS constraint_name,
        constraint_definition.contype::text AS constraint_type,
        ARRAY(
            SELECT source_attribute.attname
            FROM unnest(
                COALESCE(constraint_definition.conkey, ARRAY[]::smallint[])
            ) WITH ORDINALITY AS key_column(attnum, position)
            JOIN pg_catalog.pg_attribute AS source_attribute
                ON source_attribute.attrelid = constraint_definition.conrelid
               AND source_attribute.attnum = key_column.attnum
            ORDER BY key_column.position
        ) AS source_columns,
        target_namespace.nspname AS target_schema,
        target_relation.relname AS target_relation,
        ARRAY(
            SELECT target_attribute.attname
            FROM unnest(
                COALESCE(constraint_definition.confkey, ARRAY[]::smallint[])
            ) WITH ORDINALITY AS key_column(attnum, position)
            JOIN pg_catalog.pg_attribute AS target_attribute
                ON target_attribute.attrelid = constraint_definition.confrelid
               AND target_attribute.attnum = key_column.attnum
            ORDER BY key_column.position
        ) AS target_columns,
        pg_get_constraintdef(constraint_definition.oid, true) AS definition,
        constraint_definition.convalidated AS is_validated,
        constraint_definition.condeferrable AS is_deferrable,
        constraint_definition.condeferred AS initially_deferred,
        constraint_definition.confupdtype::text AS on_update,
        constraint_definition.confdeltype::text AS on_delete,
        constraint_definition.confmatchtype::text AS match_type
    FROM pg_catalog.pg_constraint AS constraint_definition
    JOIN pg_catalog.pg_class AS source_relation
        ON source_relation.oid = constraint_definition.conrelid
    JOIN pg_catalog.pg_namespace AS source_namespace
        ON source_namespace.oid = source_relation.relnamespace
    LEFT JOIN pg_catalog.pg_class AS target_relation
        ON target_relation.oid = constraint_definition.confrelid
    LEFT JOIN pg_catalog.pg_namespace AS target_namespace
        ON target_namespace.oid = target_relation.relnamespace
    WHERE source_namespace.nspname NOT IN ('pg_catalog', 'information_schema')
      AND source_namespace.nspname NOT LIKE 'pg_%'
      AND constraint_definition.contype IN ('p', 'u', 'f', 'c', 'x', 'n')
    ORDER BY source_namespace.nspname,
             source_relation.relname,
             constraint_definition.conname;
"""

INDEX_METADATA_QUERY = """
    SELECT
        namespace.nspname AS schema_name,
        relation.relname AS relation_name,
        index_relation.relname AS index_name,
        index_definition.indisunique AS is_unique,
        index_definition.indisprimary AS is_primary,
        index_definition.indisvalid AS is_valid,
        index_definition.indisready AS is_ready,
        ARRAY(
            SELECT pg_get_indexdef(
                index_definition.indexrelid,
                key_position,
                true
            )
            FROM generate_series(1, index_definition.indnkeyatts) AS key_position
            ORDER BY key_position
        ) AS indexed_columns,
        pg_get_indexdef(index_definition.indexrelid) AS definition,
        pg_get_expr(index_definition.indpred, index_definition.indrelid) AS predicate
    FROM pg_catalog.pg_index AS index_definition
    JOIN pg_catalog.pg_class AS relation
        ON relation.oid = index_definition.indrelid
    JOIN pg_catalog.pg_class AS index_relation
        ON index_relation.oid = index_definition.indexrelid
    JOIN pg_catalog.pg_namespace AS namespace
        ON namespace.oid = relation.relnamespace
    WHERE namespace.nspname NOT IN ('pg_catalog', 'information_schema')
      AND namespace.nspname NOT LIKE 'pg_%'
    ORDER BY namespace.nspname, relation.relname, index_relation.relname;
"""

ROUTINE_METADATA_QUERY = """
    SELECT
        namespace.nspname AS schema_name,
        procedure.proname AS routine_name,
        procedure.prokind::text AS routine_kind,
        pg_get_function_identity_arguments(procedure.oid) AS identity_arguments,
        pg_get_function_result(procedure.oid) AS result_type,
        language.lanname AS language,
        procedure.provolatile::text AS volatility,
        procedure.proparallel::text AS parallel_safety,
        procedure.prosecdef AS is_security_definer,
        pg_get_functiondef(procedure.oid) AS definition
    FROM pg_catalog.pg_proc AS procedure
    JOIN pg_catalog.pg_namespace AS namespace
        ON namespace.oid = procedure.pronamespace
    JOIN pg_catalog.pg_language AS language
        ON language.oid = procedure.prolang
    WHERE namespace.nspname NOT IN ('pg_catalog', 'information_schema')
      AND namespace.nspname NOT LIKE 'pg_%'
      AND procedure.prokind IN ('f', 'p')
    ORDER BY namespace.nspname,
             procedure.proname,
             pg_get_function_identity_arguments(procedure.oid);
"""

RELATION_KIND_MAP = {
    "r": RelationKind.TABLE,
    "p": RelationKind.TABLE,
    "v": RelationKind.VIEW,
    "m": RelationKind.VIEW,
}
CONSTRAINT_KIND_MAP = {
    "p": ConstraintKind.PRIMARY_KEY,
    "u": ConstraintKind.UNIQUE,
    "f": ConstraintKind.FOREIGN_KEY,
    "c": ConstraintKind.CHECK,
    "x": ConstraintKind.EXCLUDE,
    "n": ConstraintKind.NOT_NULL,
}
ACTION_MAP = {
    "a": "no_action",
    "r": "restrict",
    "c": "cascade",
    "n": "set_null",
    "d": "set_default",
}
MATCH_TYPE_MAP = {
    "f": "full",
    "p": "partial",
    "s": "simple",
}
VOLATILITY_MAP = {
    "v": "volatile",
    "s": "stable",
    "i": "immutable",
}
PARALLEL_SAFETY_MAP = {
    "u": "unsafe",
    "r": "restricted",
    "s": "safe",
}
MUTATING_ROUTINE_SQL_REGEX = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|TRUNCATE|GRANT|REVOKE|CALL|COPY)\b|"
    r"\b(CREATE|ALTER|DROP)\s+(TABLE|VIEW|MATERIALIZED\s+VIEW|INDEX|SCHEMA|SEQUENCE|TYPE|ROLE)",
    re.IGNORECASE,
)
SENSITIVE_SAMPLE_NAME_PARTS = (
    "address",
    "card",
    "credit",
    "email",
    "firstname",
    "lastname",
    "login",
    "middlename",
    "nationalid",
    "password",
    "phone",
    "secret",
    "ssn",
    "suffix",
    "title",
    "token",
)
CATEGORICAL_SAMPLE_NAME_PARTS = (
    "class",
    "code",
    "color",
    "flag",
    "group",
    "line",
    "status",
    "style",
    "type",
)


def validate_sql_query(sql_query: str) -> str:
    """Ensure the generated SQL is a single, read-only SELECT/WITH statement."""
    if not isinstance(sql_query, str) or not sql_query.strip():
        raise ValueError("SQL query must be a non-empty string.")
    if len(sql_query) > DB_MAX_QUERY_LENGTH:
        raise ValueError("SQL query exceeds the maximum permitted length.")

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


def initialize_connection_pool() -> psycopg2_pool.ThreadedConnectionPool:
    """Create the process-local database pool once and return it."""
    global _connection_pool
    with _connection_pool_lock:
        if _connection_pool is None:
            try:
                _connection_pool = psycopg2_pool.ThreadedConnectionPool(
                    DB_POOL_MIN_SIZE,
                    DB_POOL_MAX_SIZE,
                    **DB_PARAMS,
                )
            except psycopg2.OperationalError as exc:
                raise RuntimeError(
                    "Database connection failure. Ensure local PostgreSQL is running and "
                    "credentials are valid."
                ) from exc
        return _connection_pool


def get_db_connection():
    """Borrow one connection from the process-local PostgreSQL pool."""
    try:
        return initialize_connection_pool().getconn()
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            "Database connection failure. Ensure local PostgreSQL is running and "
            "credentials are valid."
        ) from exc


def release_db_connection(connection: Any, *, discard: bool = False) -> None:
    """Return a connection to the pool, optionally discarding a broken session."""
    pool = _connection_pool
    if pool is None:
        connection.close()
        return
    try:
        if not discard:
            connection.rollback()
            connection.set_session(
                readonly=False,
                autocommit=False,
                isolation_level="READ COMMITTED",
            )
        pool.putconn(connection, close=discard)
    except Exception:
        logger.debug("Closing database connection outside the active pool", exc_info=True)
        connection.close()


def close_connection_pool() -> None:
    """Close every pooled database connection during application shutdown."""
    global _connection_pool
    with _connection_pool_lock:
        pool = _connection_pool
        _connection_pool = None
    if pool is not None:
        pool.closeall()


def _is_safe_sample_column(column_name: str, data_type: str) -> bool:
    """Return whether a column can safely contribute representative values."""
    normalized_name = column_name.lower()
    normalized_type = data_type.lower()
    if any(part in normalized_name for part in SENSITIVE_SAMPLE_NAME_PARTS):
        return False
    if normalized_name == "id" or normalized_name.endswith("id"):
        return False
    if any(token in normalized_type for token in ("bool", "date", "time", "numeric")):
        return True
    if any(
        token in normalized_type
        for token in ("smallint", "integer", "bigint", "real", "double precision")
    ):
        return True
    return any(part in normalized_name for part in CATEGORICAL_SAMPLE_NAME_PARTS) and any(
        token in normalized_type for token in ("char", "text")
    )


def _sanitize_sample_value(value: Any) -> str:
    """Normalize a sampled database value into a bounded metadata string."""
    normalized = re.sub(r"[\x00-\x1f\x7f]", " ", str(value))
    normalized = " ".join(normalized.split())
    if len(normalized) <= 80:
        return normalized
    return f"{normalized[:77]}..."


def _classify_routine_read_only(
    signature: str,
    routine_type: RoutineKind,
    language: str,
    volatility: str,
    parallel_safety: str,
    is_security_definer: bool,
    definition: str,
    approved_read_only_functions: frozenset[str],
) -> tuple[bool, str]:
    """Conservatively classify routines without granting execution authority."""
    if routine_type is RoutineKind.PROCEDURE:
        return False, "metadata only: procedures are never approved for generated SQL"
    if is_security_definer:
        return False, "metadata only: security-definer routines are not automatically trusted"
    if language.lower() != "sql":
        return False, "metadata only: only SQL-language functions are eligible"
    if volatility == "volatile" or parallel_safety == "unsafe":
        return False, "metadata only: volatile or parallel-unsafe routines are not trusted"
    if MUTATING_ROUTINE_SQL_REGEX.search(definition):
        return False, "metadata only: routine definition contains a mutating statement"
    if signature not in approved_read_only_functions:
        return False, "metadata only: signature is not explicitly approved for read-only use"
    return True, "approved read-only signature: explicitly allowed and conservatively classified"


def _harvest_sample_values(
    cursor: Any,
    schema_name: str,
    relation_name: str,
    column_name: str,
    max_samples: int,
) -> list[str]:
    """Read a bounded set of sanitized values from one explicitly safe column."""
    query = sql.SQL(
        "SELECT DISTINCT {column}::text AS sample_value "
        "FROM {schema}.{relation} "
        "WHERE {column} IS NOT NULL "
        "ORDER BY sample_value LIMIT %s;"
    ).format(
        column=sql.Identifier(column_name),
        schema=sql.Identifier(schema_name),
        relation=sql.Identifier(relation_name),
    )
    cursor.execute(query, (max_samples,))
    return [_sanitize_sample_value(row[0]) for row in cursor.fetchall()]


def _build_schema_catalog(
    cursor: Any,
    *,
    include_samples: bool,
    max_samples: int,
    approved_read_only_functions: frozenset[str],
) -> SchemaCatalog:
    """Build a deterministic typed catalog from one metadata-aware cursor."""
    cursor.execute(RELATION_METADATA_QUERY)
    relation_rows = cursor.fetchall()
    relation_builders: dict[str, dict[str, Any]] = {}
    for row in relation_rows:
        (
            schema_name,
            relation_name,
            relation_kind,
            relation_comment,
            estimated_row_count,
            column_name,
            ordinal_position,
            data_type,
            udt_name,
            is_nullable,
            column_default,
            estimated_cardinality,
        ) = row
        full_name = f"{schema_name}.{relation_name}"
        builder = relation_builders.setdefault(
            full_name,
            {
                "schema_name": str(schema_name),
                "table_name": str(relation_name),
                "object_type": RELATION_KIND_MAP[str(relation_kind)],
                "comment": relation_comment,
                "estimated_row_count": (
                    int(estimated_row_count) if estimated_row_count is not None else None
                ),
                "columns": [],
                "constraints": [],
                "indexes": [],
                "primary_key": [],
            },
        )
        if column_name is None:
            continue
        sample_values: list[str] = []
        if include_samples and builder["object_type"] is RelationKind.TABLE:
            if _is_safe_sample_column(str(column_name), str(data_type)):
                sample_values = _harvest_sample_values(
                    cursor,
                    str(schema_name),
                    str(relation_name),
                    str(column_name),
                    max_samples,
                )
        builder["columns"].append(
            {
                "name": str(column_name),
                "ordinal_position": int(ordinal_position),
                "data_type": str(data_type),
                "udt_name": str(udt_name),
                "is_nullable": bool(is_nullable),
                "default": column_default,
                "estimated_cardinality": (
                    int(estimated_cardinality) if estimated_cardinality is not None else None
                ),
                "is_primary_key": False,
                "is_unique": False,
                "sample_values": sample_values,
            }
        )

    relationships: list[RelationshipMetadata] = []
    cursor.execute(CONSTRAINT_METADATA_QUERY)
    for row in cursor.fetchall():
        (
            source_schema,
            source_relation,
            constraint_name,
            constraint_type,
            source_columns,
            target_schema,
            target_relation,
            target_columns,
            definition,
            is_validated,
            is_deferrable,
            initially_deferred,
            on_update,
            on_delete,
            match_type,
        ) = row
        source_name = f"{source_schema}.{source_relation}"
        if source_name not in relation_builders:
            raise RuntimeError(f"Constraint source {source_name} is absent from the catalog")
        target_name = (
            f"{target_schema}.{target_relation}"
            if target_schema is not None and target_relation is not None
            else None
        )
        normalized_source_columns = list(source_columns or [])
        normalized_target_columns = list(target_columns or [])
        kind = CONSTRAINT_KIND_MAP[str(constraint_type)]
        constraint = ConstraintMetadata(
            name=str(constraint_name),
            constraint_type=kind,
            columns=normalized_source_columns,
            referenced_relation=target_name,
            referenced_columns=normalized_target_columns,
            definition=str(definition),
            is_validated=bool(is_validated),
            is_deferrable=bool(is_deferrable),
            initially_deferred=bool(initially_deferred),
            on_update=ACTION_MAP.get(str(on_update)),
            on_delete=ACTION_MAP.get(str(on_delete)),
            match_type=MATCH_TYPE_MAP.get(str(match_type)),
        )
        builder = relation_builders[source_name]
        builder["constraints"].append(constraint)
        if kind is ConstraintKind.PRIMARY_KEY:
            builder["primary_key"] = normalized_source_columns
            primary_columns = set(normalized_source_columns)
            for column in builder["columns"]:
                column["is_primary_key"] = column["name"] in primary_columns
        elif kind is ConstraintKind.UNIQUE and len(normalized_source_columns) == 1:
            unique_column = normalized_source_columns[0]
            for column in builder["columns"]:
                if column["name"] == unique_column:
                    column["is_unique"] = True
        elif kind is ConstraintKind.FOREIGN_KEY and target_name is not None:
            relationships.append(
                RelationshipMetadata(
                    source_relation=source_name,
                    target_relation=target_name,
                    source_columns=normalized_source_columns,
                    target_columns=normalized_target_columns,
                    constraint_name=str(constraint_name),
                    on_update=constraint.on_update or "no_action",
                    on_delete=constraint.on_delete or "no_action",
                    match_type=constraint.match_type or "simple",
                )
            )

    cursor.execute(INDEX_METADATA_QUERY)
    for row in cursor.fetchall():
        (
            schema_name,
            relation_name,
            index_name,
            is_unique,
            is_primary,
            is_valid,
            is_ready,
            indexed_columns,
            definition,
            predicate,
        ) = row
        full_name = f"{schema_name}.{relation_name}"
        if full_name not in relation_builders:
            raise RuntimeError(f"Index relation {full_name} is absent from the catalog")
        index = IndexMetadata(
            name=str(index_name),
            columns=list(indexed_columns or []),
            is_unique=bool(is_unique),
            is_primary=bool(is_primary),
            is_valid=bool(is_valid),
            is_ready=bool(is_ready),
            definition=str(definition),
            predicate=predicate,
        )
        builder = relation_builders[full_name]
        builder["indexes"].append(index)
        if index.is_unique and len(index.columns) == 1:
            unique_column = index.columns[0]
            for column in builder["columns"]:
                if column["name"] == unique_column:
                    column["is_unique"] = True

    routines: list[RoutineMetadata] = []
    cursor.execute(ROUTINE_METADATA_QUERY)
    for row in cursor.fetchall():
        (
            schema_name,
            routine_name,
            routine_kind,
            identity_arguments,
            result_type,
            language,
            volatility_code,
            parallel_safety_code,
            is_security_definer,
            definition,
        ) = row
        normalized_kind = RoutineKind.FUNCTION if routine_kind == "f" else RoutineKind.PROCEDURE
        volatility = VOLATILITY_MAP[str(volatility_code)]
        parallel_safety = PARALLEL_SAFETY_MAP[str(parallel_safety_code)]
        signature = f"{schema_name}.{routine_name}({identity_arguments})"
        read_only_approved, approval_reason = _classify_routine_read_only(
            signature,
            normalized_kind,
            str(language),
            volatility,
            parallel_safety,
            bool(is_security_definer),
            str(definition),
            approved_read_only_functions,
        )
        routines.append(
            RoutineMetadata(
                schema_name=str(schema_name),
                name=str(routine_name),
                routine_type=normalized_kind,
                identity_arguments=str(identity_arguments),
                signature=signature,
                result_type=str(result_type),
                language=str(language),
                volatility=volatility,
                parallel_safety=parallel_safety,
                is_security_definer=bool(is_security_definer),
                read_only_approved=read_only_approved,
                approval_reason=approval_reason,
            )
        )

    relations: dict[str, RelationMetadata] = {}
    for full_name, builder in sorted(relation_builders.items()):
        columns = [ColumnMetadata(**column) for column in builder["columns"]]
        columns.sort(key=lambda column: column.ordinal_position)
        column_names = ", ".join(column.name for column in columns)
        relation_label = builder["object_type"].value.title()
        description = (
            f"{relation_label} {full_name} containing columns: {column_names}. "
            f"This {builder['object_type'].value} belongs to the business domain of "
            f"{builder['schema_name']}."
        )
        if builder["comment"]:
            description = f"{description} Database comment: {builder['comment']}"
        relations[full_name] = RelationMetadata(
            schema_name=builder["schema_name"],
            table_name=builder["table_name"],
            object_type=builder["object_type"],
            columns=columns,
            primary_key=builder["primary_key"],
            constraints=sorted(builder["constraints"], key=lambda item: item.name),
            indexes=sorted(builder["indexes"], key=lambda item: item.name),
            estimated_row_count=builder["estimated_row_count"],
            comment=builder["comment"],
            description=description,
        )

    return SchemaCatalog(
        relations=relations,
        relationships=sorted(
            relationships,
            key=lambda item: (
                item.source_relation,
                item.target_relation,
                item.constraint_name,
            ),
        ),
        routines=sorted(routines, key=lambda item: item.signature),
    )


def harvest_database_schema(
    *,
    include_samples: bool = False,
    max_samples: int = 3,
    approved_read_only_functions: Collection[str] = (),
) -> SchemaCatalog:
    """Harvest a validated metadata snapshot for all user tables, views, and routines."""
    if max_samples < 1 or max_samples > 25:
        raise ValueError("max_samples must be between 1 and 25")

    approved_signatures = frozenset(approved_read_only_functions)
    conn = get_db_connection()
    cursor = None
    try:
        conn.set_session(readonly=True, autocommit=False)
        cursor = conn.cursor()
        return _build_schema_catalog(
            cursor,
            include_samples=include_samples,
            max_samples=max_samples,
            approved_read_only_functions=approved_signatures,
        )
    finally:
        try:
            if cursor is not None:
                cursor.close()
        finally:
            release_db_connection(conn)


def _validate_page_parameters(offset: int, limit: int) -> tuple[int, int]:
    """Validate requested pagination and clamp the server-side row limit."""
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("Result offset must be a non-negative integer.")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Result limit must be a positive integer.")
    return offset, min(limit, DB_MAX_RESULT_ROWS)


def execute_query_page(
    sql_query: str,
    *,
    offset: int = 0,
    limit: int = DB_DEFAULT_PAGE_SIZE,
) -> DatabasePageExecutionResult:
    """Count and execute a read-only query without materializing the full result set."""
    try:
        validated_query = validate_sql_query(sql_query)
        page_offset, page_limit = _validate_page_parameters(offset, limit)
    except ValueError as exc:
        return None, str(exc)

    conn = None
    cursor = None
    discard_connection = False
    try:
        conn = get_db_connection()
        conn.set_session(
            readonly=True,
            autocommit=False,
            isolation_level="REPEATABLE READ",
        )
        cursor = conn.cursor()
        cursor.execute("SET LOCAL statement_timeout = %s", (int(DB_QUERY_TIMEOUT_MS),))
        cursor.execute(
            sql.SQL("SELECT COUNT(*) FROM ({}) AS bounded_query").format(sql.SQL(validated_query))
        )
        count_row = cursor.fetchone()
        if count_row is None:
            raise RuntimeError("Database count query returned no row")
        total_records = int(count_row[0])

        cursor.execute(
            sql.SQL("SELECT * FROM ({}) AS bounded_query OFFSET %s LIMIT %s").format(
                sql.SQL(validated_query)
            ),
            (page_offset, page_limit),
        )
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchmany(page_limit) if cursor.description else []
        return DatabaseQueryPage(
            columns=columns,
            rows=rows,
            total_records=total_records,
            offset=page_offset,
            limit=page_limit,
        )
    except Exception:
        discard_connection = True
        logger.warning("Database query execution failed", exc_info=True)
        return None, "Database query failed."
    finally:
        try:
            if cursor is not None:
                cursor.close()
        except Exception:
            logger.debug("Failed to close database cursor", exc_info=True)
        finally:
            if conn is not None:
                release_db_connection(conn, discard=discard_connection)


def execute_query(sql_query: str) -> DatabaseExecutionResult:
    """Return a compatibility tuple for at most the configured server-side cap."""
    result = execute_query_page(sql_query, limit=DB_MAX_RESULT_ROWS)
    if isinstance(result, DatabaseQueryPage):
        return result.columns, result.rows
    return result


if TYPE_CHECKING:
    _read_only_sql_contract: ReadOnlySqlValidator = validate_sql_query
    _schema_catalog_contract: SchemaCatalogProvider = harvest_database_schema
    _database_execution_contract: DatabaseExecutionProvider = execute_query
    _paged_database_execution_contract: PagedDatabaseExecutionProvider = execute_query_page


# Quick validation routine to run database.py directly
if __name__ == "__main__":
    print("Testing connection and schema harvest...")
    try:
        catalog = harvest_database_schema()
        print(
            "Success! Harvested "
            f"{len(catalog.relations)} relations, {len(catalog.relationships)} relationships, "
            f"and {len(catalog.routines)} routines dynamically."
        )

        # Test a quick query execution
        cols, rows = execute_query("SELECT name FROM humanresources.department LIMIT 3;")
        print(f"Query Test (Columns): {cols}")
        print(f"Query Test (Rows): {rows}")
    except Exception as err:
        print(f"Test Failed: {err}")
