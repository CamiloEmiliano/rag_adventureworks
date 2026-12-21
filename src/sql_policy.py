"""PostgreSQL AST policy for generated read-only analytics queries."""

from collections.abc import Collection
from typing import Any

from pglast import Error as PglastError
from pglast import ast, parse_sql, scan
from pglast.visitors import Visitor

APPROVED_READ_ONLY_FUNCTIONS = frozenset(
    {
        "abs",
        "age",
        "array_agg",
        "avg",
        "bit_and",
        "bit_or",
        "bool_and",
        "bool_or",
        "btrim",
        "cbrt",
        "ceil",
        "ceiling",
        "char_length",
        "coalesce",
        "concat",
        "concat_ws",
        "corr",
        "count",
        "covar_pop",
        "covar_samp",
        "cume_dist",
        "date_bin",
        "date_part",
        "date_trunc",
        "dense_rank",
        "div",
        "every",
        "exp",
        "extract",
        "first_value",
        "floor",
        "generate_series",
        "greatest",
        "initcap",
        "json_agg",
        "json_array_length",
        "json_object_agg",
        "jsonb_agg",
        "jsonb_array_length",
        "jsonb_object_agg",
        "lag",
        "last_value",
        "lead",
        "least",
        "left",
        "length",
        "ln",
        "log",
        "log10",
        "lower",
        "ltrim",
        "make_date",
        "make_interval",
        "max",
        "min",
        "mod",
        "now",
        "nth_value",
        "ntile",
        "nullif",
        "overlay",
        "percent_rank",
        "percentile_cont",
        "percentile_disc",
        "position",
        "power",
        "radians",
        "rank",
        "regr_avgx",
        "regr_avgy",
        "regr_count",
        "regr_intercept",
        "regr_r2",
        "regr_slope",
        "regr_sxx",
        "regr_sxy",
        "regr_syy",
        "repeat",
        "replace",
        "reverse",
        "right",
        "round",
        "row_number",
        "rtrim",
        "sign",
        "split_part",
        "sqrt",
        "stddev",
        "stddev_pop",
        "stddev_samp",
        "string_agg",
        "substr",
        "substring",
        "sum",
        "timezone",
        "to_char",
        "to_date",
        "to_number",
        "to_timestamp",
        "translate",
        "trim",
        "trunc",
        "upper",
        "variance",
        "var_pop",
        "var_samp",
        "width_bucket",
    }
)

DENIED_SQL_FUNCTIONS = frozenset(
    {
        "copy_from",
        "copy_to",
        "currval",
        "lastval",
        "lo_close",
        "lo_create",
        "lo_export",
        "lo_from_bytea",
        "lo_import",
        "lo_open",
        "lo_put",
        "lo_unlink",
        "nextval",
        "pg_cancel_backend",
        "pg_create_restore_point",
        "pg_notify",
        "pg_reload_conf",
        "pg_replication_origin_advance",
        "pg_rotate_logfile",
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_terminate_backend",
        "set_config",
        "setval",
    }
)

DENIED_SQL_FUNCTION_PREFIXES = (
    "dblink",
    "lo_",
    "pg_advisory_",
    "pg_logical_slot_",
    "pg_stat_reset",
)


class _CommonTableNameCollector(Visitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_CommonTableExpr(self, ancestors: Any, node: ast.CommonTableExpr) -> None:
        del ancestors
        self.names.add(node.ctename.lower())


class _ReadOnlySqlVisitor(Visitor):
    def __init__(
        self,
        *,
        approved_relations: frozenset[str] | None,
        approved_functions: frozenset[str],
        cte_names: set[str],
    ) -> None:
        self.approved_relations = approved_relations
        self.approved_functions = approved_functions
        self.cte_names = cte_names

    def visit_SelectStmt(self, ancestors: Any, node: ast.SelectStmt) -> None:
        del ancestors
        if node.intoClause is not None or node.lockingClause:
            raise ValueError("Only read-only SELECT/WITH queries are allowed.")

    def visit_CommonTableExpr(self, ancestors: Any, node: ast.CommonTableExpr) -> None:
        del ancestors
        if not isinstance(node.ctequery, ast.SelectStmt):
            raise ValueError("Only read-only SELECT/WITH CTE queries are allowed.")

    def visit_FuncCall(self, ancestors: Any, node: ast.FuncCall) -> None:
        del ancestors
        parts = tuple(
            item.sval
            for item in node.funcname
            if isinstance(item, ast.String) and isinstance(item.sval, str)
        )
        if not parts:
            raise ValueError("SQL function name could not be validated.")

        short_name = parts[-1].lower()
        qualified_name = ".".join(parts).lower()
        explicitly_allowed = (
            qualified_name in self.approved_functions
            or (len(parts) == 1 and short_name in self.approved_functions)
            or (
                len(parts) == 2
                and parts[0].lower() == "pg_catalog"
                and short_name in self.approved_functions
            )
        )
        explicitly_denied = short_name in DENIED_SQL_FUNCTIONS or any(
            short_name.startswith(prefix) for prefix in DENIED_SQL_FUNCTION_PREFIXES
        )
        if explicitly_denied or not explicitly_allowed:
            raise ValueError(f"SQL function '{qualified_name}' is not permitted.")

    def visit_RangeVar(self, ancestors: Any, node: ast.RangeVar) -> None:
        del ancestors
        if self.approved_relations is None:
            return

        relation_name = node.relname.lower()
        schema_name = node.schemaname.lower() if node.schemaname else None
        if schema_name is None and relation_name in self.cte_names:
            return

        full_name = f"{schema_name}.{relation_name}" if schema_name else relation_name
        if full_name not in self.approved_relations:
            if schema_name:
                raise ValueError(f"Unknown table reference: {full_name}")
            raise ValueError(f"Unqualified table reference is not permitted: {full_name}")

    def visit_RangeTableFunc(self, ancestors: Any, node: ast.RangeTableFunc) -> None:
        del ancestors, node
        raise ValueError("Table-valued XML/JSON constructs are not permitted.")

    def visit(self, ancestors: Any, node: ast.Node) -> None:
        del ancestors
        if node.__class__.__name__.endswith("Stmt"):
            raise ValueError("Only read-only SELECT/WITH queries are allowed.")


def validate_read_only_sql(
    sql_query: str,
    *,
    approved_relations: Collection[str] | None = None,
    approved_functions: Collection[str] = (),
) -> str:
    """Parse and validate one PostgreSQL SELECT without executing it."""
    if not isinstance(sql_query, str) or not sql_query.strip():
        raise ValueError("SQL query must be a non-empty string.")

    normalized = sql_query.strip()
    try:
        tokens = scan(normalized)
        if any(token.name in {"SQL_COMMENT", "C_COMMENT"} for token in tokens):
            raise ValueError("SQL comments are not permitted.")

        semicolons = [token for token in tokens if token.name == "ASCII_59"]
        if len(semicolons) > 1 or (semicolons and not normalized.endswith(";")):
            raise ValueError("Only a single SQL statement is allowed.")

        parsed = parse_sql(normalized)
    except ValueError:
        raise
    except PglastError as exc:
        raise ValueError("SQL query must be valid PostgreSQL syntax.") from exc

    if len(parsed) != 1:
        raise ValueError("Only a single SQL statement is allowed.")

    statement = parsed[0].stmt
    if not isinstance(statement, ast.SelectStmt):
        raise ValueError("Only SELECT/WITH read-only queries are allowed.")

    collector = _CommonTableNameCollector()
    collector(statement)
    relation_allowlist = (
        frozenset(name.strip().lower() for name in approved_relations if name.strip())
        if approved_relations is not None
        else None
    )
    function_allowlist = APPROVED_READ_ONLY_FUNCTIONS | frozenset(
        name.split("(", 1)[0].strip().lower()
        for name in approved_functions
        if name.split("(", 1)[0].strip()
    )
    _ReadOnlySqlVisitor(
        approved_relations=relation_allowlist,
        approved_functions=function_allowlist,
        cte_names=collector.names,
    )(statement)

    if semicolons:
        normalized = normalized[:-1].rstrip()
    return normalized
