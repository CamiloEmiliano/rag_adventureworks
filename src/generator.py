import re
from typing import TYPE_CHECKING

from adapters.ollama_model import ollama_chat_model
from config import LLM_MODEL
from protocols import SchemaRecord
from retry_policy import (
    DEFAULT_QUERY_RETRY_POLICY,
    ModelGenerationError,
    SchemaValidationGenerationError,
    SqlGenerationError,
)
from sql_policy import validate_read_only_sql

if TYPE_CHECKING:
    from protocols import SchemaSqlValidator, SemanticSqlValidator, SqlGenerationProvider

TABLE_REF_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+([a-z_][\w]*)\.([a-z_][\w]*)"
    r"(?:\s+(?:AS\s+)?([a-z_][\w]*))?"
    r"(?=\s+(?:ON|USING|WHERE|JOIN|LEFT|RIGHT|FULL|INNER|CROSS|GROUP|ORDER|LIMIT|OFFSET|UNION|HAVING|,)|$)",
    re.IGNORECASE,
)
QUALIFIED_TABLE_PATTERN = re.compile(
    r"\b([a-z_][\w]*)\.([a-z_][\w]*)\b",
    re.IGNORECASE,
)
ALIAS_COLUMN_PATTERN = re.compile(r"\b([a-z_][\w]*)\.([a-z_][\w]*)\b", re.IGNORECASE)
UNQUALIFIED_FROM_JOIN_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+([a-z_][\w]*)"
    r"(?:\s+(?:AS\s+)?([a-z_][\w]*))?"
    r"(?=\s+(?:ON|USING|WHERE|JOIN|LEFT|RIGHT|FULL|INNER|CROSS|GROUP|ORDER|LIMIT|OFFSET|UNION|HAVING|,)|$)",
    re.IGNORECASE,
)
CTE_NAME_PATTERN = re.compile(r"\b([a-z_][\w]*)\s+AS\s*\(", re.IGNORECASE)
SELECT_ALIAS_PATTERN = re.compile(r"\bAS\s+([a-z_][\w]*)\b", re.IGNORECASE)


def _build_retry_guidance(validation_error: ValueError) -> str:
    """Return corrective guidance for common AdventureWorks SQL mistakes."""
    error_text = str(validation_error).lower()
    hints = []

    if "quantity" in error_text:
        hints.append("Use Sales.SalesOrderDetail.OrderQty for units sold; do not use Quantity.")
    if "lineamount" in error_text:
        hints.append(
            "Use revenue expression OrderQty * UnitPrice * (1 - UnitPriceDiscount); do not use LineAmount."
        )
    if "listprice" in error_text:
        hints.append(
            "For transactional revenue, use Sales.SalesOrderDetail.UnitPrice (not Product.ListPrice)."
        )
    if "orderdate" in error_text:
        hints.append("Filter dates from Sales.SalesOrderHeader.OrderDate joined by SalesOrderID.")
    if "units sold" in error_text:
        hints.append(
            "If the request asks for units sold by year, project separate 2012 and 2013 OrderQty aggregates in the final result."
        )
    if "null growth" in error_text:
        hints.append(
            "If zero prior-year revenue should produce null growth, do not COALESCE the growth expression to 0."
        )
    if "order lines" in error_text:
        hints.append(
            "If the request asks for a minimum number of order lines, use a count-based threshold such as COUNT(*) or COUNT(salesorderdetailid), not revenue."
        )
    if "territory name" in error_text or "product name" in error_text:
        hints.append(
            "If the request asks for names, include explicit territory and product name columns in the final SELECT."
        )

    if not hints:
        return ""
    return " Additional correction guidance: " + " ".join(hints)


def clean_llm_output(raw_output: str) -> str:
    """
    Post-processes the LLM string response to strip markdown formatting code fences
    and any trailing commentary, leaving only raw executable SQL.
    """
    cleaned = raw_output.strip()
    # Strip opening markdown code block syntax
    if cleaned.startswith("```"):
        # Split lines and drop the first line (e.g., ```sql or ```)
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        # Drop the closing block if it exists
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    # Remove any stray leading/trailing semicolon formatting or inline backticks
    cleaned = cleaned.replace("`", "")
    cleaned = cleaned.replace("≤", "<=").replace("≥", ">=")
    return cleaned.strip()


def _build_prompt_semantic_requirements(enriched_query: str) -> str:
    """Translate prompt intent into explicit SQL output requirements."""
    lowered_prompt = enriched_query.lower()
    requirements = []

    if "territory" in lowered_prompt and "product" in lowered_prompt:
        requirements.append(
            "Include explicit territory and product identifiers that match the user request; if names are requested, project territory_name and product_name in the final SELECT."
        )
    if any(token in lowered_prompt for token in ["units sold", "qty", "quantity", "units "]):
        if "2012" in lowered_prompt and "2013" in lowered_prompt:
            requirements.append(
                "If the question compares 2012 and 2013, include separate units_sold_2012 and units_sold_2013 aggregates using SUM(OrderQty) in the final result."
            )
    if "revenue" in lowered_prompt and "2012" in lowered_prompt and "2013" in lowered_prompt:
        requirements.append(
            "If yearly revenue is requested, include separate revenue_2012 and revenue_2013 measures in the final result."
        )
    if any(
        phrase in lowered_prompt
        for phrase in ["null growth", "null growth (not infinity)", "not infinity"]
    ):
        requirements.append(
            "When prior-year revenue is zero, growth_percent must evaluate to NULL; do not COALESCE the growth formula to 0."
        )
    if "dense rank" in lowered_prompt or "dense ranking" in lowered_prompt:
        requirements.append("Use DENSE_RANK() for ranking when the prompt requests keeping ties.")
    if "order lines" in lowered_prompt:
        requirements.append(
            "If the prompt specifies a minimum number of order lines, compute a count-based measure such as total_order_lines and filter on that count threshold in the final query."
        )

    if not requirements:
        return ""

    return "\nPrompt-Specific Output Requirements:\n" + "\n".join(
        f"- {requirement}" for requirement in requirements
    )


def _build_allowed_schema_context(
    retrieved_tables: list[SchemaRecord],
    full_catalog_tables: list[SchemaRecord] | None = None,
) -> tuple[set, dict]:
    """Build allowed table and column maps from schema context."""
    allowed_tables = set()
    table_columns = {}

    source_tables = list(retrieved_tables)
    if full_catalog_tables:
        source_tables.extend(full_catalog_tables)

    for table in source_tables:
        schema = table["schema"].lower()
        table_name = table["table_name"].lower()
        full_name = f"{schema}.{table_name}"
        allowed_tables.add(full_name)

        parsed_columns = set()
        for col in table.get("columns", []):
            col_name = col.split("(", 1)[0].strip().lower()
            if col_name:
                parsed_columns.add(col_name)
        table_columns[full_name] = parsed_columns

    return allowed_tables, table_columns


def validate_sql_references(
    sql_query: str,
    retrieved_tables: list[SchemaRecord],
    full_catalog_tables: list[SchemaRecord] | None = None,
) -> None:
    """Validate generated SQL uses approved relations, tables, columns, and CTEs."""
    allowed_tables, _ = _build_allowed_schema_context(
        retrieved_tables,
        full_catalog_tables,
    )
    validate_read_only_sql(sql_query, approved_relations=allowed_tables)
    _validate_sql_references_internal(
        sql_query,
        retrieved_tables,
        full_catalog_tables,
        known_cte_names=set(),
    )


def validate_sql_semantics(enriched_query: str, sql_query: str) -> None:
    """Validate that generated SQL respects requested business constraints."""
    lowered_prompt = enriched_query.lower()
    lowered_sql = " ".join(sql_query.lower().split())
    errors = []

    requires_units = (
        any(phrase in lowered_prompt for phrase in ["units sold", "qty", "quantity", "units "])
        and "2012" in lowered_prompt
        and "2013" in lowered_prompt
    )
    if requires_units:
        has_units_projection = "units_sold_2012" in lowered_sql or "units_sold_2013" in lowered_sql
        has_orderqty_cases = lowered_sql.count("orderqty") >= 2 and all(
            year in lowered_sql for year in ["2012", "2013"]
        )
        if not (has_units_projection and has_orderqty_cases):
            errors.append(
                "Requested units sold by year are missing; include separate 2012 and 2013 OrderQty aggregates in the final result."
            )

    requires_names = "territory name" in lowered_prompt or "product name" in lowered_prompt
    if requires_names:
        if "territory_name" not in lowered_sql and " as territory_name" not in lowered_sql:
            errors.append(
                "Requested territory name is missing; include territory_name in the final result."
            )
        if "product_name" not in lowered_sql and " as product_name" not in lowered_sql:
            errors.append(
                "Requested product name is missing; include product_name in the final result."
            )

    requires_null_growth = any(
        phrase in lowered_prompt
        for phrase in ["null growth", "null growth (not infinity)", "not infinity"]
    )
    if (
        requires_null_growth
        and "coalesce((revenue_2013 - revenue_2012) / nullif(revenue_2012, 0), 0)" in lowered_sql
    ):
        errors.append(
            "Requested null growth handling is missing; growth should remain null when prior-year revenue is zero."
        )

    requires_order_lines = "order lines" in lowered_prompt and any(
        token in lowered_prompt for token in ["at least", "minimum", "20"]
    )
    if requires_order_lines:
        has_count_logic = "count(" in lowered_sql
        if not has_count_logic:
            errors.append(
                "Requested order lines threshold is missing; enforce it with a count-based aggregate rather than revenue."
            )

    if errors:
        raise ValueError("; ".join(errors))


def _extract_cte_blocks(sql_query: str) -> tuple[list[tuple[str, str]], str]:
    """Extract top-level CTE bodies and return (cte_blocks, remaining_sql)."""
    text = sql_query.strip()
    lowered = text.lower()
    if not lowered.startswith("with "):
        return [], text

    cte_blocks = []
    idx = 4
    length = len(text)

    while idx < length:
        while idx < length and text[idx].isspace():
            idx += 1

        name_match = CTE_NAME_PATTERN.match(text, idx)
        if not name_match:
            break

        cte_name = name_match.group(1).lower()
        idx = name_match.end() - 1
        if idx >= length or text[idx] != "(":
            break

        depth = 0
        body_start = idx + 1
        i = idx
        while i < length:
            char = text[i]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    body = text[body_start:i]
                    cte_blocks.append((cte_name, body))
                    idx = i + 1
                    break
            i += 1
        else:
            break

        while idx < length and text[idx].isspace():
            idx += 1
        if idx < length and text[idx] == ",":
            idx += 1
            continue
        break

    remaining_sql = text[idx:].strip()
    return cte_blocks, remaining_sql


def _split_top_level_csv(section_text: str) -> list[str]:
    """Split a comma-separated SQL section without breaking nested expressions."""
    items = []
    start = 0
    depth = 0
    for idx, char in enumerate(section_text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif char == "," and depth == 0:
            items.append(section_text[start:idx].strip())
            start = idx + 1
    tail = section_text[start:].strip()
    if tail:
        items.append(tail)
    return items


def _extract_top_level_select_list(sql_query: str) -> list[str]:
    """Extract the top-level SELECT projection list for one SQL scope."""
    lowered = sql_query.lower()
    select_idx = lowered.find("select ")
    if select_idx == -1:
        return []

    idx = select_idx + len("select ")
    depth = 0
    from_idx = -1
    while idx < len(sql_query):
        char = sql_query[idx]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif depth == 0 and lowered.startswith(" from ", idx):
            from_idx = idx
            break
        idx += 1

    if from_idx == -1:
        return []

    return _split_top_level_csv(sql_query[select_idx + len("select ") : from_idx])


def _derive_projection_name(select_item: str) -> str | None:
    """Derive the output column name for one SELECT projection item."""
    alias_match = SELECT_ALIAS_PATTERN.search(select_item)
    if alias_match:
        return alias_match.group(1).lower()

    token = select_item.strip().split()[-1]
    if "." in token and "(" not in token and ")" not in token:
        return token.rsplit(".", 1)[-1].lower()
    if re.fullmatch(r"[a-z_][\w]*", token, re.IGNORECASE):
        return token.lower()
    return None


def _extract_cte_output_columns(sql_query: str) -> dict[str, set[str]]:
    """Extract projected column names for top-level CTEs."""
    cte_blocks, _ = _extract_cte_blocks(sql_query)
    cte_columns = {}
    for cte_name, cte_body in cte_blocks:
        projection_items = _extract_top_level_select_list(cte_body)
        column_names = set()
        for item in projection_items:
            derived_name = _derive_projection_name(item)
            if derived_name:
                column_names.add(derived_name)
        cte_columns[cte_name] = column_names
    return cte_columns


def _validate_sql_references_internal(
    sql_query: str,
    retrieved_tables: list[SchemaRecord],
    full_catalog_tables: list[SchemaRecord] | None,
    known_cte_names: set,
) -> None:
    """Validate one SQL scope for table and alias correctness."""
    cte_blocks, main_sql = _extract_cte_blocks(sql_query)
    cte_output_columns = _extract_cte_output_columns(sql_query)
    all_cte_names = set(known_cte_names)
    all_cte_names.update(name for name, _ in cte_blocks)

    for _, cte_body in cte_blocks:
        _validate_sql_references_internal(
            cte_body,
            retrieved_tables,
            full_catalog_tables,
            all_cte_names,
        )

    allowed_tables, table_columns = _build_allowed_schema_context(
        retrieved_tables,
        full_catalog_tables,
    )
    errors = []

    alias_to_table = {}
    for match in TABLE_REF_PATTERN.finditer(main_sql):
        schema = match.group(1).lower()
        table = match.group(2).lower()
        alias = (match.group(3) or table).lower()
        full_name = f"{schema}.{table}"

        if full_name not in allowed_tables:
            errors.append(f"Unknown table reference: {full_name}")
            continue

        alias_to_table[alias] = full_name
        alias_to_table[table] = full_name

    for match in UNQUALIFIED_FROM_JOIN_PATTERN.finditer(main_sql):
        source = match.group(1).lower()
        alias = (match.group(2) or source).lower()
        if source in all_cte_names:
            alias_to_table[alias] = source
            alias_to_table[source] = source

    allowed_schema_names = {name.split(".", 1)[0] for name in allowed_tables}

    for match in QUALIFIED_TABLE_PATTERN.finditer(main_sql):
        left = match.group(1).lower()
        right = match.group(2).lower()
        token = f"{left}.{right}"

        if left in alias_to_table:
            continue
        if left in allowed_schema_names:
            if token not in allowed_tables:
                errors.append(f"Unknown table reference: {token}")
            continue

    for match in ALIAS_COLUMN_PATTERN.finditer(main_sql):
        alias = match.group(1).lower()
        column = match.group(2).lower()
        if alias in allowed_schema_names and f"{alias}.{column}" in allowed_tables:
            continue
        referenced_table = alias_to_table.get(alias)
        if not referenced_table:
            if alias not in allowed_schema_names:
                errors.append(f"Unknown alias reference: {alias}.{column}")
            continue

        if referenced_table in all_cte_names:
            cte_columns = cte_output_columns.get(referenced_table, set())
            if cte_columns and column not in cte_columns:
                errors.append(
                    f"Unknown column reference: {alias}.{column} (cte {referenced_table})"
                )
            continue

        allowed_cols = table_columns.get(referenced_table, set())
        if allowed_cols and column not in allowed_cols:
            errors.append(f"Unknown column reference: {alias}.{column} (table {referenced_table})")

    if errors:
        distinct_errors = []
        seen = set()
        for err in errors:
            if err not in seen:
                distinct_errors.append(err)
                seen.add(err)
        raise ValueError("; ".join(distinct_errors))


def generate_postgres_sql(
    enriched_query: str,
    retrieved_tables: list[SchemaRecord],
    full_catalog_tables: list[SchemaRecord] | None = None,
) -> str:
    """
    Assembles the tight context prompt window and forces qwen2.5-coder
    to compile the natural language request into clear, multi-schema PostgreSQL.
    """
    # 1. Format the isolated schemas into a clean text block
    schema_context_blocks = []
    for table in retrieved_tables:
        col_lines = "\n".join([f"   - {col}" for col in table["columns"]])
        schema_context_blocks.append(
            f"Table: {table['schema']}.{table['table_name']}\nColumns:\n{col_lines}"
        )
    context_str = "\n\n".join(schema_context_blocks)
    semantic_requirements = _build_prompt_semantic_requirements(enriched_query)
    # 2. Construct a deterministic, strict system instruction profile
    system_prompt = f"""You are an elite PostgreSQL database developer.
Your task is to translate the user's request into a single, valid PostgreSQL query using ONLY the table schemas provided below.
Available Database Table Schemas:
{context_str}
{semantic_requirements}
Strict Execution Rules:
1. Return ONLY the executable SQL statement string. Do NOT include introductory words, formatting markdown blocks, markdown ticks, or code explanations.
2. You MUST use explicit schema prefixes for every table name (for example, 'humanresources.employee' instead of 'employee').
3. Only use tables and columns that appear in the provided schemas. Never invent table names, column names, or aliases.
4. If the request mentions a concept that is not clearly represented in the provided schemas, use the closest matching available columns rather than inventing new ones.
5. Be structurally exact with column names. Do not invent, guess, or modify column attributes.
6. For string matching or filters, use case-insensitive matching operators (like ILIKE) where appropriate to ensure query reliability.
7. Do not reference tables such as 'salesperson' or 'salespersonquotahistory' unless they appear in the schema context.
8. Canonical AdventureWorks sales metrics:
    - Units sold = SUM(sales.salesorderdetail.orderqty)
    - Revenue = SUM(sales.salesorderdetail.orderqty * sales.salesorderdetail.unitprice * (1 - sales.salesorderdetail.unitpricediscount))
    - Date filters for orders must use sales.salesorderheader.orderdate after joining header/detail on salesorderid
9. Prefer robust SQL that works for short business questions by choosing canonical columns and joins above when the user does not specify implementation details.
"""
    # 3. Request deterministic compilation from the local SLM
    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": enriched_query},
        ]

        max_attempts = DEFAULT_QUERY_RETRY_POLICY.schema_repair_attempt_limit
        last_cleaned_sql = ""
        for attempt in range(max_attempts):
            response = ollama_chat_model.chat(
                model=LLM_MODEL,
                messages=messages,
                options={
                    # Eradicates sampling randomness to lock down strict syntax
                    "temperature": 0.0
                },
            )
            raw_sql = response["message"]["content"]
            last_cleaned_sql = clean_llm_output(raw_sql)

            try:
                validate_sql_references(
                    last_cleaned_sql,
                    retrieved_tables,
                    full_catalog_tables,
                )
                validate_sql_semantics(enriched_query, last_cleaned_sql)
                return last_cleaned_sql
            except ValueError as validation_error:
                if attempt == max_attempts - 1:
                    raise SchemaValidationGenerationError(
                        "SQL generation produced schema-invalid SQL after retries. "
                        f"Last validation error: {validation_error}. "
                        f"Last SQL: {last_cleaned_sql}"
                    ) from validation_error

                messages.extend(
                    [
                        {"role": "assistant", "content": last_cleaned_sql},
                        {
                            "role": "user",
                            "content": (
                                "The SQL above is invalid against the provided schemas. "
                                f"Validation errors: {validation_error}. "
                                f"{_build_retry_guidance(validation_error)}"
                                " Satisfy every missing prompt-specific requirement explicitly in the regenerated SQL. "
                                "Regenerate a corrected query using only provided tables and columns. "
                                "Return only SQL."
                            ),
                        },
                    ]
                )

        raise ModelGenerationError("SQL generation exhausted all attempts without a result.")
    except SqlGenerationError:
        raise
    except Exception as e:
        raise ModelGenerationError(f"SQL Generation Failure via Ollama interface: {e}") from e


if TYPE_CHECKING:
    _sql_generation_contract: SqlGenerationProvider = generate_postgres_sql
    _schema_sql_validation_contract: SchemaSqlValidator = validate_sql_references
    _semantic_sql_validation_contract: SemanticSqlValidator = validate_sql_semantics


# Quick validation routine to run generator.py directly
if __name__ == "__main__":
    print("Running generator syntax compiler verification...")
    # Mocking data structures representing output from retriever.py
    mock_retrieved_context = [
        {
            "schema": "humanresources",
            "table_name": "department",
            "columns": [
                "departmentid (integer)",
                "name (character varying)",
                "groupname (character varying)",
            ],
        }
    ]
    mock_query = "List all corporate department names inside the Research and Development group."
    try:
        compiled_query = generate_postgres_sql(mock_query, mock_retrieved_context)
        print("\n--- COMPILED OUTPUT VERIFICATION ---")
        print(compiled_sql := compiled_query)
        print("-------------------------------------")
        # Guard verification check: Ensure no markdown leaked through
        if "```" in compiled_query:
            print("ALERT: Output still contains markdown formatting wrappers.")
        else:
            print("Pass: Clean executable string produced.")
    except Exception as err:
        print(f"Test Failed: {err}")
