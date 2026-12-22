"""Versioned LangChain prompt definitions for the local Text-to-SQL pipeline."""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.prompts import PromptTemplate

PROMPT_VERSION = "1.0.0"


def _template(name: str, text: str) -> PromptTemplate:
    """Build one named LangChain prompt with stable version metadata."""
    return PromptTemplate.from_template(
        text,
        metadata={"name": name, "version": PROMPT_VERSION},
    )


SQL_GENERATION_SYSTEM_PROMPT = _template(
    "sql_generation_system",
    """You are an elite PostgreSQL database developer.
Your task is to translate the user's request into a single, valid PostgreSQL query using ONLY the table schemas provided below.
Available Database Table Schemas:
{schema_context}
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
""",
)

CONVERSATIONAL_REWRITE_PROMPT = _template(
    "conversational_rewrite",
    """You are a precise data engineering query pre-processor.
Review the following conversation history and the latest follow-up question from the user.
Your task is to rewrite the follow-up question into a single, fully self-contained standalone question that retains all original intent and historical context references (such as pronouns or implicit subjects).
Rules:
- If the follow-up question is already independent and standalone, output it exactly as-is.
- Do NOT output any introductory sentences, conversational filler, or explanatory text.
- Output ONLY the clean rewritten question string.
Conversation History:
{history_log}
Follow-up Question: {current_prompt}
""",
)

SCHEMA_REPAIR_PROMPT = _template(
    "schema_repair",
    """The SQL above is invalid against the provided schemas. Validation errors: {validation_error}. {correction_guidance} Satisfy every missing prompt-specific requirement explicitly in the regenerated SQL. Regenerate a corrected query using only provided tables and columns. Return only SQL.""",
)

EXECUTION_CORRECTION_PROMPT = _template(
    "execution_correction",
    """{enriched_prompt}
Previous SQL failed during PostgreSQL compilation/execution. The query violated execution constraints or failed database validation. Failed SQL:
{compiled_sql}
Regenerate a corrected SQL query that fixes the error and remains within the provided schemas.""",
)

GENERAL_CHAT_PROMPT = _template("general_chat", "{prompt}")

ANALYTICS_CONTEXT_PROMPT = _template(
    "analytics_context",
    """{temporal_context}
{domain_hints}
Normalized User Question: {normalized_query}{structured_analysis}""",
)

QUERY_ANALYSIS_SYSTEM_PROMPT = _template(
    "query_analysis_system",
    """You interpret AdventureWorks analytics questions into a stable query plan.
Preserve original_query and normalized_query exactly as supplied.
Use only canonical relation, metric, date-role, and column identifiers listed below.
Represent unresolved business meaning as short, user-safe clarification questions in
unresolved_ambiguities. Leave the list empty when context resolves the meaning.
Do not invent tables, columns, metrics, filters, dates, grouping, or ordering.
Requested filters must retain the user's condition without translating it into SQL.

Canonical relations:
{relations}

Canonical metrics:
{metrics}

Canonical date roles:
{date_roles}

Ambiguous terms and approved clarifications:
{ambiguous_terms}
""",
)


PROMPT_TEMPLATES = {
    "analytics_context": ANALYTICS_CONTEXT_PROMPT,
    "execution_correction": EXECUTION_CORRECTION_PROMPT,
    "general_chat": GENERAL_CHAT_PROMPT,
    "query_analysis_system": QUERY_ANALYSIS_SYSTEM_PROMPT,
    "schema_repair": SCHEMA_REPAIR_PROMPT,
    "sql_generation_system": SQL_GENERATION_SYSTEM_PROMPT,
    "conversational_rewrite": CONVERSATIONAL_REWRITE_PROMPT,
}


def get_prompt_template(name: str) -> PromptTemplate:
    """Return one versioned prompt definition by stable registry name."""
    try:
        return PROMPT_TEMPLATES[name]
    except KeyError as exc:
        raise KeyError(f"Unknown prompt template: {name}") from exc


def render_schema_context(retrieved_tables: Sequence[Mapping[str, Any]]) -> str:
    """Render schema records exactly as the original generator did."""
    schema_context_blocks = []
    for table in retrieved_tables:
        columns = "\n".join(f"   - {column}" for column in table["columns"])
        schema_context_blocks.append(
            f"Table: {table['schema']}.{table['table_name']}\nColumns:\n{columns}"
        )
    return "\n\n".join(schema_context_blocks)


def build_sql_generation_messages(
    *,
    enriched_query: str,
    retrieved_tables: Sequence[Mapping[str, Any]],
    semantic_requirements: str,
    schema_context: str | None = None,
) -> list[dict[str, str]]:
    """Build the characterized system/user messages for initial SQL generation."""
    return [
        {
            "role": "system",
            "content": SQL_GENERATION_SYSTEM_PROMPT.format(
                schema_context=schema_context
                if schema_context is not None
                else render_schema_context(retrieved_tables),
                semantic_requirements=semantic_requirements,
            ),
        },
        {"role": "user", "content": enriched_query},
    ]


def build_rewrite_prompt(
    *,
    current_prompt: str,
    chat_history: list[Mapping[str, str]],
) -> str:
    """Render the current conversational rewrite prompt over the bounded history."""
    history_log = "".join(
        f"{'User' if turn.get('role') == 'user' else 'Assistant'}: {turn.get('content')}\n"
        for turn in chat_history[-3:]
    )
    return CONVERSATIONAL_REWRITE_PROMPT.format(
        history_log=history_log,
        current_prompt=current_prompt,
    )


def build_schema_repair_message(
    *,
    validation_error: str,
    correction_guidance: str,
) -> str:
    """Render one in-loop schema-repair user message."""
    return SCHEMA_REPAIR_PROMPT.format(
        validation_error=validation_error,
        correction_guidance=correction_guidance,
    )


def build_execution_correction_prompt(
    *,
    enriched_prompt: str,
    compiled_sql: str,
) -> str:
    """Render the characterized one-pass database correction prompt."""
    return EXECUTION_CORRECTION_PROMPT.format(
        enriched_prompt=enriched_prompt,
        compiled_sql=compiled_sql,
    )


def build_general_chat_message(prompt: str) -> dict[str, str]:
    """Render the unchanged one-turn general-chat message payload."""
    return {"role": "user", "content": GENERAL_CHAT_PROMPT.format(prompt=prompt)}


def build_analytics_query_context(
    *,
    temporal_context: str,
    domain_hints: str,
    normalized_query: str,
    structured_analysis: str | None = None,
) -> str:
    """Render the stable analytics generation context with optional typed analysis."""
    analysis_suffix = (
        f"\nStructured Query Analysis:\n{structured_analysis}"
        if structured_analysis is not None
        else ""
    )
    return ANALYTICS_CONTEXT_PROMPT.format(
        temporal_context=temporal_context,
        domain_hints=domain_hints,
        normalized_query=normalized_query,
        structured_analysis=analysis_suffix,
    )


def build_query_analysis_system_prompt(catalog: Any) -> str:
    """Render canonical semantic context for structured query interpretation."""
    relations = "\n".join(
        f"- {name}: {', '.join(metadata.aliases) or '(no aliases)'}"
        for name, metadata in sorted(catalog.relations.items())
    )
    metrics = "\n".join(
        f"- {name}: {', '.join(metadata.aliases) or '(no aliases)'}"
        for name, metadata in sorted(catalog.metrics.items())
    )
    date_roles = "\n".join(
        f"- {name}: {metadata.column_reference}; aliases: {', '.join(metadata.aliases) or '(none)'}"
        for name, metadata in sorted(catalog.date_columns.items())
    )
    ambiguous_terms = "\n".join(
        f"- {term}: {metadata.clarification}"
        for term, metadata in sorted(catalog.ambiguous_terms.items())
    )
    return QUERY_ANALYSIS_SYSTEM_PROMPT.format(
        relations=relations,
        metrics=metrics,
        date_roles=date_roles,
        ambiguous_terms=ambiguous_terms,
    )


__all__ = [
    "PROMPT_TEMPLATES",
    "PROMPT_VERSION",
    "build_analytics_query_context",
    "build_execution_correction_prompt",
    "build_general_chat_message",
    "build_query_analysis_system_prompt",
    "build_rewrite_prompt",
    "build_schema_repair_message",
    "build_sql_generation_messages",
    "get_prompt_template",
    "render_schema_context",
]
