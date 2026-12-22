"""Bounded schema and example packing for model prompt context."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil
from typing import Any

from prompts.templates import render_schema_context

DEFAULT_CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class PackedPromptContext:
    """Budgeted prompt candidates plus an explicit omission report."""

    tables: tuple[dict[str, Any], ...]
    examples: tuple[Any, ...]
    context_text: str
    relationship_names: tuple[str, ...]
    omitted_relations: tuple[str, ...]
    omitted_examples: tuple[str, ...]
    omitted_relationships: tuple[str, ...]
    estimated_tokens: int
    token_budget: int


def estimate_token_count(text: str, *, chars_per_token: int = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Return a deterministic conservative token estimate without a tokenizer dependency."""
    if chars_per_token < 1:
        raise ValueError("chars_per_token must be positive")
    if not text:
        return 0
    return ceil(len(text) / chars_per_token)


def pack_retrieval_context(
    retrieved_tables: Sequence[Mapping[str, Any]],
    *,
    token_budget: int,
    required_relations: set[str] | None = None,
    required_relationships: set[str] | None = None,
    examples: Sequence[Any] = (),
    chars_per_token: int = DEFAULT_CHARS_PER_TOKEN,
) -> PackedPromptContext:
    """Deduplicate, prioritize, and hard-bound schema/example prompt context."""
    if token_budget < 1:
        raise ValueError("token_budget must be positive")

    required_relation_names = {name.lower() for name in required_relations or set()}
    required_relationship_names = {name.lower() for name in required_relationships or set()}
    unique_tables: list[dict[str, Any]] = []
    seen_relations: set[str] = set()
    for table in retrieved_tables:
        relation_name = _relation_name(table)
        if relation_name in seen_relations:
            continue
        seen_relations.add(relation_name)
        unique_tables.append(dict(table))

    candidate_relationships = {
        relation_name: {
            str(relationship.get("constraint_name", "")).lower()
            for relationship in table.get("relationships", [])
            if isinstance(relationship, Mapping) and relationship.get("constraint_name")
        }
        for table in unique_tables
        for relation_name in [_relation_name(table)]
    }
    for table in unique_tables:
        relation_name = _relation_name(table)
        if required_relationship_names.intersection(candidate_relationships[relation_name]):
            required_relation_names.add(relation_name)

    prioritized_tables = sorted(
        enumerate(unique_tables),
        key=lambda indexed: (
            0 if _relation_name(indexed[1]) in required_relation_names else 1,
            indexed[0],
        ),
    )
    selected_tables: list[dict[str, Any]] = []
    selected_relationships: list[str] = []
    omitted_relations: list[str] = []
    rendered_sections: list[str] = []

    for _, table in prioritized_tables:
        relation_name = _relation_name(table)
        required_for_table = sorted(
            required_relationship_names.intersection(candidate_relationships[relation_name])
        )
        table_text = _render_table_context(table, required_for_table)
        section = table_text if not rendered_sections else f"\n\n{table_text}"
        proposed_text = "".join(rendered_sections) + section
        if estimate_token_count(proposed_text, chars_per_token=chars_per_token) <= token_budget:
            selected_tables.append(table)
            selected_relationships.extend(required_for_table)
            rendered_sections.append(section)
            continue
        if relation_name in required_relation_names or required_for_table:
            raise ValueError(f"Required prompt context exceeds token budget: {relation_name}")
        omitted_relations.append(relation_name)

    selected_examples: list[Any] = []
    omitted_examples: list[str] = []
    for example in examples:
        example_id = _example_id(example)
        example_text = f"\n\nFew-shot example {example_id}: {_example_content(example)}"
        proposed_text = "".join(rendered_sections) + example_text
        if estimate_token_count(proposed_text, chars_per_token=chars_per_token) <= token_budget:
            selected_examples.append(example)
            rendered_sections.append(example_text)
        else:
            omitted_examples.append(example_id)

    included_relationships = set(selected_relationships)
    omitted_relationships = sorted(required_relationship_names - included_relationships)
    context_text = "".join(rendered_sections)
    return PackedPromptContext(
        tables=tuple(selected_tables),
        examples=tuple(selected_examples),
        context_text=context_text,
        relationship_names=tuple(dict.fromkeys(selected_relationships)),
        omitted_relations=tuple(omitted_relations),
        omitted_examples=tuple(omitted_examples),
        omitted_relationships=tuple(omitted_relationships),
        estimated_tokens=estimate_token_count(
            context_text,
            chars_per_token=chars_per_token,
        ),
        token_budget=token_budget,
    )


def _relation_name(table: Mapping[str, Any]) -> str:
    return f"{table['schema']}.{table['table_name']}".lower()


def _render_table_context(table: Mapping[str, Any], required_relationships: list[str]) -> str:
    """Render one table and only the relationship lines prioritized for this budget."""
    base = render_schema_context([table])
    relationship_lines = []
    for relationship in table.get("relationships", []):
        if not isinstance(relationship, Mapping):
            continue
        constraint_name = str(relationship.get("constraint_name", ""))
        if constraint_name.lower() not in required_relationships:
            continue
        target = str(relationship.get("target_relation", "unknown"))
        source_columns = relationship.get("source_columns") or relationship.get("columns") or []
        target_columns = relationship.get("target_columns") or []
        relationship_lines.append(
            f"   - {constraint_name}: {', '.join(map(str, source_columns))} -> "
            f"{target} ({', '.join(map(str, target_columns))})"
        )
    if not relationship_lines:
        return base
    return f"{base}\nRelationships:\n" + "\n".join(relationship_lines)


def _example_id(example: Any) -> str:
    if isinstance(example, Mapping):
        identifier = example.get("id")
        metadata = example.get("metadata", {})
        if identifier is None and isinstance(metadata, Mapping):
            identifier = metadata.get("source_id")
        return str(identifier or "unnamed-example")
    identifier = getattr(example, "id", None)
    if identifier is None:
        metadata = getattr(example, "metadata", {})
        identifier = metadata.get("source_id") if isinstance(metadata, Mapping) else None
    return str(identifier or "unnamed-example")


def _example_content(example: Any) -> str:
    if isinstance(example, Mapping):
        return str(example.get("page_content") or example.get("question") or example)
    return str(getattr(example, "page_content", example))


__all__ = [
    "DEFAULT_CHARS_PER_TOKEN",
    "PackedPromptContext",
    "estimate_token_count",
    "pack_retrieval_context",
]
