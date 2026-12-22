"""Structured analytics intent interpretation backed by local Ollama."""

import logging
import re

from adapters.ollama_model import ollama_chat_model
from config import LLM_MODEL
from models import QueryAnalysis
from semantic_layer import SemanticCatalog, get_default_semantic_catalog

logger = logging.getLogger(__name__)


class OllamaQueryAnalysisAdapter:
    """Interpret normalized analytics requests into one validated semantic plan."""

    def __init__(
        self,
        *,
        model: str = LLM_MODEL,
        semantic_catalog: SemanticCatalog | None = None,
    ) -> None:
        self.model = model
        self.semantic_catalog = semantic_catalog

    def analyze(self, *, original_query: str, normalized_query: str) -> QueryAnalysis:
        """Return a validated plan while preserving the exact caller intent strings."""
        catalog = self.semantic_catalog or get_default_semantic_catalog()
        try:
            response = ollama_chat_model.structured(
                schema=QueryAnalysis,
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._build_system_prompt(catalog),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Original user question: {original_query}\n"
                            f"Normalized standalone question: {normalized_query}"
                        ),
                    },
                ],
                options={"temperature": 0.0},
            )
        except Exception:
            logger.warning(
                "Structured query analysis unavailable; using semantic fallback", exc_info=True
            )
            return self._build_semantic_fallback(original_query, normalized_query, catalog)
        fallback = self._build_semantic_fallback(original_query, normalized_query, catalog)
        if not isinstance(response, QueryAnalysis):
            logger.warning("Query analysis model returned an unexpected structured type")
            return fallback

        updates: dict[str, object] = {
            "original_query": original_query,
            "normalized_query": normalized_query,
        }
        for field_name in (
            "requested_entities",
            "requested_metrics",
            "dimensions",
            "filters",
            "date_windows",
            "grouping",
            "ordering",
            "explicit_tables",
            "explicit_columns",
            "unresolved_ambiguities",
        ):
            structured_values = self._sanitize_structured_field(
                field_name,
                getattr(response, field_name),
                catalog,
            )
            fallback_values = getattr(fallback, field_name)
            updates[field_name] = tuple(dict.fromkeys((*structured_values, *fallback_values)))
        return response.model_copy(update=updates)

    @classmethod
    def _sanitize_structured_field(
        cls,
        field_name: str,
        values: tuple[str, ...],
        catalog: SemanticCatalog,
    ) -> tuple[str, ...]:
        """Canonicalize schema references and discard model-invented objects."""
        if field_name in {"requested_entities", "explicit_tables"}:
            return tuple(
                dict.fromkeys(
                    canonical
                    for value in values
                    if (canonical := value.strip().lower()) in catalog.relations
                )
            )
        if field_name == "requested_metrics":
            return tuple(
                dict.fromkeys(
                    canonical
                    for value in values
                    if (canonical := value.strip().lower()) in catalog.metrics
                )
            )
        if field_name == "explicit_columns":
            return tuple(
                dict.fromkeys(
                    canonical
                    for value in values
                    if cls._is_known_column_reference(
                        canonical := value.strip().lower(),
                        catalog,
                    )
                )
            )
        if field_name == "unresolved_ambiguities":
            approved = {metadata.clarification for metadata in catalog.ambiguous_terms.values()}
            return tuple(value for value in values if value in approved)
        return values

    @classmethod
    def _build_semantic_fallback(
        cls,
        original_query: str,
        normalized_query: str,
        catalog: SemanticCatalog,
    ) -> QueryAnalysis:
        """Build deterministic fields from versioned semantic aliases and date patterns."""
        lowered_query = normalized_query.lower()
        direct_entities: dict[str, str] = {}
        for relation_name, metadata in catalog.relations.items():
            terms = (relation_name.rsplit(".", 1)[-1], *metadata.aliases)
            matched_term = next(
                (term for term in terms if cls._contains_term(lowered_query, term)),
                None,
            )
            if matched_term is not None:
                dimension = matched_term.lower().removesuffix("s")
                direct_entities[relation_name] = dimension

        matched_metrics = tuple(
            metric_name
            for metric_name, metadata in sorted(catalog.metrics.items())
            if any(
                cls._contains_term(lowered_query, term) for term in (metric_name, *metadata.aliases)
            )
        )
        requested_entities = set(direct_entities)
        for metric_name in matched_metrics:
            requested_entities.update(
                reference.rsplit(".", 1)[0]
                for reference in catalog.metrics[metric_name].column_references
            )

        dimensions = tuple(dict.fromkeys(direct_entities.values()))
        grouping = (
            dimensions
            if dimensions and (matched_metrics or re.search(r"\b(?:by|each|per)\b", lowered_query))
            else ()
        )
        date_windows = tuple(
            dict.fromkeys(re.findall(r"\b\d{4}(?:-\d{2}-\d{2})?\b", normalized_query))
        )
        ordering: tuple[str, ...]
        if re.search(r"\b(?:top|highest|rank|descending)\b", lowered_query):
            ordering = ("descending",)
        elif re.search(r"\b(?:bottom|lowest|ascending)\b", lowered_query):
            ordering = ("ascending",)
        else:
            ordering = ()

        explicit_tables = tuple(
            term
            for term in re.findall(r"\b[a-z_][\w]*\.[a-z_][\w]*\b", normalized_query, re.I)
            if term.lower() in catalog.relations
        )
        explicit_columns = tuple(
            term
            for term in re.findall(
                r"\b[a-z_][\w]*\.[a-z_][\w]*\.[a-z_][\w]*\b",
                normalized_query,
                re.I,
            )
            if cls._is_known_column_reference(term, catalog)
        )
        filters = tuple(
            dict.fromkeys(
                match.strip().rstrip(".?!")
                for match in re.findall(
                    r"\b(?:where|for)\s+([^.!?]+?)(?:\s+only\b|[.!?]|$)",
                    normalized_query,
                    flags=re.I,
                )
                if match.strip() not in date_windows
            )
        )
        unresolved_ambiguities = cls._extract_unresolved_ambiguities(
            lowered_query,
            catalog,
            matched_metrics,
            direct_entities,
        )
        return QueryAnalysis(
            original_query=original_query,
            normalized_query=normalized_query,
            requested_entities=tuple(sorted(requested_entities)),
            requested_metrics=matched_metrics,
            dimensions=dimensions,
            filters=filters,
            date_windows=date_windows,
            grouping=grouping,
            ordering=ordering,
            explicit_tables=explicit_tables,
            explicit_columns=explicit_columns,
            unresolved_ambiguities=unresolved_ambiguities,
        )

    @staticmethod
    def _contains_term(query: str, term: str) -> bool:
        """Match canonical terms at word boundaries with a minimal singular/plural fallback."""
        normalized_term = term.strip().lower()
        variants = {normalized_term}
        if normalized_term.endswith("s") and len(normalized_term) > 1:
            variants.add(normalized_term[:-1])
        return any(re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", query) for variant in variants)

    @classmethod
    def _extract_unresolved_ambiguities(
        cls,
        query: str,
        catalog: SemanticCatalog,
        matched_metrics: tuple[str, ...],
        direct_entities: dict[str, str],
    ) -> tuple[str, ...]:
        """Resolve catalog ambiguities when specific metric/entity context is present."""
        metrics = set(matched_metrics)
        ambiguities: list[str] = []
        for term, metadata in sorted(catalog.ambiguous_terms.items()):
            if not cls._contains_term(query, term):
                continue

            resolved = False
            if term == "quantity":
                resolved = bool(metrics & {"units_sold", "inventory_quantity"})
            elif term == "sales":
                resolved = bool(metrics) or bool(
                    re.search(
                        r"\bsales\s+(?:department|order|representative|territory)\b",
                        query,
                    )
                )
            elif term == "name":
                resolved = bool(direct_entities)
            elif term == "date":
                resolved = any(
                    cls._contains_term(query, alias)
                    for date_metadata in catalog.date_columns.values()
                    for alias in date_metadata.aliases
                )
            if not resolved:
                ambiguities.append(metadata.clarification)
        return tuple(ambiguities)

    @staticmethod
    def _is_known_column_reference(reference: str, catalog: SemanticCatalog) -> bool:
        """Return whether a schema.table.column reference is represented in semantics."""
        relation_name, column_name = reference.lower().rsplit(".", 1)
        metadata = catalog.relations.get(relation_name)
        return metadata is not None and column_name in metadata.columns

    @staticmethod
    def _build_system_prompt(catalog: SemanticCatalog) -> str:
        """Build compact semantic guidance for deterministic structured analysis."""
        relations = "\n".join(
            f"- {name}: {', '.join(metadata.aliases) or '(no aliases)'}"
            for name, metadata in sorted(catalog.relations.items())
        )
        metrics = "\n".join(
            f"- {name}: {', '.join(metadata.aliases) or '(no aliases)'}"
            for name, metadata in sorted(catalog.metrics.items())
        )
        date_roles = "\n".join(
            f"- {name}: {metadata.column_reference}; aliases: "
            f"{', '.join(metadata.aliases) or '(none)'}"
            for name, metadata in sorted(catalog.date_columns.items())
        )
        ambiguous_terms = "\n".join(
            f"- {term}: {metadata.clarification}"
            for term, metadata in sorted(catalog.ambiguous_terms.items())
        )
        return f"""You interpret AdventureWorks analytics questions into a stable query plan.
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
"""


ollama_query_analyzer = OllamaQueryAnalysisAdapter()


__all__ = ["OllamaQueryAnalysisAdapter", "ollama_query_analyzer"]
