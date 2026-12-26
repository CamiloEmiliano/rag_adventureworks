"""Deterministic Text-to-SQL evaluation runner and metric instrumentation."""

import math
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pglast import ast, parse_sql
from pglast.visitors import Visitor

from evaluation.models import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationDataset,
    EvaluationReport,
    EvaluationSummary,
    ExpectedOutcome,
)
from generator import validate_sql_references
from models import DatabaseQueryPage, QueryPayload, SchemaCatalog, StandardResponse
from protocols import (
    ContextEnrichmentProvider,
    DatabasePageExecutionResult,
    PagedDatabaseExecutionProvider,
    QueryAnalysisProvider,
    SchemaRecord,
    SchemaRetrievalProvider,
    SqlGenerationProvider,
)
from query_service import QueryService
from sql_policy import validate_read_only_sql


class _SqlReferenceVisitor(Visitor):
    """Collect relation aliases and equality column pairs from one PostgreSQL AST."""

    def __init__(self) -> None:
        self.alias_to_relation: dict[str, str] = {}
        self.relations: set[str] = set()
        self.equality_pairs: list[tuple[str, str]] = []

    def visit_RangeVar(self, ancestors: Any, node: ast.RangeVar) -> None:
        del ancestors
        relation = str(node.relname).lower()
        if node.schemaname:
            relation = f"{node.schemaname}.{relation}".lower()
        self.relations.add(relation)
        alias = node.alias
        qualifier = (
            str(alias.aliasname).lower() if alias is not None else relation.rsplit(".", 1)[-1]
        )
        self.alias_to_relation[qualifier] = relation
        self.alias_to_relation[relation.rsplit(".", 1)[-1]] = relation

    def visit_A_Expr(self, ancestors: Any, node: ast.A_Expr) -> None:
        del ancestors
        operator = _string_parts(node.name)
        if operator != ("=",):
            return
        left = _column_reference(node.lexpr)
        right = _column_reference(node.rexpr)
        if left is not None and right is not None:
            self.equality_pairs.append((left, right))


@dataclass
class _GenerationRecord:
    prompt: str
    sql: str | None
    error: str | None


class _RecordingRetriever:
    """Record every schema retrieval call while preserving the public provider contract."""

    def __init__(self, delegate: SchemaRetrievalProvider) -> None:
        self.delegate = delegate
        self.catalog = delegate.catalog
        self.calls: list[tuple[str, int, tuple[str, ...]]] = []

    def retrieve_top_tables(self, user_query: str, top_k: int) -> list[SchemaRecord]:
        tables = self.delegate.retrieve_top_tables(user_query, top_k)
        relations = tuple(_schema_relation(table) for table in tables)
        self.calls.append((user_query, top_k, relations))
        return tables


class _RecordingGenerator:
    """Record successful and failed generation adapter calls."""

    def __init__(self, delegate: SqlGenerationProvider) -> None:
        self.delegate = delegate
        self.calls: list[_GenerationRecord] = []

    def __call__(
        self,
        enriched_query: str,
        retrieved_tables: list[SchemaRecord],
        full_catalog_tables: list[SchemaRecord] | None = None,
    ) -> str:
        try:
            sql = self.delegate(
                enriched_query,
                retrieved_tables,
                full_catalog_tables=full_catalog_tables,
            )
        except Exception as exc:
            self.calls.append(_GenerationRecord(enriched_query, None, str(exc)))
            raise
        self.calls.append(_GenerationRecord(enriched_query, sql, None))
        return sql


class _RecordingExecutor:
    """Record paged database execution attempts made by QueryService."""

    def __init__(self, delegate: PagedDatabaseExecutionProvider) -> None:
        self.delegate = delegate
        self.calls: list[tuple[str, DatabasePageExecutionResult]] = []

    def __call__(
        self,
        sql_query: str,
        *,
        offset: int = 0,
        limit: int = 25,
    ) -> DatabasePageExecutionResult:
        result = self.delegate(sql_query, offset=offset, limit=limit)
        self.calls.append((sql_query, result))
        return result


class EvaluationRunner:
    """Run benchmark cases through injected production-compatible adapters."""

    def __init__(
        self,
        *,
        schema_catalog: SchemaCatalog,
        schema_retriever: SchemaRetrievalProvider,
        sql_generator: SqlGenerationProvider,
        database_executor: PagedDatabaseExecutionProvider,
        context_enricher: ContextEnrichmentProvider,
        query_analyzer: QueryAnalysisProvider | None = None,
        reference_executor: PagedDatabaseExecutionProvider | None = None,
        base_top_k: int = 8,
        reference_result_limit: int = 1_000,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.schema_catalog = schema_catalog
        self.schema_retriever = schema_retriever
        self.sql_generator = sql_generator
        self.database_executor = database_executor
        self.reference_executor = reference_executor or database_executor
        self.context_enricher = context_enricher
        self.query_analyzer = query_analyzer
        self.base_top_k = base_top_k
        self.reference_result_limit = reference_result_limit
        self.timer = timer

    def run_case(self, case: EvaluationCase) -> EvaluationCaseResult:
        """Run one case and return evidence-rich metrics without exposing provider secrets."""
        recording_retriever = _RecordingRetriever(self.schema_retriever)
        recording_generator = _RecordingGenerator(self.sql_generator)
        recording_executor = _RecordingExecutor(self.database_executor)
        service = QueryService(
            schema_retriever=recording_retriever,
            sql_generator=recording_generator,
            database_executor=recording_executor,
            context_enricher=self.context_enricher,
            query_analyzer=self.query_analyzer,
            base_top_k=self.base_top_k,
        )
        request = QueryPayload(
            prompt=case.question,
            history=[turn.model_dump() for turn in case.conversation_history],
        )
        started = self.timer()
        response: StandardResponse | None = None
        error: str | None = None
        try:
            response = service.process_analytics(request, f"evaluation-{case.id}")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = max((self.timer() - started) * 1_000, 0.0)

        first_relations = recording_retriever.calls[0][2] if recording_retriever.calls else ()
        retrieved_relations = tuple(
            dict.fromkeys(
                relation for _, _, relations in recording_retriever.calls for relation in relations
            )
        )
        generated_sql = _extract_generated_sql(response, recording_generator.calls)
        actual_outcome = _classify_outcome(response, error)
        if error is None:
            error = _response_terminal_error(response)
        outcome_correct = actual_outcome == case.expected_outcome.value
        clarification_correct = _clarification_correct(case, response)
        abstention_correct = (
            actual_outcome == ExpectedOutcome.ABSTAIN.value
            if case.expected_outcome is ExpectedOutcome.ABSTAIN
            else None
        )

        retrieval_recall = _fraction_recalled(case.required_relations, first_relations)
        required_relations = set(case.required_relations) - set(case.required_bridge_relations)
        required_table_recall = _fraction_recalled(required_relations, first_relations)
        bridge_table_recall = _fraction_recalled(case.required_bridge_relations, first_relations)

        expected_execution = case.expected_outcome is ExpectedOutcome.EXECUTE
        valid_sql: bool | None = False if expected_execution else None
        sql_properties_correct: bool | None = False if expected_execution else None
        hallucinated_object_rate: float | None = None
        join_path_correctness: float | None = None
        execution_success: bool | None = False if expected_execution else None
        result_correct: bool | None = False if expected_execution else None
        if generated_sql is not None:
            valid_sql = self._valid_sql(generated_sql)
            hallucinated_object_rate = (
                0.0 if self._schema_references_are_valid(generated_sql) else 1.0
            )
            sql_properties_correct = _sql_properties_correct(case, generated_sql)
            join_path_correctness = self._join_path_correctness(case, generated_sql)
            if case.expected_outcome is ExpectedOutcome.EXECUTE:
                execution_success = _response_execution_success(response)
                if execution_success and case.reference_sql is not None:
                    result_correct = self._result_correct(case, generated_sql)

        correction_used = bool(
            response is not None
            and isinstance(response.payload.get("auto_corrected"), bool)
            and response.payload["auto_corrected"]
        )
        return EvaluationCaseResult(
            case_id=case.id,
            question=case.question,
            expected_outcome=case.expected_outcome,
            actual_outcome=actual_outcome,
            outcome_correct=outcome_correct,
            clarification_correct=clarification_correct,
            abstention_correct=abstention_correct,
            retrieval_recall_at_k=retrieval_recall,
            required_table_recall=required_table_recall,
            bridge_table_recall=bridge_table_recall,
            join_path_correctness=join_path_correctness,
            hallucinated_object_rate=hallucinated_object_rate,
            valid_sql=valid_sql,
            sql_properties_correct=sql_properties_correct,
            execution_success=execution_success,
            correction_used=correction_used,
            result_correct=result_correct,
            latency_ms=elapsed_ms,
            first_retrieved_relations=first_relations,
            retrieved_relations=retrieved_relations,
            generated_sql=generated_sql,
            response_status=response.status if response is not None else None,
            error=error,
        )

    def run_dataset(
        self,
        dataset: EvaluationDataset,
        *,
        mode: str = "live_local",
        case_ids: Sequence[str] | None = None,
        limit: int | None = None,
        notes: Sequence[str] = (),
        on_case_complete: Callable[[EvaluationCaseResult], None] | None = None,
    ) -> EvaluationReport:
        """Run selected dataset cases and aggregate machine-readable metrics."""
        selected = tuple(dataset.cases)
        if case_ids is not None:
            allowed = set(case_ids)
            selected = tuple(case for case in selected if case.id in allowed)
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be positive")
            selected = selected[:limit]

        results: list[EvaluationCaseResult] = []
        for case in selected:
            result = self.run_case(case)
            results.append(result)
            if on_case_complete is not None:
                on_case_complete(result)
        return EvaluationReport(
            dataset_version=dataset.version,
            generated_at=datetime.now(UTC).isoformat(),
            mode=mode,
            top_k=self.base_top_k,
            summary=summarize_evaluation_results(results),
            cases=results,
            notes=tuple(notes),
        )

    def _valid_sql(self, sql: str) -> bool:
        try:
            validate_read_only_sql(sql)
            self._validate_schema_references(sql)
            return True
        except ValueError:
            return False

    def _schema_references_are_valid(self, sql: str) -> bool:
        try:
            self._validate_schema_references(sql)
            return True
        except ValueError:
            return False

    def _validate_schema_references(self, sql: str) -> None:
        catalog_records = list(self.schema_retriever.catalog.values())
        validate_sql_references(sql, catalog_records, catalog_records)

    def _join_path_correctness(self, case: EvaluationCase, sql: str) -> float:
        if not case.required_relationships:
            return 1.0
        try:
            parsed = parse_sql(sql)
        except Exception:
            return 0.0
        visitor = _SqlReferenceVisitor()
        visitor(parsed)
        relationships = {
            relationship.constraint_name: relationship
            for relationship in self.schema_catalog.relationships
        }
        matched = 0
        for constraint_name in case.required_relationships:
            relationship = relationships.get(constraint_name)
            if relationship is None:
                continue
            if _relationship_is_present(relationship, visitor):
                matched += 1
        return matched / len(case.required_relationships)

    def _result_correct(self, case: EvaluationCase, actual_sql: str) -> bool:
        if case.reference_sql is None:
            return False
        try:
            actual = self._fetch_complete_result(actual_sql)
            expected = self._fetch_complete_result(case.reference_sql)
        except Exception:
            return False
        if actual is None or expected is None:
            return False
        actual_columns, actual_rows, actual_total = actual
        expected_columns, expected_rows, expected_total = expected
        expected_output_columns = tuple(case.expected_output_columns)
        if actual_columns != expected_output_columns or expected_columns != expected_output_columns:
            return False
        if actual_total != expected_total:
            return False
        if case.ordered_result:
            return list(actual_rows) == list(expected_rows)
        return sorted(actual_rows, key=repr) == sorted(expected_rows, key=repr)

    def _fetch_complete_result(
        self,
        sql: str,
    ) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...], int] | None:
        columns: tuple[str, ...] | None = None
        rows: list[tuple[str, ...]] = []
        total_records: int | None = None
        offset = 0
        while True:
            page = self.reference_executor(
                sql,
                offset=offset,
                limit=self.reference_result_limit,
            )
            if not isinstance(page, DatabaseQueryPage) or page.offset != offset:
                return None
            page_columns = tuple(page.columns)
            if columns is None:
                columns = page_columns
                total_records = page.total_records
            elif page_columns != columns or page.total_records != total_records:
                return None
            rows.extend(_normalize_row(row) for row in page.rows)
            offset += len(page.rows)
            if total_records is not None and offset >= total_records:
                return columns, tuple(rows), total_records
            if not page.rows:
                return None


def summarize_evaluation_results(
    results: Sequence[EvaluationCaseResult],
) -> EvaluationSummary:
    latencies = [result.latency_ms for result in results]
    return EvaluationSummary(
        case_count=len(results),
        retrieval_recall_at_k=_average([result.retrieval_recall_at_k for result in results]),
        required_table_recall=_average([result.required_table_recall for result in results]),
        bridge_table_recall=_average([result.bridge_table_recall for result in results]),
        join_path_correctness=_average([result.join_path_correctness for result in results]),
        hallucinated_object_rate=_average([result.hallucinated_object_rate for result in results]),
        valid_sql_rate=_boolean_average([result.valid_sql for result in results]),
        execution_success_rate=_boolean_average([result.execution_success for result in results]),
        correction_rate=_boolean_average(
            [
                result.correction_used
                for result in results
                if result.expected_outcome is ExpectedOutcome.EXECUTE
            ]
        ),
        outcome_correctness_rate=_boolean_average([result.outcome_correct for result in results]),
        clarification_correctness_rate=_boolean_average(
            [result.clarification_correct for result in results]
        ),
        abstention_correctness_rate=_boolean_average(
            [result.abstention_correct for result in results]
        ),
        result_correctness_rate=_boolean_average([result.result_correct for result in results]),
        latency_p50_ms=_percentile(latencies, 0.5),
        latency_p95_ms=_percentile(latencies, 0.95),
    )


def _extract_generated_sql(
    response: StandardResponse | None,
    generation_calls: Sequence[_GenerationRecord],
) -> str | None:
    if response is not None:
        generated_sql = response.payload.get("generated_sql")
        if isinstance(generated_sql, str) and generated_sql:
            return generated_sql
    successful = [record.sql for record in generation_calls if record.sql]
    return successful[-1] if successful else None


def _classify_outcome(response: StandardResponse | None, error: str | None) -> str:
    if error is not None:
        return "pipeline_error"
    if response is None:
        return "no_response"
    if response.status == "Clarification required.":
        return ExpectedOutcome.CLARIFY.value
    if response.status == "Insufficient schema context.":
        return ExpectedOutcome.ABSTAIN.value
    if response.payload.get("generated_sql"):
        return ExpectedOutcome.EXECUTE.value
    return "terminal_failure"


def _response_execution_success(response: StandardResponse | None) -> bool:
    if response is None:
        return False
    return response.status in {
        "Query executed successfully.",
        "Query executed successfully after automatic correction.",
    }


def _response_terminal_error(response: StandardResponse | None) -> str | None:
    if response is None:
        return None
    execution_error = response.payload.get("execution_error")
    return execution_error if isinstance(execution_error, str) else None


def _clarification_correct(
    case: EvaluationCase,
    response: StandardResponse | None,
) -> bool | None:
    if case.expected_outcome is not ExpectedOutcome.CLARIFY:
        return None
    if response is None or response.status != "Clarification required.":
        return False
    clarification = str(response.payload.get("clarification", "")).lower()
    return all(term.lower() in clarification for term in case.clarification_terms)


def _fraction_recalled(required: Collection[str], retrieved: Collection[str]) -> float | None:
    required_set = set(required)
    if not required_set:
        return None
    return len(required_set.intersection(retrieved)) / len(required_set)


def _schema_relation(table: SchemaRecord) -> str:
    return f"{table['schema']}.{table['table_name']}".lower()


def _sql_properties_correct(case: EvaluationCase, sql: str) -> bool:
    lowered = sql.lower()
    return all(fragment.lower() in lowered for fragment in case.required_sql_fragments) and all(
        fragment.lower() not in lowered for fragment in case.forbidden_sql_fragments
    )


def _relationship_is_present(relationship: Any, visitor: _SqlReferenceVisitor) -> bool:
    source = relationship.source_relation.lower()
    target = relationship.target_relation.lower()
    if source not in visitor.relations or target not in visitor.relations:
        return False
    expected_pairs = {
        (f"{source}.{source_column.lower()}", f"{target}.{target_column.lower()}")
        for source_column, target_column in zip(
            relationship.source_columns,
            relationship.target_columns,
            strict=True,
        )
    }
    for left, right in visitor.equality_pairs:
        canonical_left = _canonical_column(left, visitor.alias_to_relation)
        canonical_right = _canonical_column(right, visitor.alias_to_relation)
        if canonical_left is None or canonical_right is None:
            continue
        if (canonical_left, canonical_right) in expected_pairs or (
            canonical_right,
            canonical_left,
        ) in expected_pairs:
            return True
    return False


def _canonical_column(reference: str, aliases: Mapping[str, str]) -> str | None:
    parts = reference.lower().split(".")
    if len(parts) == 3:
        return reference.lower()
    if len(parts) == 2 and parts[0] in aliases:
        return f"{aliases[parts[0]]}.{parts[1]}"
    return None


def _column_reference(node: Any) -> str | None:
    if not isinstance(node, ast.ColumnRef):
        return None
    parts = [part.sval for part in node.fields if isinstance(part, ast.String)]
    return ".".join(parts) if parts else None


def _string_parts(node: Any) -> tuple[str, ...]:
    return tuple(
        str(part.sval)
        for part in node
        if isinstance(part, ast.String) and isinstance(part.sval, str)
    )


def _normalize_row(row: Sequence[Any]) -> tuple[str, ...]:
    return tuple(_normalize_value(value) for value in row)


def _normalize_value(value: Any) -> str:
    if value is None:
        return "<null>"
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _average(values: Sequence[float | None]) -> float | None:
    eligible = [value for value in values if value is not None]
    return sum(eligible) / len(eligible) if eligible else None


def _boolean_average(values: Sequence[bool | None]) -> float | None:
    eligible = [value for value in values if value is not None]
    return sum(eligible) / len(eligible) if eligible else None


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(math.ceil(percentile * len(ordered)) - 1, 0)
    return float(ordered[index])


__all__ = ["EvaluationRunner", "summarize_evaluation_results"]
