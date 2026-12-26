"""Command-line interface for local Text-to-SQL evaluation."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AdventureWorks Text-to-SQL benchmark")
    parser.add_argument("--dataset", help="Evaluation dataset JSON path")
    parser.add_argument("--output", default="eval/baseline_report.json")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case", action="append", dest="case_ids", default=None)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the benchmark corpus and reference SQL without starting a live run",
    )
    return parser.parse_args()


def _build_live_runner(top_k: int) -> Any:
    from adapters.query_interpretation import ollama_query_analyzer
    from database import execute_query_page, harvest_database_schema
    from enrichment import ContextEnrichmentEngine
    from evaluation.runner import EvaluationRunner
    from generator import generate_postgres_sql
    from retriever import SchemaRetriever
    from semantic_layer import get_default_semantic_catalog

    schema_catalog = harvest_database_schema()
    semantic_catalog = get_default_semantic_catalog()
    schema_retriever = SchemaRetriever(schema_catalog, semantic_catalog)
    return EvaluationRunner(
        schema_catalog=schema_catalog,
        schema_retriever=schema_retriever,
        sql_generator=generate_postgres_sql,
        database_executor=execute_query_page,
        context_enricher=ContextEnrichmentEngine(),
        query_analyzer=ollama_query_analyzer,
        base_top_k=top_k,
    )


def _write_report(path: str, report: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def main() -> int:
    """Validate or run the local evaluation corpus."""
    args = _parse_args()
    if args.validate_only:
        os.environ.setdefault("POSTGRES_USER", "evaluation_static_admin")
        os.environ.setdefault("APP_DATABASE_USER", "evaluation_static_reader")
        os.environ.setdefault("APP_DATABASE_PSWD", "evaluation-static")
        os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
        os.environ.setdefault("POSTGRES_PORT", "5432")
        os.environ.setdefault("APP_API_KEY", "evaluation-static")

    from evaluation.dataset import load_evaluation_dataset, validate_evaluation_dataset
    from few_shot import get_default_evaluation_holdout, get_default_few_shot_catalog
    from semantic_layer import get_default_semantic_catalog

    dataset = load_evaluation_dataset(args.dataset)
    validation = validate_evaluation_dataset(
        dataset,
        semantic_catalog=get_default_semantic_catalog(),
        few_shot_catalog=get_default_few_shot_catalog(),
        holdout=get_default_evaluation_holdout(),
    )
    if args.validate_only:
        print(json.dumps(validation.model_dump(mode="json"), indent=2))
        return 0

    from config import EMBEDDING_MODEL, LLM_MODEL

    runner = _build_live_runner(args.top_k)
    try:
        report = runner.run_dataset(
            dataset,
            mode="live_local",
            case_ids=args.case_ids,
            limit=args.limit,
            notes=(
                f"Chat model: {LLM_MODEL}",
                f"Embedding model: {EMBEDDING_MODEL}",
            ),
            on_case_complete=lambda result: print(
                f"[{result.case_id}] {result.actual_outcome} "
                f"executed={result.execution_success} result={result.result_correct} "
                f"latency_ms={result.latency_ms:.1f}",
                file=sys.stderr,
                flush=True,
            ),
        )
    finally:
        from database import close_connection_pool

        close_connection_pool()
    _write_report(args.output, report)
    print(json.dumps(report.summary.model_dump(mode="json"), indent=2))
    print(f"Evaluation report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
