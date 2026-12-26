# AdventureWorks Text-to-SQL Evaluation

The versioned benchmark lives in the `evaluation` Python package at `src/evaluation/adventureworks_v1.json`. It is intentionally separate from the few-shot corpus and includes the five reserved holdout questions plus additional deterministic execution, clarification, and abstention cases.

## Validate The Corpus

Static validation requires no live PostgreSQL or Ollama service. It checks 30-50 case bounds, duplicate and few-shot collisions, holdout coverage, semantic relation/relationship/join-path references, and reference-SQL AST properties.

```bash
make validate-evaluation
```

## Run Live Evaluation

The live runner uses the configured local PostgreSQL AdventureWorks database and Ollama models. It records retrieval recall, required-table and bridge-table recall, join correctness, hallucinated object rate, valid-SQL rate, execution success, correction rate, expected outcome correctness, result correctness, and p50/p95 latency.

```bash
# LLM_MODEL and EMBEDDING_MODEL must identify models available from local Ollama.
make evaluate
```

Run a subset while iterating:

```bash
python -m evaluation --case rd_department_catalog --case current_employee_roster
python -m evaluation --limit 5 --output /tmp/evaluation-smoke.json
```

The default full run writes `eval/baseline_report.json`. The report contains aggregate metrics plus per-case evidence: retrieved relations, generated SQL, response status, correction use, latency, and errors.

## Baseline Snapshot

The checked-in report used PostgreSQL 16, local `qwen2.5:7b`, and local `qwen3-embedding:0.6b`. The reference comparison ran with `DB_MAX_RESULT_ROWS=100000` so broad customer and order queries could be compared as complete deterministic sets.

- Cases: 33 (27 execution, 3 clarification, 3 abstention)
- Retrieval recall@k / required-table recall: 0.926 / 0.926
- Bridge-table recall / join-path correctness: 0.882 / 0.970
- Hallucinated object rate: 0.000
- Valid SQL / execution / result correctness: 0.733 / 0.704 / 0.111
- Auto-correction: 0.000
- Clarification / abstention correctness: 1.000 / 0.000
- Latency p50 / p95: 18.48 s / 48.78 s

The baseline is an observation point, not a quality target. In particular, it deliberately exposes the model's current gap between valid, executable SQL and semantically correct results.
