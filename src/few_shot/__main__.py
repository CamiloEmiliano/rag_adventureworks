"""Validate the packaged few-shot corpus against the configured database."""

from database import harvest_database_schema
from few_shot import (
    get_default_evaluation_holdout,
    get_default_few_shot_catalog,
)
from semantic_layer import get_default_semantic_catalog


def main() -> None:
    """Run static, semantic, holdout, and PostgreSQL EXPLAIN validation."""
    catalog = get_default_few_shot_catalog()
    holdout = get_default_evaluation_holdout()
    physical = harvest_database_schema()
    semantic = get_default_semantic_catalog()
    report = catalog.validate_against(
        physical,
        semantic_catalog=semantic,
        holdout_questions=holdout.questions,
    )
    explain_report = catalog.explain_against_database()
    print(
        f"Validated {report.example_count} examples across "
        f"{len(report.category_counts)} categories and "
        f"{len(report.referenced_relations)} relations."
    )
    print(f"PostgreSQL explained {len(explain_report.explained_examples)} examples.")


if __name__ == "__main__":
    main()
