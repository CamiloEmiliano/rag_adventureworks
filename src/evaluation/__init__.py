"""Repeatable Text-to-SQL evaluation dataset, runner, and reports."""

from typing import Any

_EXPORTS = {
    "DEFAULT_EVALUATION_FILENAME": ("evaluation.dataset", "DEFAULT_EVALUATION_FILENAME"),
    "EvaluationDatasetError": ("evaluation.dataset", "EvaluationDatasetError"),
    "get_default_evaluation_dataset": (
        "evaluation.dataset",
        "get_default_evaluation_dataset",
    ),
    "load_default_evaluation_dataset": (
        "evaluation.dataset",
        "load_default_evaluation_dataset",
    ),
    "load_evaluation_dataset": ("evaluation.dataset", "load_evaluation_dataset"),
    "validate_evaluation_dataset": (
        "evaluation.dataset",
        "validate_evaluation_dataset",
    ),
    "EvaluationCase": ("evaluation.models", "EvaluationCase"),
    "EvaluationCaseResult": ("evaluation.models", "EvaluationCaseResult"),
    "EvaluationConversationTurn": (
        "evaluation.models",
        "EvaluationConversationTurn",
    ),
    "EvaluationDataset": ("evaluation.models", "EvaluationDataset"),
    "EvaluationReport": ("evaluation.models", "EvaluationReport"),
    "EvaluationSummary": ("evaluation.models", "EvaluationSummary"),
    "EvaluationValidationReport": (
        "evaluation.models",
        "EvaluationValidationReport",
    ),
    "ExpectedOutcome": ("evaluation.models", "ExpectedOutcome"),
    "EvaluationRunner": ("evaluation.runner", "EvaluationRunner"),
    "summarize_evaluation_results": (
        "evaluation.runner",
        "summarize_evaluation_results",
    ),
}


def __getattr__(name: str) -> Any:
    """Load evaluation APIs without importing application settings on package discovery."""
    from importlib import import_module

    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module 'evaluation' has no attribute {name}") from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


__all__ = sorted(_EXPORTS)
