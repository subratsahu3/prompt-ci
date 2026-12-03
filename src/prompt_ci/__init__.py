"""Prompt CI: deterministic LLM regression, schema, and cost-diff testing."""

from .runner import (
    CaseResult,
    PromptCase,
    SuiteReport,
    cosine_bow_similarity,
    evaluate_suite,
    validate_json_schema,
)

__all__ = [
    "CaseResult",
    "PromptCase",
    "SuiteReport",
    "cosine_bow_similarity",
    "evaluate_suite",
    "validate_json_schema",
]
__version__ = "0.1.0"
