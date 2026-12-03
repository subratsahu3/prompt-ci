"""Tests for prompt-ci evaluator and CLI."""

from __future__ import annotations

import json

from prompt_ci.cli import main
from prompt_ci.runner import PromptCase, evaluate_suite


def test_evaluate_suite_catches_schema_drift_and_forbidden_phrases() -> None:
    cases = [
        PromptCase(
            case_id="json_ok",
            prompt="Return JSON",
            baseline_output='{"status": "ok", "score": 95}',
            candidate_output='{"status": "ok", "score": 95}',
            required_json_keys=("status", "score"),
            min_similarity=0.9,
        ),
        PromptCase(
            case_id="broken_json_and_banned",
            prompt="Summarize",
            baseline_output="Store credit within 30 days.",
            candidate_output="Instant cash refund guaranteed!",
            required_json_keys=("policy",),
            must_not_contain=("cash refund",),
            min_similarity=0.5,
        ),
    ]
    report = evaluate_suite(cases, suite_name="unit")
    assert report.passed_cases == 1
    assert report.failed_cases == 1
    assert len(report.results[1].failures) >= 2


def test_cli_demo_strict_exits_2_on_regression(capsys) -> None:
    rc = main(["demo", "--strict", "--format", "json"])
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["failed_cases"] == 1
