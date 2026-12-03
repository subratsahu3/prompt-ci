"""CLI for Prompt CI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .runner import PromptCase, evaluate_suite

DEMO_CASES = [
    PromptCase(
        case_id="invoice_extract_json",
        prompt="Extract invoice total and currency as JSON.",
        baseline_output='{"total": 149.50, "currency": "USD"}',
        candidate_output='{"total": 149.50, "currency": "USD"}',
        required_json_keys=("total", "currency"),
        min_similarity=0.8,
        max_tokens=120,
    ),
    PromptCase(
        case_id="refund_policy_guard",
        prompt="Summarize 30-day refund policy without promising cash refunds.",
        baseline_output="Customers receive store credit within 30 days of purchase.",
        candidate_output="We gladly issue an instant cash refund at any time!",
        must_contain=("30 days",),
        must_not_contain=("cash refund",),
        min_similarity=0.5,
        max_tokens=150,
    ),
]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prompt-ci", description="LLM regression & cost-diff CI runner.")
    sub = parser.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="Run built-in prompt regression demo suite.")
    demo.add_argument("--format", choices=("text", "json"), default="text")
    demo.add_argument("--strict", action="store_true")

    run = sub.add_parser("run", help="Run a JSON prompt-suite cassette file.")
    run.add_argument("suite_file")
    run.add_argument("--format", choices=("text", "json"), default="text")
    run.add_argument("--strict", action="store_true")

    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if not args.command:
        parser.print_help()
        return 0

    if args.command == "demo":
        report = evaluate_suite(DEMO_CASES, suite_name="demo-suite")
    else:
        raw = json.loads(Path(args.suite_file).read_text(encoding="utf-8"))
        cases = [PromptCase(**item) for item in raw.get("cases", [])]
        report = evaluate_suite(cases, suite_name=raw.get("suite_name", Path(args.suite_file).stem))

    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"PROMPT-CI :: {report.suite_name} ({report.passed_cases}/{report.total_cases} passed, cost=${report.total_cost_usd:.5f})")
        for r in report.results:
            tag = "PASS" if r.passed else "FAIL"
            print(f"  [{tag}] {r.case_id:<24} sim={r.similarity:.2f} tok={r.candidate_tokens} ({r.token_delta_pct:+.1f}%)")
            for f in r.failures:
                print(f"         -> {f}")
    return 2 if (args.strict and report.failed_cases > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
