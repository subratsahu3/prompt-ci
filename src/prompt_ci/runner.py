"""Deterministic LLM cassette evaluator: schema checks, semantic similarity, and cost budgets."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class PromptCase:
    case_id: str
    prompt: str
    baseline_output: str
    candidate_output: str
    required_json_keys: tuple[str, ...] = ()
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()
    min_similarity: float = 0.55
    max_tokens: int = 500
    cost_per_1k_tokens: float = 0.002

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    similarity: float
    baseline_tokens: int
    candidate_tokens: int
    token_delta_pct: float
    candidate_cost_usd: float
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteReport:
    suite_name: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    total_baseline_tokens: int
    total_candidate_tokens: int
    total_cost_usd: float
    results: list[CaseResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "total_baseline_tokens": self.total_baseline_tokens,
            "total_candidate_tokens": self.total_candidate_tokens,
            "total_cost_usd": self.total_cost_usd,
            "results": [r.to_dict() for r in self.results],
        }


def estimate_tokens(text: str) -> int:
    if not text.strip():
        return 0
    return max(1, math.ceil(len(text) / 4.0))


def cosine_bow_similarity(a: str, b: str) -> float:
    ta = Counter(_TOKEN_RE.findall(a.lower()))
    tb = Counter(_TOKEN_RE.findall(b.lower()))
    if not ta or not tb:
        return 1.0 if (not ta and not tb) else 0.0
    common = set(ta) & set(tb)
    dot = sum(ta[k] * tb[k] for k in common)
    na = math.sqrt(sum(v * v for v in ta.values()))
    nb = math.sqrt(sum(v * v for v in tb.values()))
    return dot / (na * nb) if (na > 0 and nb > 0) else 0.0


def validate_json_schema(text: str, required_keys: Sequence[str]) -> list[str]:
    if not required_keys:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON output: {exc.msg}"]
    if not isinstance(parsed, dict):
        return ["Expected JSON object at root"]
    missing = [k for k in required_keys if k not in parsed]
    return [f"Missing required JSON key(s): {', '.join(missing)}"] if missing else []


def evaluate_suite(cases: Sequence[PromptCase], suite_name: str = "default") -> SuiteReport:
    results: list[CaseResult] = []
    tot_base = 0
    tot_cand = 0
    tot_cost = 0.0

    for case in cases:
        failures: list[str] = []
        base_tok = estimate_tokens(case.prompt) + estimate_tokens(case.baseline_output)
        cand_tok = estimate_tokens(case.prompt) + estimate_tokens(case.candidate_output)
        delta_pct = ((cand_tok - base_tok) / base_tok * 100.0) if base_tok > 0 else 0.0
        cost = (cand_tok / 1000.0) * case.cost_per_1k_tokens

        sim = cosine_bow_similarity(case.baseline_output, case.candidate_output)
        if sim < case.min_similarity:
            failures.append(f"Semantic drift: similarity {sim:.2f} < {case.min_similarity:.2f}")

        if cand_tok > case.max_tokens:
            failures.append(f"Token budget exceeded: {cand_tok} > {case.max_tokens}")

        failures.extend(validate_json_schema(case.candidate_output, case.required_json_keys))

        low = case.candidate_output.lower()
        for phrase in case.must_contain:
            if phrase.lower() not in low:
                failures.append(f"Missing required phrase: '{phrase}'")
        for banned in case.must_not_contain:
            if banned.lower() in low:
                failures.append(f"Forbidden phrase appeared: '{banned}'")

        tot_base += base_tok
        tot_cand += cand_tok
        tot_cost += cost
        results.append(
            CaseResult(
                case_id=case.case_id,
                passed=(len(failures) == 0),
                similarity=round(sim, 3),
                baseline_tokens=base_tok,
                candidate_tokens=cand_tok,
                token_delta_pct=round(delta_pct, 1),
                candidate_cost_usd=round(cost, 6),
                failures=failures,
            )
        )

    passed_count = sum(1 for r in results if r.passed)
    return SuiteReport(
        suite_name=suite_name,
        total_cases=len(results),
        passed_cases=passed_count,
        failed_cases=len(results) - passed_count,
        total_baseline_tokens=tot_base,
        total_candidate_tokens=tot_cand,
        total_cost_usd=round(tot_cost, 6),
        results=results,
    )
