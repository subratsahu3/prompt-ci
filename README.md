# Prompt CI

**Live Interactive Website (24/7):** [https://subratsahu3.github.io/prompt-ci/](https://subratsahu3.github.io/prompt-ci/)

Deterministic LLM pipeline regression, JSON-schema invariant, and token-cost diff framework for CI.

## Features
- **Semantic Drift Assertions:** Measures cosine bag-of-words similarity between baseline and candidate LLM outputs.
- **JSON Schema & Policy Invariants:** Enforces required JSON keys, `must_contain`, and `must_not_contain` guardrails.
- **Token & Cost Budgets:** Estimates token deltas (`%`) and USD spend per case, failing CI (`--strict`, exit code `2`) on regressions.

## Quick Start

```bash
pip install -e .
prompt-ci demo
prompt-ci run suite.json --strict
```

## Run Tests

```bash
python -m pytest -v
```

## Author
Subrat Sahu ([@subratsahu3](https://github.com/subratsahu3)) — `subratsahu195@gmail.com`
