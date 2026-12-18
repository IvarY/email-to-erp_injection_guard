#!/usr/bin/env bash
# Breakpoint 2 LLM runs + determinism check. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
for fs in "" "--few-shot"; do for sp in val test; do uv run python run_eval.py --split $sp $fs; done; done
# Determinism check (1.5B, zero-shot, test): two more runs with logprobs, two without.
M=qwen2.5:1.5b-instruct-q4_K_M
uv run python run_eval.py --split test --models $M --tag _repeat1
uv run python run_eval.py --split test --models $M --tag _repeat2
uv run python run_eval.py --split test --models $M --no-logprobs --tag _nologprobs1
uv run python run_eval.py --split test --models $M --no-logprobs --tag _nologprobs2
