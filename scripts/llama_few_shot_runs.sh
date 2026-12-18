#!/usr/bin/env bash
# Follow-up: Llama 3.1 8B, few-shot yes/no only (few-shot passed the viability check,
# zero-shot did not; I chose to run few-shot).
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M=llama3.1:8b-instruct-q4_K_M
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --splits test
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --domain
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --evasion
echo ALL DONE
