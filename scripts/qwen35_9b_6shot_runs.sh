#!/usr/bin/env bash
# Qwen3.5 9B, 6-shot yes/no (same prompt as the current decision), gated by the first-token check.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M=qwen3.5:9b-q4_K_M
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --splits val
uv run python check_viability.py $M few_shot
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --splits test
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --domain
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --evasion --paraphrase-only
echo ALL DONE
