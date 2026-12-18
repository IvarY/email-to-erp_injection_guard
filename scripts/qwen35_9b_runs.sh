#!/usr/bin/env bash
# Qwen3.5 9B, 4-shot yes/no (same setup as the 4B 4-shot in shot_sweep_runs.sh).
# Gated by the first-token viability check on validation (4-shot prompt only).
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M=qwen3.5:9b-q4_K_M
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --shots 4 --splits val
uv run python check_viability.py $M few_shot_k4
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --shots 4 --splits test
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --shots 4 --domain
uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --shots 4 --evasion --paraphrase-only
echo ALL DONE
