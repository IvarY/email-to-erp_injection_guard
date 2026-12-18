#!/usr/bin/env bash
# Follow-up: shot-count sweep for the chosen Qwen3.5 4B yes/no (2 and 4 shots;
# 0 and 6 already exist). Examples = first N of the static 6 (balanced, same order).
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M=qwen3.5:4b-q4_K_M
for K in 2 4; do
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --shots $K
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --shots $K --domain
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --shots $K --evasion --paraphrase-only
done
echo ALL DONE
