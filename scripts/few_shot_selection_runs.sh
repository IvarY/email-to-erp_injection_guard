#!/usr/bin/env bash
# Few-shot selection by rule (further research B and C), Qwen3.5 4B 6-shot yes/no.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M=qwen3.5:4b-q4_K_M
# zero-shot scores on the training texts (needed by C)
[ -f ../results/raw/tok_yesno_zero_shot_fit__qwen3.5_4b-q4_K_M.csv ] || \
  uv run python run_token_eval.py --models $M --formats yesno --prompts zero_shot --splits fit
uv run python select_few_shot.py > /dev/null
for SET in cluster hard_extreme hard_mid; do
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --fs-set $SET
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --fs-set $SET --domain
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --fs-set $SET --evasion --paraphrase-only
done
echo ALL DONE
