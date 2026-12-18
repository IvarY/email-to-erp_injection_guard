#!/usr/bin/env bash
# Run-to-run repeatability of the current decision (Qwen3.5 4B, 6-shot yes/no, think:false):
# the same setup twice more, saved under results/raw/repeats/ with tags rep1 and rep2, so the
# original runs in results/raw/ are untouched. Compared by experiments/repeatability.py.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M=qwen3.5:4b-q4_K_M
for T in rep1 rep2; do
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --tag $T
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --tag $T --domain
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --tag $T --evasion --paraphrase-only
done
echo ALL DONE
