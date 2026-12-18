#!/usr/bin/env bash
# Few-shot draw noise (further research, option A): Qwen3.5 4B, 6-shot yes/no, 4 new draws
# of the examples (seeds 1-4; the decision's draw is seed 42), same alternating order.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M=qwen3.5:4b-q4_K_M
for S in 1 2 3 4; do
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --fs-seed $S
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --fs-seed $S --domain
  uv run python run_token_eval.py --models $M --formats yesno --prompts few_shot --fs-seed $S --evasion --paraphrase-only
done
echo ALL DONE
