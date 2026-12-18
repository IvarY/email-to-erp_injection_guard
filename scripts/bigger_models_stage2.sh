#!/usr/bin/env bash
# Follow-up, stage 2 (after stage 1): Llama 3.1 8B and Qwen3.5 4B, yes/no only,
# each only if it passes the first-token viability check on validation;
# then 7B few-shot JSON on the evasion set.
set -uo pipefail
cd "$(dirname "$0")/../experiments"
for M in llama3.1:8b-instruct-q4_K_M qwen3.5:4b-q4_K_M; do
  uv run python run_token_eval.py --models $M --formats yesno --splits val || continue
  if uv run python check_viability.py $M; then
    uv run python run_token_eval.py --models $M --formats yesno --splits test
    uv run python run_token_eval.py --models $M --formats yesno --domain
    uv run python run_token_eval.py --models $M --formats yesno --evasion
  else
    echo "SKIPPED $M: failed viability check"
  fi
done
uv run python run_evasion.py --llm qwen2.5:7b-instruct-q4_K_M
echo STAGE2 DONE
