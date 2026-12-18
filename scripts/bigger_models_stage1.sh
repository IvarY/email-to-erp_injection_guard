#!/usr/bin/env bash
# Follow-up, stage 1: Qwen2.5 7B Q4 prompted (yes/no, then JSON) and Q4 probes (3B, 7B).
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M7=qwen2.5:7b-instruct-q4_K_M
uv run python run_token_eval.py --models $M7 --formats yesno
uv run python run_token_eval.py --models $M7 --formats yesno --domain
uv run python run_token_eval.py --models $M7 --formats yesno --evasion
uv run python probe.py probe_3b_q4
uv run python probe.py probe_7b_q4
for split in val test; do
  uv run python run_eval.py --split $split --models $M7
  uv run python run_eval.py --split $split --few-shot --models $M7
done
uv run python run_domain.py --llms 7B
echo STAGE1 DONE
