#!/usr/bin/env bash
# Follow-up, stage 3: the parts of stage 1/2 that did not run (stage 1 stopped at
# the Q4 probe's digest check, which compared the wrong hash; fixed in probe.py).
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M7=qwen2.5:7b-instruct-q4_K_M
uv run python probe.py probe_3b_q4
uv run python probe.py probe_7b_q4
for split in val test; do
  uv run python run_eval.py --split $split --models $M7
  uv run python run_eval.py --split $split --few-shot --models $M7
done
uv run python run_domain.py --llms 7B
uv run python run_evasion.py --llm $M7
echo STAGE3 DONE
