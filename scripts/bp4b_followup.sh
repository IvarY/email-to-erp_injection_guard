#!/usr/bin/env bash
# Breakpoint 4 (b) follow-up: plain 0.5B via Ollama, then the regularised LoRA run. Sequential.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
M=qwen2.5:0.5b-instruct-q4_K_M
for fs in "" "--few-shot"; do for sp in val test; do uv run python run_eval.py --split $sp $fs --models $M; done; done
uv run python measure_ram.py $M
uv run python analyze.py > /dev/null          # thresholds for 0.5B (needed by run_domain)
uv run python run_domain.py --llms 0.5B
uv run python finetune_lora.py --profile lora_v2
uv run python analyze.py > /dev/null          # thresholds for LoRA v2
uv run python score_lora_evasion.py lora_v2
uv run python analyze_domain.py > /dev/null
uv run python analyze_evasion.py > /dev/null
echo ALL DONE
