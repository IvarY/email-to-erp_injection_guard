#!/usr/bin/env bash
# Follow-up with the single-token yes/no answer format (2026-12-08).
# Order: Ollama runs first, then the torch runs (never both at once).
set -euo pipefail
cd "$(dirname "$0")/../experiments"
FP16=qwen2.5:0.5b-instruct-fp16
# 1. unquantized 0.5B, yes/no: val/test, procurement emails
uv run python run_token_eval.py --models $FP16 --formats yesno
uv run python run_token_eval.py --models $FP16 --formats yesno --domain
# 2. evasion variants, yes/no, every prompted model (Q4 0.5B/1.5B/3B + fp16 0.5B)
uv run python run_token_eval.py --formats yesno --evasion
# 3. head-only probe on frozen 0.5B features
uv run python probe.py
# 4. LP-FT: head from the probe, then LoRA (rank 4, regularised, early stopping)
uv run python finetune_lora.py --profile lora_lpft
uv run python score_lora_evasion.py lora_lpft
echo ALL DONE
