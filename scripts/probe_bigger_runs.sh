#!/usr/bin/env bash
# Follow-up: head-only probe on frozen 1.5B (fp32) and 3B (bf16) features.
# Run after scripts/yesno_followup_runs.sh (one heavy job at a time).
set -euo pipefail
cd "$(dirname "$0")/../experiments"
uv run python probe.py probe_1.5b
uv run python probe.py probe_3b
echo ALL DONE
