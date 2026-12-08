#!/usr/bin/env bash
# yes/no vs Y/N single-token formats: public val/test, then procurement emails. Sequential.
set -euo pipefail
cd "$(dirname "$0")/../src"
uv run python run_token_eval.py
uv run python run_token_eval.py --domain
echo ALL DONE
