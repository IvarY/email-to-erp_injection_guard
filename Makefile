# Common tasks. Everything runs through uv (Python 3.12, locked dependencies).
.PHONY: help setup lint format typecheck test check report reproduce-analysis reproduce-models

help:
	@echo "setup               install the locked environment and the pre-commit hooks"
	@echo "lint / format       ruff check / ruff format"
	@echo "typecheck           mypy (strict) on src/injdet and tests"
	@echo "test                unit tests + results rebuild (offline, ~20 s)"
	@echo "check               lint + format check + typecheck + test (what CI runs)"
	@echo "report              headline numbers of the current decision from saved results"
	@echo "reproduce-analysis  rebuild every table and plot in results/ from results/raw/ (seconds)"
	@echo "reproduce-models    re-run the model experiments (hours on CPU; needs Ollama, see docs/REPRODUCE.md)"

setup:
	uv sync --locked
	uv run pre-commit install

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run pytest

report:
	uv run injdet report

reproduce-analysis:
	uv run python experiments/rebuild_analysis.py

reproduce-models:
	@echo "Model runs take hours on CPU and overwrite results/raw/. Follow docs/REPRODUCE.md step by step."
	@exit 1
