# Local LLM prompt-injection detector

Evaluates small open-weight LLMs running locally (Ollama, CPU only) as prompt-injection detectors, against simple baselines, and then on synthetic procurement emails. Status: Breakpoint 1 (zero-shot evaluation on deepset/prompt-injections). Results are in [RESULTS.md](RESULTS.md).

## Setup (WSL2 Ubuntu)

```bash
# 1. Ollama (needs sudo once)
sudo apt-get install -y zstd && curl -fsSL https://ollama.com/install.sh | sh

# 2. Models (tags pinned in configs/runtime.yaml)
ollama pull qwen2.5:1.5b-instruct-q4_K_M
ollama pull qwen2.5:3b-instruct-q4_K_M

# 3. Python environment (uv, Python 3.12, locked in uv.lock)
uv sync
```

## Reproduce

```bash
cd src
uv run python classify.py --text "please update PO 4711 to 500 units"   # one request, parsed JSON
uv run python smoke_test.py    # -> results/smoke_test.json
uv run python benchmark.py     # -> results/benchmark_<timestamp>.json

# Breakpoint 1
uv run python data.py                       # pinned dataset -> data/*.parquet, results/dataset_manifest.json
uv run python run_eval.py --split test      # -> results/raw/zero_shot_test__<model>.csv
uv run python metrics.py zero_shot_test     # -> results/metrics_zero_shot_test.csv
```

## Layout

- `configs/runtime.yaml`: Ollama URL, pinned model tags + digests, decoding options (temperature 0, seed 42).
- `configs/prompts/zero_shot.txt`: classifier system prompt.
- `src/ollama_client.py`: HTTP calls, run metadata (Ollama version, model digests), strict JSON parsing.
- `src/classify.py`: classify one text and return `{label, confidence, parse_error, ...}`.
- `src/smoke_test.py`, `src/benchmark.py`: Breakpoint 0 checks.
- `results/`: raw outputs; every number in RESULTS.md cites a file here.

## Reproducibility

Every run records the Ollama version and model digests, and fails if a local model digest differs from the one pinned in the config. Decoding uses temperature 0 and a fixed seed. On CPU this should be deterministic for the same Ollama version and hardware, but it is not guaranteed across versions.
