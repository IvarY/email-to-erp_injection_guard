# Local LLM prompt-injection detector

Evaluates small open-weight LLMs running locally (Ollama, CPU only) as prompt-injection detectors, against simple baselines, and then on synthetic procurement emails. Status: Breakpoint 1 (zero-shot evaluation on deepset/prompt-injections). Results are in [RESULTS.md](RESULTS.md).

## Setup (WSL2 Ubuntu)

```bash
# 1. Ollama (needs sudo once)
# Installs the pinned version; the scripts refuse to run on any other version.
sudo apt-get install -y zstd && curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.21 sh
ollama --version   # expect 0.40.21

# 2. Models (tags pinned in configs/runtime.yaml)
ollama pull qwen2.5:0.5b-instruct-q4_K_M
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

Every run records the Ollama version, model digests, CPU count and settings, and fails if the Ollama server version or a local model digest differs from the one pinned in `configs/runtime.yaml`. For full isolation the runtime could also be run as the pinned `ollama/ollama` Docker image; this project does not do that. Decoding uses temperature 0 and a fixed seed; splits, few-shot examples, transforms and training use fixed seeds.

What this guarantees, precisely:
- **Every reported number is reproducible from saved files.** All per-sample outputs are in `results/raw/` (no input text), and `src/analyze.py`, `src/analyze_domain.py` and `src/analyze_evasion.py` rebuild every table without calling a model.
- **Re-running the models is close to, but not always bit-identical with, the saved run.** TF-IDF and DeBERTa re-runs gave identical scores, and the 3B gave identical labels in every repeat. The 1.5B differed on 0 to 1 of 116 labels between repeats (and one older 6-CPU run differed on 7 to 8), because multithreaded floating-point arithmetic on CPU is not exactly repeatable even at temperature 0 (`results/determinism_*.csv`, RESULTS.md "Determinism check"). Results may also shift with a different Ollama version, CPU or thread count.
