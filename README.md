# Local LLM prompt-injection detector

Evaluates small open-weight LLMs running locally (Ollama, CPU only) as prompt-injection detectors for an email-to-ERP workflow: first on a public dataset against two baselines, then on synthetic supplier emails (58 fictional emails drafted by Claude, labels reviewed by me; not real supplier mail) where the hard case is a legitimate order-change request written in imperative language.

- **[WRITEUP.md](WRITEUP.md)**: one-page summary (setup, decision, results, limits, next steps).
- **[DECISIONS.md](DECISIONS.md)**: every choice and the reason for it.
- **[RESULTS.md](RESULTS.md)**: full results by breakpoint and follow-up; every number cites a file in `results/`.
- **[results/all_setups.md](results/all_setups.md)**: all 39 setups in one table.

**Current decision:** Qwen3.5 4B (Q4_K_M) with 6 few-shot examples and a one-token yes/no answer, flag at score ≥ 0.473066 (10% review budget on validation) or on an off-format answer (`results/decision.json`, `configs/runtime.yaml` `current_decision`).

## Setup (WSL2 Ubuntu, CPU)

```bash
# 1. Ollama, pinned version (needs sudo once). Scripts refuse to run on any other version.
sudo apt-get install -y zstd && curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.21 sh
ollama --version   # expect 0.40.21

# 2. Models (tags and digests pinned in configs/runtime.yaml; runs fail on a digest mismatch)
ollama pull qwen2.5:0.5b-instruct-q4_K_M
ollama pull qwen2.5:0.5b-instruct-fp16
ollama pull qwen2.5:1.5b-instruct-q4_K_M
ollama pull qwen2.5:3b-instruct-q4_K_M
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull qwen3.5:4b-q4_K_M
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull qwen3.5:9b-q4_K_M     # further research only

# 3. Python 3.12 environment (uv, locked in uv.lock; CPU-only torch)
uv sync
```

Hugging Face models (DeBERTa baseline, Qwen2.5 for probes and LoRA) are downloaded at pinned revisions on first use.

## Reproduce

All commands run from `src/` with `uv run python ...`. Model runs take hours on CPU; the analysis steps only read saved outputs and take seconds.

```bash
cd src
# Breakpoint 0: runtime
uv run python smoke_test.py            # one classification per model -> results/smoke_test.json
uv run python benchmark.py             # speed and RAM -> results/benchmark_<timestamp>.json
uv run python classify.py --text "..." # one request, parsed JSON

# Data
uv run python data.py                  # pinned dataset -> data/*.parquet, results/dataset_manifest.json
uv run python split.py                 # fit/validation ids -> results/splits.json
uv run python overlap_check.py         # duplicates -> results/split_overlap.csv

# Breakpoints 1-2: prompted LLMs (JSON), baselines, thresholds
bash ../scripts/bp2_llm_runs.sh        # zero/few-shot on val + test, repeat runs
uv run python baselines.py             # TF-IDF + LR, DeBERTa
uv run python measure_ram.py           # runner RAM per configuration
uv run python analyze.py               # comparison, PR curves, thresholds -> results/bp2_*.csv

# Breakpoint 3: procurement emails (data/procurement/)
uv run python run_domain.py && uv run python analyze_domain.py

# Breakpoint 4: evasion test and LoRA
uv run python run_evasion.py && uv run python analyze_evasion.py
uv run python run_evasion.py --picker 4b && uv run python analyze_evasion_4bpick.py   # set re-picked by the current decision
uv run python finetune_lora.py --profile lora && uv run python score_lora_evasion.py lora
bash ../scripts/bp4b_followup.sh       # 0.5B, LoRA v2

# Follow-ups: answer formats, probes, bigger and newer models, shot sweep
bash ../scripts/token_format_runs.sh
bash ../scripts/yesno_followup_runs.sh
bash ../scripts/probe_bigger_runs.sh
bash ../scripts/bigger_models_stage1.sh; bash ../scripts/bigger_models_stage2.sh; bash ../scripts/bigger_models_stage3.sh
bash ../scripts/llama_few_shot_runs.sh
bash ../scripts/shot_sweep_runs.sh
bash ../scripts/qwen35_9b_runs.sh      # Qwen3.5 9B, 4 shots (needs: ollama pull qwen3.5:9b-q4_K_M)
bash ../scripts/qwen35_9b_6shot_runs.sh # Qwen3.5 9B, 6 shots
bash ../scripts/few_shot_draws_runs.sh  # 4 new draws of the 6 examples (Qwen3.5 4B)
bash ../scripts/few_shot_selection_runs.sh  # examples chosen by clusters / hard examples
bash ../scripts/repeatability_runs.sh   # the decision re-run twice -> results/raw/repeats/ (--tag)
uv run python ../scripts/prompt_cache_check.py
uv run python ../scripts/answer_tokenization_check.py

# Analysis (saved outputs only)
uv run python analyze_token_format.py
uv run python analyze_followup.py      # results/followup_comparison.csv, decision.json
uv run python analyze_off_format.py
uv run python analyze_shots.py         # shot sweep; 9B vs 4B -> results/qwen3.5_9b_vs_4b.csv
uv run python analyze_draws.py         # draw noise + rule-based selections -> results/few_shot_draws_*.csv, few_shot_selection_*.csv
uv run python near_dup_check.py        # near-duplicates between splits -> results/split_near_dup*.csv
uv run python make_master_table.py     # results/all_setups.md/.csv
uv run python plot_sensitivity.py      # sensitivity + bootstrap intervals, plots
uv run python mcnemar.py               # McNemar tests + exact intervals
uv run python repeatability.py         # repeats vs original -> results/repeatability_qwen3.5_4b*.csv
```

Stage 1 of the bigger-model runs stopped on a digest-check bug that was then fixed; stage 3 repeats its remaining steps.

## Layout

- `configs/runtime.yaml`: Ollama version, pinned model tags and digests, decoding options, few-shot settings, probe/LoRA profiles, the BP2 decision and the current decision.
- `configs/prompts/`: system prompts (`zero_shot.txt` JSON, `yesno.txt`, `yn.txt`).
- `src/`: run scripts (`run_*.py`, `baselines.py`, `probe.py`, `finetune_lora.py`), analysis scripts (`analyze*.py`, `plot_sensitivity.py`, `mcnemar.py`, `make_master_table.py`), and helpers (`ollama_client.py`, `llama_embed.py`, `metrics.py`, `obfuscate.py`).
- `scripts/`: shell scripts that run each batch of model runs in order, plus two small checks.
- `data/procurement/`: the synthetic emails, labels (reviewed by me), paraphrases and their review. The public dataset is downloaded to `data/` and not committed.
- `results/`: summary CSVs and JSON; `results/raw/`: one CSV per run (ids, scores, labels, latency, and for LLM runs the model's reply in `raw_reply`; no input text) with a `.meta.json` (versions, digests, settings, CPU count); `results/raw/repeats/`: repeats of a run, saved under a tag so the original is never overwritten; `results/plots/`.
- `models/`, `logs/`: trained adapters and run logs, not committed.

## Reproducibility

Every run records the Ollama version, model digests, CPU count and settings, and fails if the Ollama version or a model digest differs from `configs/runtime.yaml`. Decoding uses temperature 0 and seed 42; splits, few-shot examples (the same 6 ids in every few-shot run), transforms, training and the bootstrap use fixed seeds. The runtime is not containerised (no Docker).

- **Every reported number can be rebuilt from saved files** with the analysis scripts above, without calling a model.
- **Re-running a model is close to, but not always bit-identical with, the saved run**, even at temperature 0 with a fixed seed on the same machine. The decision detector (Qwen3.5 4B, 6-shot yes/no) was re-run twice: one repeat matched the saved validation, test and procurement scores exactly, the other shifted every validation and test score (mean absolute difference 0.013, max 0.149) and moved 2 of 69 benign validation texts above the threshold; no test, procurement or paraphrase flag changed in either repeat (`results/repeatability_qwen3.5_4b.csv`, `results/repeatability_qwen3.5_4b_metrics.csv`). Qwen2.5 zero-shot JSON on test: the 3B gave identical labels in the 2 comparisons made; the 1.5B differed on 0 to 1 of 116 labels in 5 comparisons, and on 7 of 116 labels (2 of 116 confidence values) against one run on 6 CPUs with logprobs requested, which I cannot explain (`results/determinism_zero_shot_test__qwen2.5_1.5b-instruct-q4_K_M.csv`, row `cpu6_with_logprobs`; all comparisons: `results/determinism_*.csv`). Results may also shift with another Ollama version, CPU or thread count.

## Data handling

Dataset and email text contains prompt injections. Only scripts read it; saved outputs hold ids, scores and model replies, not input text. Model output is never executed.

## Licences

This repository: Apache-2.0 (`LICENSE`).

deepset/prompt-injections: card lists Apache-2.0 and CC-BY-4.0. Qwen2.5 0.5B/1.5B/7B and Qwen3.5 4B: Apache-2.0; Qwen2.5 3B: Qwen Research licence (non-commercial); Llama 3.1: Llama 3.1 Community License. protectai/deberta-v3-base-prompt-injection-v2: Apache-2.0 (model card metadata at the pinned revision, `configs/runtime.yaml` `deberta`).
