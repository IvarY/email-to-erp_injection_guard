# Reproducing every run

This is the full sequence that produced `results/`. The model runs take hours on a CPU and
overwrite files in `results/raw/`; the analysis steps only read saved outputs and take seconds.
To check the analysis without re-running any model: `make reproduce-analysis`
(or `uv run python experiments/rebuild_analysis.py`); `uv run pytest` checks that it reproduces
the committed tables byte for byte.

## 1. Setup (WSL2 Ubuntu, CPU)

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

## 2. Model runs and analysis

All commands run from `experiments/` with `uv run python ...`. Model runs take hours on CPU; the analysis steps only read saved outputs and take seconds.

```bash
cd experiments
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

## 3. What is not bit-identical

Re-running a model is close to, but not always bit-identical with, the saved run, even at
temperature 0 with a fixed seed on the same machine; see "Reproducibility" in the README
and `results/repeatability_qwen3.5_4b*.csv`.

Three summary tables were made before later runs were added to `results/raw/` and are kept as
they were, because RESULTS.md cites them: `results/schema_check.csv`, `results/off_format_signal.csv`
and `results/off_format_or_rule.csv`. Rebuilding them today adds rows for the later runs and
changes none of the existing rows (`tests/test_results_rebuild.py` checks exactly that).
`results/metrics_zero_shot_test.csv` is the Breakpoint 1 snapshot and is not rebuilt.
