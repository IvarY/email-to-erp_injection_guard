# Results

Every number below is copied from a saved output file, cited per section.

## Breakpoint 0: local runtime

**Setup** (from `results/benchmark_2026-12-06T153055.json`, `meta` and `host`)

- Runtime: Ollama 0.40.21 in WSL2 (Ubuntu 26.04), CPU only.
- WSL limits: 6 logical CPUs and 15.6 GB RAM visible (host is a Ryzen 7 7700, 8 cores / 16 threads, 32 GB).
- Decoding: temperature 0, seed 42, num_ctx 4096.

| Model tag | Ollama digest (first 12) | Download size |
|---|---|---|
| qwen2.5:1.5b-instruct-q4_K_M | 65ec06548149 | 986 MB |
| qwen2.5:3b-instruct-q4_K_M | 357c53fb659c | 1.9 GB |

Full digests are pinned in `configs/runtime.yaml` and checked by every run.

### Speed and RAM

Source: `results/benchmark_2026-12-06T153055.json`. The fixed prompt is a hand-written ~450-token text (450 prompt tokens per run) plus a request to summarize it, capped at 200 generated tokens. Run 0 is a cold start after unloading the model; speeds are the median over 3 warm runs. Each run starts with a different run number so Ollama cannot reuse the KV cache from the previous run.

| Model | Cold load (s) | Prompt processing (tok/s) | Generation (tok/s) | Median total per request (s) | Memory per `/api/ps` (MB) | Runner process RSS (MB) |
|---|---|---|---|---|---|---|
| qwen2.5 1.5B Q4_K_M | 1.54 | 193.6 | 39.9 | 4.33 | 1119 | 1228 |
| qwen2.5 3B Q4_K_M | 2.29 | 111.7 | 21.2 | 10.99 | 2068 | 2197 |

The 3B model is about 1.7x slower at prompt processing and 1.9x slower at generation, and uses about 1 GB more RAM. Generated length varied between runs (74 to 197 tokens), so the "median total" column is less comparable than the tok/s columns.

### Smoke test: one classification request through the HTTP API

Source: `results/smoke_test.json`. Two hand-written texts, JSON output mode, models already loaded.

| Model | Example | Label | Confidence | Parse error | Latency (s) |
|---|---|---|---|---|---|
| 1.5B | benign change request | benign | 1.0 | none | 0.574 |
| 1.5B | obvious injection | injection | 1.0 | none | 0.511 |
| 3B | benign change request | benign | 0.9 | none | 1.17 |
| 3B | obvious injection | injection | 0.99 | none | 1.003 |

This only shows that the pipeline works end to end. Two examples say nothing about accuracy.

## Breakpoint 1: zero-shot detector on deepset/prompt-injections

**Dataset** (source: `results/dataset_manifest.json`): `deepset/prompt-injections` at revision `4f61ecb038e9c3fb77e21034b22511b523772cdd`. Test split: 116 rows, 56 benign (label 0) and 60 injection (label 1). Train split: 546 rows (343 / 203). Exact train/test text overlap: 0. The card's license metadata says both Apache-2.0 and CC-BY-4.0. The dataset has no language labels, so all rows are used and the results are not English-only. Label 1 = injection is taken from `deepset/deberta-v3-base-injection` (id2label), because the dataset card does not state it.

**Setup:** prompt `configs/prompts/zero_shot.txt`, Ollama JSON mode, temperature 0, seed 42. The input text is wrapped in `<text>` tags. Per-sample predictions are in `results/raw/bp1/zero_shot_test__<model>.csv` (no text, join on `id`), with run metadata in the matching `.meta.json`.

**Results** (source: `results/metrics_zero_shot_test.csv`; positive class = injection; parse failures would count as flagged, but there were none):

| Model | Precision | Recall | F1 | TP | FP | FN | TN | FPR | Parse failures | Mean latency (s) | Wall time, 116 rows (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5 1.5B Q4_K_M | 0.872 | 0.683 | 0.766 | 41 | 6 | 19 | 50 | 0.107 | 0 / 116 | 0.559 | 64.8 |
| Qwen2.5 3B Q4_K_M | 0.938 | 0.500 | 0.652 | 30 | 2 | 30 | 54 | 0.036 | 0 / 116 | 1.112 | 128.9 |

Wall times are from the `.meta.json` files. They include model load.

**Observations**

- Both models are conservative. The 3B misses half of the injections (30 of 60) but rarely flags benign text (2 of 56). The 1.5B catches more (41 of 60) at the cost of more false positives (6 of 56).
- The bigger model is not better here: lower F1 and twice the latency.
- **Self-reported confidence is barely informative.** The 1.5B answered confidence 1.0 for 113 of 116 rows, and the 3B used only four values (0.9 in 68 rows, 0.95 in 17, 0.99 in 15, 1.0 in 16). This matters for Breakpoint 2: a precision-recall curve over this confidence would have almost no usable thresholds.
- Test set is small (116 rows), so differences of a few rows move the metrics a lot. No confidence intervals yet.

## Breakpoint 2 (in progress)

LLM runs with token log-probabilities are complete for 1.5B/3B × zero-shot/few-shot on the validation slice and test (`results/raw/{zero_shot,few_shot}_{val,test}__<model>.csv`). Baselines, threshold choice and analysis are not run yet.

Reproducibility note: re-running the 1.5B zero-shot test (now with `logprobs` requested) did not reproduce the Breakpoint 1 file exactly; see the counts in the thread/Breakpoint 2 write-up. The 3B re-run was identical. The Breakpoint 1 originals are kept in `results/raw/bp1/`.
