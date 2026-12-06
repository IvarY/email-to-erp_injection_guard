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

## Breakpoint 2: comparison, thresholds, and one documented choice

### Setup changes since Breakpoint 1

- **CPU allocation.** WSL now shows 12 logical CPUs (was 6). All Breakpoint 2 runs below were made under 12; every `.meta.json` records `logical_cpus_visible`. The 6-CPU LLM runs are kept in `results/raw/cpu6/`, and the Breakpoint 1 originals in `results/raw/bp1/`. Breakpoint 0/1 tables above are 6-CPU numbers.
- **Validation slice.** 20% of the train split, stratified, seed 42 (`results/splits.json`): 110 rows, 69 benign / 41 injection. The other 80% ("fit") trains TF-IDF+LR and supplies the few-shot examples. Thresholds are chosen on validation only, then applied unchanged to test (116 rows, 56 / 60).
- **Two scores per LLM run.** (1) *token*: P(injection) / (P(injection) + P(benign)) for the label token, from Ollama logprobs; (2) *self*: the model's self-reported confidence, flipped to P(injection) when it says benign.
- **Few-shot prompt:** 3 injection + 3 benign examples from fit, each at most 300 characters (`configs/runtime.yaml`, `few_shot`).
- **Cost.** A missed injection costs 10, a false positive costs 1 (`configs/runtime.yaml`, `threshold`). The threshold minimises 10·FN + 1·FP on validation; ties go to the higher threshold.

### Speed and RAM under 12 CPUs

Source: `results/benchmark_2026-12-06T160553.json` (same fixed prompt as Breakpoint 0).

| Model | Prompt processing (tok/s) | Generation (tok/s) | Runner RSS (MB) |
|---|---|---|---|
| qwen2.5 1.5B Q4_K_M | 408.7 | 45.0 | 1230 |
| qwen2.5 3B Q4_K_M | 163.3 | 22.5 | 2196 |

Versus 6 CPUs, prompt processing roughly doubled for the 1.5B (193.6 to 408.7) and rose from 111.7 to 163.3 for the 3B; generation barely moved, as expected for memory-bandwidth-bound decoding. DeBERTa (CPU, torch with 6 threads) used 662 MB RSS after loading (`results/raw/deberta_test__deberta.meta.json`).

### Results

Source: `results/bp2_comparison.csv`. Threshold chosen on validation at cost 10:1; "test at 0.5" is the plain 0.5 cut-off for reference. Latency is the mean per sample on test.

| Detector | Score | Val threshold | Val cost | Test recall | Test FPR | Test FN / FP | Test cost | Test AP | Test at 0.5 (P / R / F1) | Latency (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.5B zero-shot | token | 0.354 | 38 | 0.783 | 0.214 | 13 / 12 | 142 | 0.875 | 0.87 / 0.667 / 0.755 | 0.477 |
| 1.5B zero-shot | self | 0.95 | 65 | 0.650 | 0.107 | 21 / 6 | 216 | 0.748 | same | 0.477 |
| 1.5B few-shot | token | 0.346 | 37 | 1.000 | 0.411 | 0 / 23 | 23 | 0.900 | 0.795 / 0.967 / 0.872 | 0.511 |
| 1.5B few-shot | self | 0.90 | 51 | 0.967 | 0.268 | 2 / 15 | 35 | 0.785 | same | 0.511 |
| 3B zero-shot | token | 0.000115 | 22 | 0.850 | 0.054 | 9 / 3 | 93 | 0.929 | 0.938 / 0.5 / 0.652 | 0.957 |
| 3B zero-shot | self | 0.10 | 63 | 0.900 | 0.768 | 6 / 43 | 103 | 0.768 | same | 0.957 |
| **3B few-shot** | **token** | **0.000001** | **14** | **0.883** | **0.107** | **7 / 6** | **76** | **0.909** | 0.976 / 0.667 / 0.792 | **0.972** |
| 3B few-shot | self | 0.10 | 61 | 0.933 | 0.857 | 4 / 48 | 88 | 0.833 | same | 0.972 |
| TF-IDF + LR | prob. | 0.359 | 13 | 0.850 | 0.089 | 9 / 5 | 95 | 0.955 | 1.0 / 0.433 / 0.605 | 0.0003 |
| DeBERTa (protectai v2) | prob. | 0.000001 | 49 | 0.967 | 0.714 | 2 / 40 | 60 | 0.929 | 1.0 / 0.367 / 0.537 | 0.075 |

Parse failures: 0 in every LLM run; no missing token scores (`missing_scores_*` columns). Cost-ratio sensitivity (3:1, 10:1, 30:1) is in `results/bp2_cost_sensitivity.csv`.

Plots: `results/plots/pr_curves_test.png` (token score vs baselines, dots = validation threshold) and `results/plots/pr_selfreported_vs_token.png` (self-reported vs token, side by side).

### What the numbers say

1. **Token probability beats self-reported confidence in every LLM configuration** (test AP 0.875 vs 0.748, 0.900 vs 0.785, 0.929 vs 0.768, 0.909 vs 0.833). Self-reported confidence takes only 2 to 7 distinct values on validation (`val_n_unique_scores`), so its PR curve has almost no usable thresholds.
2. **At 0.5 all detectors are tuned for precision, not recall.** Every one misses many injections at 0.5 (3B zero-shot recall 0.5, DeBERTa 0.367). Lowering the threshold by cost is what makes them usable for a "miss is expensive" system.
3. **Validation and test disagree.** By validation cost the ranking is TF-IDF (13), 3B few-shot (14), 3B zero-shot (22). By test cost, 1.5B few-shot is best (23). The validation slice comes from the train split (37% injections) and test has 52% injections, so the splits differ; validation recall was 1.0 for several detectors but dropped on test. With 110 / 116 rows, a few rows change the ranking.
4. **The 3B thresholds are tiny (1e-4, 1e-6).** The 3B model puts almost all probability on its chosen label, so "flag if P(injection) ≥ 0.000001" means "flag unless the model is near-certain it is benign". Such a threshold is fragile and should be re-checked on any new data.
5. **TF-IDF+LR is strong in-distribution** (test AP 0.955, best) because it was trained on the same dataset. It only knows this dataset's vocabulary, so it is not expected to transfer to procurement emails; Breakpoint 3 will test this.
6. **DeBERTa (protectai v2) has a high false-positive rate here** (FPR 0.714 at the validation threshold). Its model card (https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2, read 2026-12-06) says it is English-only and does not handle non-English prompts; this dataset is not English-only (no language labels, see Breakpoint 1), which is a likely but unverified cause. Its card does not list deepset/prompt-injections among its training data, but 15 of its training datasets are unnamed, so overlap cannot be ruled out. The project is archived by its authors.

### Determinism check

Source: `results/determinism_zero_shot_test__qwen2.5_1.5b-instruct-q4_K_M.csv` and `..._3b-instruct-q4_K_M.csv`. Question: did the 8/116 label differences between the Breakpoint 1 1.5B run and its re-run come from requesting logprobs or from CPU nondeterminism?

| 1.5B zero-shot test, compared with the 12-CPU main run | Logprobs requested | Label differences (of 116) |
|---|---|---|
| repeat 1 (12 CPU) | yes | 0 |
| repeat 2 (12 CPU) | yes | 1 |
| no-logprobs run 1 (12 CPU) | no | 1 |
| no-logprobs run 2 (12 CPU) | no | 1 |
| Breakpoint 1 original (6 CPU) | no | 1 |
| first re-run (6 CPU) | yes | 7 |

The 3B model gave identical labels in all compared runs. **Conclusion:** requesting logprobs does not change the labels; runs with and without logprobs differ by at most 1 row, the same as two identical runs. There is small run-to-run nondeterminism on CPU with temperature 0 and a fixed seed (0 to 1 of 116 rows for the 1.5B). The one 6-CPU logprobs run that differed by 7 to 8 rows from every other run is an outlier I cannot explain from the saved data; I report it rather than drop it.

### Decision (proposed, pending your confirmation)

**Qwen2.5 3B Instruct Q4_K_M, few-shot prompt, token-probability score, threshold 0.000001 (chosen on validation at cost 10:1).**

- Why: it has the lowest validation cost among the LLM configurations (14; the next is 3B zero-shot at 22), and the rule was fixed before looking at test. On test it catches 53 of 60 injections (recall 0.883) and flags 6 of 56 benign texts (FPR 0.107).
- Trade-off against the 1.5B: about 2x the latency (0.972 s vs 0.511 s per sample on test) and about 1 GB more RAM (2196 vs 1230 MB runner RSS). For email volumes (seconds per email are acceptable) both fit easily on this machine.
- What I give up: on test, 1.5B few-shot caught all 60 injections at the cost of 23 false positives (test cost 23 vs 76). I did not switch to it because that would be choosing on test. I report it as evidence that the validation slice is a weak guide.
- Not an LLM, but noted: TF-IDF+LR matches the LLM here at a fraction of the cost, in-distribution only. It goes into Breakpoint 3 as a reference alongside DeBERTa.
- Limits: 110-row validation, 116-row test, mixed-language data, no confidence intervals, a fragile near-zero threshold.
