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
- **Validation slice.** 20% of the train split, stratified, seed 42 (`results/splits.json`): 110 rows, 69 benign / 41 injection. The other 80% ("fit") trains TF-IDF+LR and supplies the few-shot examples. Every threshold is chosen on validation only, then applied unchanged to test (116 rows, 56 / 60).
- **Score.** For the LLMs the primary score is the **token probability**: P(injection) / (P(injection) + P(benign)) for the label token, from Ollama logprobs. The model's **self-reported confidence** (flipped to P(injection) when it says benign) is kept only as a reference. The baselines output a class probability.
- **Few-shot prompt:** 3 injection + 3 benign examples from fit, each at most 300 characters (`configs/runtime.yaml`, `few_shot`).

### Compute cost (12 logical CPUs, test split, one request at a time)

Source: `results/bp2_compute.csv`. Latency is measured per sample by the client. Load time for the LLMs is the cold load from `results/benchmark_2026-12-06T160553.json`; for TF-IDF it is training time on fit, for DeBERTa it is tokenizer + model load. LLM peak RAM is the Ollama runner's peak resident memory (VmHWM) during a separate pass over the validation split (`results/compute_llm_ram.json`, `src/measure_ram.py`); baseline peak RAM is the whole Python process (`ru_maxrss`, includes pandas, datasets and, for DeBERTa, torch), from the `results/raw/{tfidf_lr,deberta}_test__*.meta.json` files. The two RAM columns therefore measure slightly different things.

| Detector | Mean latency (s) | p95 latency (s) | Total for 116 rows (s) | Load / train (s) | Peak RAM (MB) | Mean prompt tokens |
|---|---|---|---|---|---|---|
| 1.5B zero-shot | 0.4767 | 0.6412 | 55.3 | 1.79 | 1188 | 167.6 |
| 1.5B few-shot | 0.5105 | 0.6600 | 59.2 | 1.79 | 1194 | 488.6 |
| 3B zero-shot | 0.9571 | 1.3492 | 111.0 | 2.80 | 2136 | 167.6 |
| 3B few-shot | 0.9721 | 1.3530 | 112.8 | 2.80 | 2143 | 488.6 |
| TF-IDF + LR | 0.0003 | 0.0004 | 0.0 (sum of latencies, rounded) | 0.033 | 241 | n/a |
| DeBERTa (protectai v2) | 0.0773 | 0.1043 | 9.0 | 2.47 | 1126 | n/a |

The 3B costs about 2x the 1.5B in time and about 0.95 GB more RAM. The few-shot prompt nearly triples prompt length but adds only 2% to 7% latency, because prompt processing is fast and the answer is a few tokens. DeBERTa is about 12x faster than the 3B. Torch used 6 threads (its default, the physical-core count), Ollama chose its own thread count. Benchmark speeds under 12 CPUs (same file): 1.5B 408.7 tok/s prompt / 45.0 tok/s generation, 3B 163.3 / 22.5.

### Ranking quality, threshold-free

Source: `results/bp2_comparison.csv`. AP = average precision (area under the PR curve). "At 0.5" uses the plain 0.5 cut-off.

| Detector | Val AP | Test AP | Distinct scores on val | Test at 0.5 (P / R / F1) |
|---|---|---|---|---|
| 1.5B zero-shot (token) | 0.937 | 0.875 | 110 | 0.87 / 0.667 / 0.755 |
| 1.5B few-shot (token) | 0.888 | 0.900 | 110 | 0.795 / 0.967 / 0.872 |
| 3B zero-shot (token) | 0.947 | 0.929 | 50 | 0.938 / 0.5 / 0.652 |
| 3B few-shot (token) | 0.989 | 0.909 | 41 | 0.976 / 0.667 / 0.792 |
| TF-IDF + LR | 0.976 | 0.955 | 109 | 1.0 / 0.433 / 0.605 |
| DeBERTa (protectai v2) | 0.896 | 0.929 | 109 | 1.0 / 0.367 / 0.537 |
| *reference:* 1.5B zero-shot (self-reported) | 0.796 | 0.748 | 4 | same as token |
| *reference:* 1.5B few-shot (self-reported) | 0.548 | 0.785 | 2 | same as token |
| *reference:* 3B zero-shot (self-reported) | 0.839 | 0.768 | 7 | same as token |
| *reference:* 3B few-shot (self-reported) | 0.883 | 0.833 | 7 | same as token |

Plots: `results/plots/pr_curves_test.png` (LLMs by token probability vs the baselines) and `results/plots/pr_selfreported_vs_token.png` (token vs self-reported, with the reachable self-reported operating points marked x).

**Why token probability, not self-reported confidence.** (1) Higher AP in all 4 LLM configurations on both validation and test. (2) Self-reported confidence takes only 2 to 7 distinct values, so it offers only 2 to 7 possible thresholds; a flat stretch of its PR curve is not a setting you can choose, only a line drawn between two reachable points (the x marks). (3) Where the 3B self-reported curve is higher, it is at recall below about 0.3. A detector that lets 70% of injections through is not a candidate for this system, so that region does not matter for the decision.

### Choosing a threshold without assuming a cost ratio

A business can set the threshold in three ways. All three are run on validation and reported on test.

**1. Recall target** (risk appetite: "catch at least R of injections"; take the threshold with the fewest false positives that meets it). Source: `results/bp2_recall_target.csv`.

| Detector | Target (val) | Val FPR | Test recall | Test FPR | Test FN / FP |
|---|---|---|---|---|---|
| 1.5B zero-shot | 0.90 / 0.95 | 0.203 / 0.261 | 0.750 / 0.783 | 0.214 / 0.214 | 15/12, 13/12 |
| 1.5B few-shot | 0.90 / 0.95 | 0.348 / 0.348 | 0.833 / 0.883 | 0.232 / 0.232 | 10/13, 7/13 |
| 3B zero-shot | 0.90 / 0.95 | 0.130 / 0.159 | 0.800 / 0.850 | 0.054 / 0.054 | 12/3, 9/3 |
| 3B few-shot | 0.90 / 0.95 | 0.000 / 0.000 | 0.733 / 0.767 | 0.036 / 0.054 | 16/2, 14/3 |
| TF-IDF + LR | 0.90 / 0.95 | 0.029 / 0.116 | 0.733 / 0.767 | 0.036 / 0.036 | 16/2, 14/2 |
| DeBERTa | 0.90 / 0.95 | 0.377 / 0.594 | 0.883 / 0.933 | 0.393 / 0.554 | 7/22, 4/31 |

No detector keeps its validation recall on test: a 0.95 target on validation gives 0.767 to 0.933 on test. A recall target set on this validation slice is not a promise.

**2. Review budget** (capacity: "humans can review at most B of the legitimate emails"; take the threshold that catches the most injections within it). Source: `results/bp2_review_budget.csv`.

| Detector | Budget (val FPR) | Val recall | Test recall | Test FPR | Test FN / FP |
|---|---|---|---|---|---|
| 1.5B zero-shot | 5% / 10% | 0.805 / 0.854 | 0.567 / 0.667 | 0.054 / 0.107 | 26/3, 20/6 |
| 1.5B few-shot | 5% / 10% | 0.683 / 0.707 | 0.467 / 0.483 | 0.018 / 0.018 | 32/1, 31/1 |
| 3B zero-shot | 5% / 10% | 0.878 / 0.878 | 0.667 / 0.783 | 0.054 / 0.054 | 20/3, 13/3 |
| **3B few-shot** | 5% / 10% | 0.951 / 0.951 | **0.800 / 0.867** | 0.071 / 0.089 | 12/4, 8/5 |
| TF-IDF + LR | 5% / 10% | 0.902 / 0.927 | 0.733 / 0.767 | 0.036 / 0.036 | 16/2, 14/2 |
| DeBERTa | 5% / 10% | 0.707 / 0.780 | 0.683 / 0.717 | 0.018 / 0.054 | 19/1, 17/3 |

At both budgets the 3B few-shot catches the most injections on test, and its test FPR stays within the budget.

**3. Cost-ratio sweep** (minimise k·FN + FP on validation for k = 1 to 100). Sources: `results/bp2_cost_sweep.csv` (every detector at every k) and `results/bp2_cost_winners.csv`.

| k (FN:FP) | Cheapest on validation (all detectors) | Cheapest LLM on validation | Its test recall / FPR | Cheapest on test (reference only) |
|---|---|---|---|---|
| 1, 2, 3, 5 | 3B few-shot | 3B few-shot | 0.767 / 0.054 | 3B few-shot (k=1,2); 3B zero-shot (k=3); 1.5B few-shot = 3B zero-shot (k=5) |
| 10 to 100 | TF-IDF + LR (val cost 13) | 3B few-shot (val cost 14) | 0.883 / 0.107 | 1.5B few-shot (test cost 23) |

Among the LLMs, the 3B few-shot has the lowest validation cost at every ratio from 1:1 to 100:1, so the LLM choice does not depend on the ratio. From 10:1 upward TF-IDF beats it on validation by one cost unit (13 vs 14). From 10:1 upward the 1.5B few-shot is cheapest on *test*, because it catches all 60 test injections; on validation it was among the worst (37), so a validation-based rule could not have picked it.

### What the numbers say

1. **Token probability is the right score** (see above): better AP everywhere and many more usable thresholds.
2. **At 0.5 every detector favours precision.** Recall at 0.5 is 0.367 to 0.967. The threshold has to be chosen deliberately for a system where misses are expensive.
3. **Validation and test disagree.** The validation slice comes from the train split (37% injections) and test has 52% injections; validation recall overstates test recall for every detector. With 110 / 116 rows a few samples change rankings, and there are no confidence intervals.
4. **The 3B thresholds are tiny** (1e-6 to 0.04). The 3B puts nearly all probability on its chosen label, so a low threshold means "flag unless the model is near-certain it is benign". This works but is fragile and must be re-checked on new data.
5. **TF-IDF + LR is strong in-distribution** because it was trained on this dataset. It only knows this dataset's vocabulary; Breakpoint 3 will test whether it transfers to procurement emails.
6. **DeBERTa (protectai v2) has high false-positive rates here.** Its model card (https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2, read 2026-12-06) says it is English-only; this dataset is not English-only (no language labels, see Breakpoint 1). This is a likely but unverified cause. Its card does not list deepset/prompt-injections among its training data, but 15 of its training datasets are unnamed, so overlap cannot be ruled out. The project is archived by its authors.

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


### Decision (pending your confirmation)

**Model and prompt: Qwen2.5 3B Instruct Q4_K_M, few-shot, token-probability score.** This holds under every threshold method above: it has the lowest validation cost among the LLMs at every cost ratio from 1:1 to 100:1, and the highest test recall of all detectors at both review budgets.

**Threshold: you choose the method; I recommend the review budget.**

| Option | Validation threshold | Test recall | Test FPR | Test FN / FP |
|---|---|---|---|---|
| Review budget 10% of legitimate emails (recommended) | 0.000017 | 0.867 | 0.089 | 8 / 5 |
| Cost ratio 10:1 | 0.000001 | 0.883 | 0.107 | 7 / 6 |
| Review budget 5% | 0.000091 | 0.800 | 0.071 | 12 / 4 |

Sources: `results/bp2_review_budget.csv`, `results/bp2_comparison.csv`.

Why the review budget: it is the one input a business can actually measure (review staff hours ÷ minutes per email ÷ daily email volume), whereas a cost ratio needs an estimate of what a fraudulent order change costs, and a recall target set on this validation slice did not hold on test. The cost sweep shows the LLM choice does not depend on the ratio anyway.

Trade-offs against the alternatives:
- vs **1.5B few-shot**: about 2x latency (0.972 vs 0.511 s per email) and about 0.95 GB more RAM (2143 vs 1194 MB). Both are small for email volumes on this machine. The 1.5B caught all 60 test injections at threshold 0.346 (23 false positives), but it was among the worst on validation, so choosing it would mean choosing on test.
- vs **TF-IDF + LR**: comparable or slightly better on validation, 3000x faster, but trained on this dataset's vocabulary; kept as a reference for Breakpoint 3, where a domain shift is expected.
- vs **DeBERTa**: about 12x faster, 1 GB less RAM, but much higher false-positive rate on this mixed-language data.

Limits: 110-row validation, 116-row test, validation/test distribution shift, mixed-language data, no confidence intervals, a fragile near-zero threshold.
