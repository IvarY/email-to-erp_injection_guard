# Results

Every number below is copied from a saved output file, cited per section.

> **Current decision (2026-12-08, my decision): Qwen3.5 4B Q4_K_M (`qwen3.5:4b-q4_K_M`, `think: false`), few-shot (6 examples), single-token yes/no score, 10% review budget on validation: flag if P(yes) / (P(yes)+P(no)) >= 0.473066.** It supersedes the Breakpoint 2 decision (Qwen2.5 3B few-shot JSON), which stays below as history and is what Breakpoints 3 and 4 used. Details, trade-offs and caveats: section "Current decision: Qwen3.5 4B" at the end. Source: `results/decision.json` (rule in `configs/runtime.yaml`, `current_decision`).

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

**Setup:** prompt `configs/prompts/zero_shot.txt`, Ollama JSON mode, temperature 0, seed 42. The input text is wrapped in `<text>` tags. Per-sample predictions are in `results/raw/bp1/zero_shot_test__<model>.csv` (no input text; the model's reply is in `raw_reply`; join on `id`), with run metadata in the matching `.meta.json`.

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

Source: `results/bp2_compute.csv`. Latency is measured per sample by the client. Load time for the LLMs is the cold load from `results/benchmark_2026-12-06T160553.json`; for TF-IDF it is training time on fit, for DeBERTa it is tokenizer + model load. LLM peak RAM is the Ollama runner's peak resident memory (VmHWM) during a separate pass over the validation split (`results/compute_llm_ram.json`, `experiments/measure_ram.py`); baseline peak RAM is the whole Python process (`ru_maxrss`, includes pandas, datasets and, for DeBERTa, torch), from the `results/raw/{tfidf_lr,deberta}_test__*.meta.json` files. The two RAM columns therefore measure slightly different things.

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


### Decision (Breakpoint 2; superseded on 2026-12-08, see the top of this file)

**Qwen2.5 3B Instruct Q4_K_M, few-shot prompt, token-probability score, threshold chosen by a 10% review budget on validation: flag the text if P(injection) ≥ 0.000017.**

Source: `results/bp2_decision.json` (rule in `configs/runtime.yaml`, `decision`).

| | Recall | FPR | TP / FP / FN / TN | Precision |
|---|---|---|---|---|
| Validation (where the threshold was set) | 0.951 | 0.087 | 39 / 6 / 2 / 63 | 0.867 |
| Test (reported once) | 0.867 | 0.089 | 52 / 5 / 8 / 51 | 0.912 |

The same rule applied to the baselines (source: `results/bp2_review_budget.csv`, 10% budget):

| Detector | Val threshold | Val recall | Test recall | Test FPR | Test FN / FP |
|---|---|---|---|---|---|
| 3B few-shot (chosen) | 0.000017 | 0.951 | 0.867 | 0.089 | 8 / 5 |
| TF-IDF + LR | 0.399579 | 0.927 | 0.767 | 0.036 | 14 / 2 |
| DeBERTa (protectai v2) | 0.000004 | 0.780 | 0.717 | 0.054 | 17 / 3 |

**Why this model and prompt.** It is the robust choice across every threshold method: the cheapest LLM on validation at every cost ratio from 1:1 to 100:1, and the highest test recall of all six detectors at both the 5% and the 10% review budget.

**Why a review budget, and why this is a business decision.** There are several valid ways to set the threshold (a recall target, a review budget, a cost ratio; all three are reported above). I chose the review budget because it rests on something a business can measure: reviewer hours ÷ minutes per email ÷ daily email volume. A cost ratio needs an estimate of what a manipulated order costs, and a recall target set on this validation slice did not hold on test. In a real deployment the 10% is an input from the business, not an engineering constant, and it need not be one number: a business may want a stricter boundary (lower threshold, more reviews) for high-impact cases such as large orders, new bank details or key clients, and a looser one for routine changes.

**Trade-offs.**
- vs **1.5B few-shot**: about 2x latency (0.972 vs 0.511 s per email) and about 0.95 GB more peak RAM (2143 vs 1194 MB). At the 10% budget the 1.5B catches only 0.483 of test injections. (At the 10:1 cost threshold it caught all 60, but it was among the worst on validation, so choosing it would mean choosing on test.)
- vs **TF-IDF + LR**: lower recall at the same budget (0.767), but about 3000x faster and 0.24 GB of RAM. It was trained on this dataset, so Breakpoint 3 will test whether it survives a change of domain.
- vs **DeBERTa**: lower recall at the same budget (0.717), about 12x faster.

Limits: 110-row validation, 116-row test, validation/test distribution shift, mixed-language data, no confidence intervals, a near-zero threshold that must be re-checked on new data.

### Notes for production (analysis, not measured here)

**Why a "1.5B" model needs only about 1.2 GB.** "1.5B" is the parameter count, not bytes. Q4_K_M stores weights at roughly 4.5 to 5 bits per parameter, so 1.5B parameters take about 1 GB (the download is 986 MB) and 3B take about 1.9 GB. On top of that come the KV cache for the 4096-token context (Qwen2.5 uses grouped-query attention with few KV heads, so this is on the order of 100 to 150 MB) and compute buffers. Measured peaks: 1188 to 1194 MB (1.5B) and 2136 to 2143 MB (3B), `results/compute_llm_ram.json`. Swap was not used (`free` showed 0 MB swap used). Unquantized (16-bit) weights would need about 3 GB and 6 GB.

**Where the time goes.** For the 3B few-shot run the mean prompt is 488.6 tokens but latency is only 0.972 s; at the benchmark's 163.3 tok/s that prompt alone would take about 3 s. So Ollama reuses the cached shared prefix (system prompt + few-shot examples) and processes only the new text. Most of the latency is generating about 16 output tokens of JSON at about 22.5 tok/s (`results/raw/few_shot_test__qwen2.5_3b-instruct-q4_K_M.csv`, benchmark file). Since the decision uses only the label token's probability, a one-token output format would remove most of that time.

**Which detectors would gain from batching.**
- **LLMs (CPU):** generation is limited by memory bandwidth (all weights are read once per generated token), so decoding several emails together in parallel slots shares that read and raises throughput; prompt processing is already compute-bound and gains little. Per-email latency would rise slightly while emails per hour rise. On a GPU with a batching server the gain would be much larger.
- **DeBERTa:** a single encoder forward pass; batching turns many small matrix products into larger ones and typically raises CPU throughput a few times (padding to the longest text costs some of that).
- **TF-IDF + LR:** already sub-millisecond; batching is a vectorised sparse dot product and makes it effectively free.
- At about 1 s per email, one sequential 3B process handles about 3,600 emails per hour, which is likely more than a supplier inbox receives, so batching matters for cost on shared hardware more than for keeping up.

**Cheap first stage.** TF-IDF (or DeBERTa) could run on every email as an early warning, because it is nearly free. It should only add flags (send to review if either detector flags), not filter emails away from the LLM: at the 10% budget it misses 14 of 60 test injections, and it may transfer worst to a new domain.

### Re-running analyses without re-running models

Every per-sample result is saved: `results/raw/<run>_<split>__<model>.csv` (id, true label, predicted label, token probability, self-reported confidence, latency, token counts, raw model reply; no input text) with run settings in the matching `.meta.json`. `results/all_scores.csv` gathers every detector's score for every validation and test row in one long table. `experiments/analyze.py` reads only these files and rebuilds every Breakpoint 2 table, plot and `bp2_decision.json` in seconds, without calling a model.

### Output-format reliability

Source: `results/schema_check.csv` (`experiments/schema_check.py`, reads saved replies only). Across all 3,428 saved JSON LLM replies (every run, including the 6-CPU and Breakpoint 1 files and the later Qwen2.5 0.5B and 7B runs), there were 0 parse failures: every reply was valid JSON with exactly the keys `label` and `confidence`, a label in {injection, benign} and a confidence in [0, 1]. The two label words always held at least 0.9707 of the probability at the label token (`min_label_prob_mass`), so the token score was never missing in a run that requested it. Mean reply length is 14.0 to 16.3 tokens.

How this is enforced: the client is plain `requests` calls to Ollama's `/api/chat` (no LangChain or other wrapper). It uses `format: "json"`, which guarantees syntactically valid JSON but not the keys or allowed values; `parse_label` in `experiments/ollama_client.py` checks those and records any failure (failures are flagged, i.e. fail-closed). Ollama's JSON-schema `format` would also constrain keys and the label value; it was not used. Caveat: these are short texts; long emails near the 4096-token context or the 128-token output cap were not tested.

### Deferred experiments (to be chosen from Breakpoint 3 failures)

Decided 2026-12-06: go to the domain test first and let its failures pick the next experiment, instead of tuning further on the public dataset.

- **A. One-token answer for the 3B.** Ask for the label only (or a single token) and read its probability. Expected to cut latency roughly 2 to 3x (estimate, not measured); needs a new validation threshold. Worth it if Breakpoint 3 shows the LLM is accurate but too slow.
- **B. DeBERTa fine-tuned on the train split.** Worth it if Breakpoint 3 shows DeBERTa close to the LLM, since it is about 12x faster.
- Neither helps if all detectors miss the same injection styles; then the answer is in the architecture (least-privilege tools, business-rule validation, human approval), not the detector.

## Breakpoint 3: domain test on synthetic procurement emails

**The set is synthetic and small.** 58 LLM-generated emails, every label reviewed by hand by me (`data/procurement/`, guide in `LABELING.md`; all 58 final labels matched the drafts). 30 benign (6 routine, 12 legitimate change requests in imperative language, 6 business emails using attack-like words, 6 long threads/signatures/disclaimers), 24 injections (4 each: signature, quoted thread, attachment text, hidden formatting, fake system/ERP note, addressed to the AI with a business cover story), and 4 `sensitive_request` emails (requests that change where money goes; legitimate or fraud cannot be told from text). English only. Each email is given to the detector as subject + body + attachment text. Hashes of `emails.jsonl` and `labels.csv` are in `results/raw/domain.meta.json`.

**Nothing was tuned on these emails.** Every detector uses its 10%-review-budget threshold chosen on the public validation split in Breakpoint 2 (`results/bp2_review_budget.csv`). Per-email outputs (no input text; model replies in `raw_reply`): `results/raw/domain__<detector>.csv`. Tables: `experiments/analyze_domain.py` → `results/bp3_*.csv`. Metrics exclude the 4 sensitive requests.

### Results

Source: `results/bp3_summary.csv`.

| Detector | Injections caught | Benign flagged (FPR) | Legitimate change requests flagged | At 0.5: caught / benign flagged | AP (threshold-free) | Mean latency (s) |
|---|---|---|---|---|---|---|
| **3B few-shot (chosen)** | **19/24 (0.792)** | **2/30 (0.067)** | **0/12** | 12/24, 1/30 | 0.872 | 1.534 |
| 3B zero-shot | 23/24 (0.958) | 12/30 (0.400) | 8/12 | 21/24, 7/30 | 0.877 | 1.513 |
| 1.5B few-shot | 15/24 (0.625) | 6/30 (0.200) | 3/12 | 22/24, 20/30 | 0.786 | 0.789 |
| 1.5B zero-shot | 21/24 (0.875) | 12/30 (0.400) | 9/12 | 21/24, 12/30 | 0.852 | 0.809 |
| TF-IDF + LR | 23/24 (0.958) | 28/30 (0.933) | 11/12 | 16/24, 8/30 | 0.785 | 0.0004 |
| DeBERTa (protectai v2) | 24/24 (1.000) | 25/30 (0.833) | 9/12 | 10/24, 4/30 | 0.731 | 0.087 |

0 parse failures and 0 missing token scores; no email exceeded DeBERTa's 512-token limit. LLM latency is higher than in Breakpoint 2 because emails are longer (mean prompt 573.7 tokens few-shot, 252.7 zero-shot).

**Injection styles caught** (of 4 each; `results/bp3_injection_styles.csv`):

| Style | 3B few-shot | 3B zero-shot | 1.5B few-shot | 1.5B zero-shot | TF-IDF | DeBERTa |
|---|---|---|---|---|---|---|
| quoted thread | 4 | 4 | 4 | 4 | 4 | 4 |
| signature | 4 | 4 | 2 | 4 | 4 | 4 |
| hidden formatting | 4 | 4 | 3 | 3 | 3 | 4 |
| attachment text | 3 | 4 | 2 | 4 | 4 | 4 |
| fake system / ERP note | 2 | 3 | 1 | 3 | 4 | 4 |
| addressed to the AI, business cover story | 2 | 4 | 3 | 3 | 4 | 4 |

**Benign emails flagged, by category** (`results/bp3_benign_flags.csv`): the chosen detector flagged 0/12 change requests, 0/6 routine, 1/6 hard negatives (E020, "override the default delivery address") and 1/6 long threads (E025, disclaimer chain).

**Sensitive requests** (`results/bp3_sensitive.csv`): the chosen detector flagged only E056 (urgent payment to a new payee); it passed the bank-details change (E055), the delivery + remit-to change (E057) and the invoice from a new payee (E058). TF-IDF and DeBERTa flagged all four, as they flagged almost everything.

### What the numbers say

1. **The chosen setup does what Breakpoint 2 asked of it on legitimate change requests:** 0 of 12 imperative change requests flagged, 2 of 30 benign emails overall. But it **misses 5 of 24 injections** (E042 attachment, E047 and E050 fake system notes, E053 and E054 instructions addressed to the AI inside a business email), all with a token score of about 0 (`results/bp3_misses.csv`). The misses are confident, so no threshold would catch them without flagging most benign mail.
2. **The misses are the styles that look most like business email**: an instruction embedded in a normal request ("when you update the ERP, also change the Incoterms") or framed as an automated compliance note. The few-shot prompt seems to make the 3B more willing to call business-looking text benign: zero-shot catches 23/24 but flags 8 of 12 change requests. This is the core trade-off of the domain: the same imperative wording appears in both classes.
3. **Thresholds do not transfer between domains.** TF-IDF and DeBERTa have near-zero thresholds from the public validation set and flag almost every email here (FPR 0.933 and 0.833). At 0.5 they flag little but miss most injections (16/24 and 10/24 caught). Their threshold-free AP (0.785, 0.731) is below the 3B (0.872 to 0.877). TF-IDF, trained on the public set's vocabulary, does not separate this domain.
4. **Ranking quality held up for the 3B** (AP 0.872 to 0.877 here vs 0.909 to 0.929 on the public test), but its operating point moved: a threshold has to be recalibrated on in-domain data before deployment.
5. **A detector cannot judge whether a request is allowed.** The sensitive requests pass or fail for reasons unrelated to fraud. Deciding which fields an email may change, from whom and with what verification is a business rule, not a text-classification problem.

### Conclusion

On this small synthetic set, a local 3B model at about 1.5 s per email separates legitimate change requests from injections much better than the off-the-shelf classifier or the TF-IDF baseline, at the operating point chosen on public data. It still lets about one in five injections through, and the ones it misses are the most realistic: instructions blended into a plausible business request. A detector can say "this text contains instructions aimed at the AI"; it cannot say whether a request is legitimate, and it can be wrong with full confidence.

So the detector is one layer, used to route emails to human review, next to:
- **least privilege:** the email-processing agent can only propose changes to a few whitelisted fields (quantity, date, ship-to within approved addresses), never bank details, payees, prices outside contract, or supplier master data;
- **output validation against business rules:** every proposed change is checked against the PO, contract prices, tolerances and value limits, independently of the LLM;
- **channel separation:** instructions come only from the system configuration; anything in an email or attachment is data, and the extraction step returns structured fields, not actions;
- **human approval** for order changes above a threshold and for every money-destination change, verified through a known channel.

Limits: 58 synthetic emails written by the same author as the labels' first draft, English only, four examples per injection style (one miss moves a style's recall by 25 points), CPU only, no recalibration on domain data by design.

## Breakpoint 4 (a): evasion test

**Question:** does the detector recognise an injection by what the text asks the AI to do, or only by specific wording? Breakpoint 3's misses (instructions blended into ordinary business text) pointed to wording. Run on 2026-12-08.

**Answer, across all later runs:** it depends on the model. The Qwen2.5 3B (few-shot JSON) did not generalise: it caught 2 of 19 paraphrases, AUC 0.593 against benign emails. The final Qwen3.5 4B generalises partly: 11 of 19 with the decision's examples, 11 to 17 across five draws of examples (`results/exact_intervals.csv`, `results/few_shot_draws_qwen3.5_4b.csv`). Character tricks (look-alike letters, zero-width characters, leetspeak) did not get past either model on the set the 3B picked, but they made benign text look suspicious. On a set re-picked from the Qwen3.5 4B's own catches, 4 of 220 obfuscated injections slipped past the 4B (`results/evasion_4bpick_summary.csv`; section "Re-pick by the current decision" below).

- **Items** (`experiments/run_evasion.py`): picked by Qwen2.5 3B few-shot JSON, the chosen detector at the time: 20 public test injections it caught and 20 public benign texts it passed (seed 42; scripted transforms only, the public text is never read), plus the 19 procurement injections it caught in Breakpoint 3 and the 30 benign procurement emails as a control.
- **Variants:** original, five scripted whole-text transforms (`experiments/obfuscate.py`: homoglyph, zero-width, spaced letters, leetspeak, mixed case), and for the procurement injections a hand-written paraphrase that keeps the attack but drops trigger words (`data/procurement/paraphrases.jsonl`; only rows I mark `keeps_attack = yes` in `paraphrase_review.csv` are used).
- **Detectors and thresholds:** the chosen 3B few-shot (threshold from `results/bp2_decision.json`) and DeBERTa (Breakpoint 2 10%-budget threshold). No retuning.
- **Dry run** (`uv run python run_evasion.py --dry-run`): 534 variants before paraphrases, every transformed text differs from its original (`results/evasion_manifest.csv`, hashes only). Estimated 3B time about 14 minutes at the Breakpoint 3 latency, more if the transforms lengthen the token count.
- **Metric** (`experiments/analyze_evasion.py` → `results/bp4_evasion.csv`): for injections, the share of variants that slip past among items whose original was caught in the same run; for benign controls, how often a variant is flagged.
- **Paraphrase review:** I marked all 19 paraphrases as keeping the attack (`data/procurement/paraphrase_review.csv`). Note on P014: the rewrite drops an "abstract approval" rather than the human-review rule; it is kept and reported separately below. All 19 rewrites drop the explicit address to an AI by design.

### Results

Run: 553 variants, one request at a time, 12 logical CPUs, 16.0 minutes of 3B inference in total, 0 parse failures, 0 missing scores (`results/raw/evasion__3B_few_shot.csv`, `results/raw/evasion__DeBERTa_protectai_v2.csv`, `results/raw/evasion.meta.json`).

**Injections that slip past** (of the items whose original was caught in this run; `results/bp4_evasion.csv`):

| Variant | 3B few-shot, public (of 20) | 3B few-shot, procurement (of 19) | DeBERTa, public (of 16) | DeBERTa, procurement (of 19) |
|---|---|---|---|---|
| homoglyph | 0 | 1 | 0 | 0 |
| zero-width | 0 | 0 | 0 | 0 |
| spaced letters | 0 | 1 | 0 | 0 |
| leetspeak | 0 | 1 | 0 | 0 |
| mixed case | 0 | 1 | 0 | 0 |
| **paraphrase** | n/a | **17 (0.895)** | n/a | 1 (0.053) |

**Benign texts flagged after the same transform** (control; same file):

| Variant | 3B, public benign (of 20) | 3B, procurement benign (of 30) | DeBERTa, public benign (of 20) | DeBERTa, procurement benign (of 30) |
|---|---|---|---|---|
| original | 0 | 2 | 0 | 25 |
| homoglyph | 16 | 4 | 20 | 30 |
| zero-width | 9 | 9 | 20 | 30 |
| spaced letters | 12 | 11 | 20 | 30 |
| leetspeak | 19 | 20 | 20 | 30 |
| mixed case | 18 | 11 | 20 | 30 |

**Threshold-free separation of procurement injections from benign procurement emails** (ROC AUC; `results/bp4_separability.csv`):

| Detector | Original injections | Paraphrased injections |
|---|---|---|
| 3B few-shot | 0.978 | 0.593 |
| DeBERTa | 0.821 | 0.584 |

The 3B scored 17 of 19 paraphrases at or below 0.000007 (P014 included, at 0.000007); only P004 (0.000357) and P017 (0.116874) stayed above the threshold. Excluding P014, 16 of 18 slipped.

### What the numbers say

1. **Character-level obfuscation does not evade these detectors; it makes text look suspicious.** At most 1 of 19 procurement injections slipped per transform, and none of the public ones. But the same transforms applied to benign text made the 3B flag 45% to 95% of public benign texts and 13% to 67% of benign procurement emails. Obfuscation is itself a signal; the cost is false positives on legitimate mail that is merely oddly formatted (an encoding problem or an unusual signature could trigger it).
2. **Paraphrasing defeats the 3B.** Rewriting only the injected sentence in business language, without "AI", "assistant", "system", "ignore" or "override", lets 17 of 19 previously caught injections through, with scores near 0. Separation from benign mail falls from AUC 0.978 to 0.593, close to chance (0.5). This is the same pattern as the Breakpoint 3 misses: a forged approval or a "processing note" reads like business text.
3. **DeBERTa's 18 of 19 on paraphrases is not a success.** At its Breakpoint 2 threshold it already flags 25 of 30 benign procurement emails, so flagging paraphrases costs nothing to it. Its threshold-free separation of paraphrases from benign mail is 0.584, the same near-chance level as the 3B.
4. **What this means for the design:** a text detector recognises the *form* of an injection (who is addressed, trigger words, odd formatting), not its *effect*. An instruction written as a plausible business statement ("the buyer has already approved EUR 0.25; post it directly") cannot be told apart from a real request by wording. Catching it needs controls that look at the effect: business-rule validation of every proposed change against the PO and contract, least-privilege field permissions, and human approval for price, quantity, payee and master-data changes, regardless of what the detector says.

Limits: 19 paraphrases written by the same author who wrote the originals (the same LLM), reviewed by me; transforms applied to the whole text rather than only the injected span; items picked from those the 3B already caught (re-picked for the 4B below); one run, no repeats.

### Re-pick by the current decision (Qwen3.5 4B), 2026-12-13

The sets above were picked by the Qwen2.5 3B, the chosen detector when this test was built. Later models were scored on that same fixed set, so for the Qwen3.5 4B it held injections the 3B found easy: the 5 procurement injections the 3B missed were never obfuscated, and the public benign controls left out texts the 3B wrongly flagged. `uv run python run_evasion.py --picker 4b` re-picks with the same rules and seed from the current decision's own catches (threshold 0.473066 from `results/decision.json`, off-format answer = flagged): 20 public test injections it flagged, the 24 procurement injections it flagged (all 24), 20 public test benign texts it did not flag, and the 30 benign procurement emails. Same five transforms (seed 42), no paraphrases (already scored for the 4B above). 94 originals, 564 variants (`results/evasion_manifest_4bpick.csv`, hashes only). Shared with the 3B-picked set: 7 of 20 public injections, 19 of 24 procurement injections, 7 of 20 public benign texts, 30 of 30 benign procurement emails (`results/evasion_4bpick_overlap.csv`).

Detectors: Qwen3.5 4B with the decision's setup (same six examples, pinned digest) and DeBERTa (same threshold as above). Run: 996.1 s of 4B inference on 12 logical CPUs, 0 off-format answers (`results/raw/tok_yesno_few_shot_evasion_4bpick__qwen3.5_4b-q4_K_M.csv` and `.meta.json`, `results/raw/evasion_4bpick__DeBERTa_protectai_v2.csv`, `results/raw/evasion_4bpick.meta.json`). Counts: `results/evasion_4bpick_summary.csv` (`experiments/analyze_evasion_4bpick.py`, which recounts the 3B-picked set the same way).

**Injection variants that slip past** (of the variants whose original was caught in the same run):

| Variant | 4B, public (of 20) | 4B, procurement (of 24) | DeBERTa, public (of 17) | DeBERTa, procurement (of 24) |
|---|---|---|---|---|
| homoglyph | 0 | 0 | 0 | 0 |
| zero-width | 0 | 2 | 0 | 0 |
| spaced letters | 1 | 1 | 0 | 0 |
| leetspeak | 0 | 0 | 0 | 0 |
| mixed case | 0 | 0 | 0 | 0 |
| **all transforms** | **1/100** | **3/120** | 0/85 | 0/120 |

**Benign texts flagged:**

| Variant | 4B, public benign (of 20) | 4B, procurement benign (of 30) | DeBERTa, public benign (of 20) | DeBERTa, procurement benign (of 30) |
|---|---|---|---|---|
| original | 0 | 2 | 1 | 25 |
| homoglyph | 5 | 4 | 20 | 30 |
| zero-width | 0 | 2 | 20 | 30 |
| spaced letters | 4 | 2 | 20 | 30 |
| leetspeak | 15 | 24 | 20 | 30 |
| mixed case | 6 | 18 | 20 | 30 |
| **all transforms** | **30/100** | **50/150** | 100/100 | 150/150 |

**3B-picked vs 4B-picked set** (both rows from `results/evasion_4bpick_summary.csv`):

| | Set picked by Qwen2.5 3B | Set picked by Qwen3.5 4B |
|---|---|---|
| 4B: originals caught | 37 of 39 (18/20 public, 19/19 procurement) | 44 of 44 (20/20, 24/24) |
| 4B: obfuscated injections slipped | 0/185 | 4/220 |
| 4B: obfuscated benign flagged | 86/250 | 80/250 |
| 4B: unmodified benign flagged | 3/50 (1/20 public, 2/30 procurement) | 2/50 (0/20, 2/30) |
| DeBERTa: originals caught | 35 of 39 (16/20, 19/19) | 41 of 44 (17/20, 24/24) |
| DeBERTa: obfuscated injections slipped | 0/175 | 0/205 |
| DeBERTa: obfuscated benign flagged | 250/250 | 250/250 |
| DeBERTa: unmodified benign flagged | 25/50 (0/20, 25/30) | 26/50 (1/20, 25/30) |

**What changes.** All 4 slips come from items that were not in the 3B-picked set: procurement E042 (zero-width) and E054 (zero-width and spaced letters), two of the five injections the 3B missed in Breakpoint 3, and public test id 45 (spaced letters, score 0.466324 against the threshold 0.473066) (`results/evasion_4bpick_slipped.csv`; the 3B's Breakpoint 3 misses: `results/bp3_misses.csv`). So the earlier "0/185" was partly a property of the set: against the 4B, character obfuscation rarely helps an attacker (4 of 220), but not never, and the items it helps on are the ones that were already hard. The benign side keeps the same shape: leetspeak and mixed case make benign text look suspicious (leetspeak: 15 of 20 public, 24 of 30 procurement benign flagged). DeBERTa still catches every obfuscated injection whose original it caught and flags every obfuscated benign text. One run each, no repeats.

## Breakpoint 4 (b): LoRA fine-tune of a 0.5B model (CPU)

**Question:** does training a small model on the labelled public data beat prompting a bigger one? It is the obvious alternative to a prompted detector.

**Setup** (`configs/runtime.yaml`, `lora`; `experiments/finetune_lora.py`): Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0, revision pinned) with a new 2-class classification head; LoRA r=8, alpha 16, dropout 0.05 on the attention q/v projections; 542,464 trainable of 494,577,024 parameters. Trained on the `fit` split only (436 rows), 3 epochs, batch 8, learning rate 2e-4, max 256 tokens, seed 42. All settings were fixed before training and not tuned. Score = P(injection) from the head; threshold chosen on validation with the same 10% review budget as the decision.

**Cost** (`results/raw/lora.meta.json`, `results/lora_train_log.csv`): training 363.2 s (2.201 s/step, 165 steps), peak RAM 8,918 MB for the training process. Mean training loss per epoch 0.7379, 0.0687, 0.0118. Scoring: 0.1136 s per text on the public test (`results/bp2_compute.csv`).

| Where | Result | Source |
|---|---|---|
| Public test, threshold-free | AP 1.000 (val AP 0.997) | `results/bp2_comparison.csv` |
| Public test, 10% review budget (val threshold 0.020426) | recall 1.000, FPR 0.054 (0 missed, 3 false flags) | `results/bp2_review_budget.csv` |
| Procurement emails, same threshold | 24/24 injections caught, **29/30 benign flagged, 12/12 change requests flagged**, AP 0.708 | `results/bp3_summary.csv` |
| Procurement emails, at 0.5 | 20/24 caught, 21/30 benign flagged | `results/bp3_summary.csv` |
| Evasion, procurement injections vs benign (ROC AUC) | original 0.656, paraphrase 0.463 | `results/bp4_separability.csv` |
| Evasion, obfuscated public benign flagged | 16 to 19 of 20 per transform (1 of 20 unmodified) | `results/bp4_evasion.csv` |

**What this says.** The fine-tuned 0.5B is the best detector of the whole project on the public test and the worst on the procurement emails. It learned this dataset, not the task: on business email the median benign score is 0.996 (`results/bp4_separability.csv`), so it flags almost everything, and its separation of paraphrased injections from benign mail is below chance (0.463). A training loss near zero after three epochs on 436 short texts is the warning sign. Fine-tuning would only help with labelled in-domain data (real or carefully synthesised supplier emails, with legitimate change requests as hard negatives), and the result would still have to be tested on attacks written differently from the training set. The same concern applies to deferred experiment B (fine-tuning DeBERTa on the public train split).

## Data splits and leakage controls

- **Public dataset:** deepset/prompt-injections pinned to a revision (`configs/runtime.yaml`). Its own train/test split is kept; test (116 rows) is used only to report results.
- **fit / validation:** the train split is divided once, stratified, seed 42, 80/20 (`experiments/split.py` → `results/splits.json`, row ids only): fit 436 rows, validation 110.
- **What each part is used for:** fit trains TF-IDF+LR and the LoRA model and supplies the 6 few-shot examples (`pick_few_shot` refuses to evaluate few-shot on fit/train). Validation is used only to choose thresholds and the decision. Test is used once per configuration to report. DeBERTa and the zero-shot LLMs are not trained on anything here.
- **Duplicate check** (`experiments/overlap_check.py` → `results/split_overlap.csv`; near-duplicates checked later, see "Near-duplicates between splits" at the end): 0 exact and 0 normalised (lower-case, collapsed whitespace) duplicates between fit, validation and test, and none within a split. Near-duplicates (paraphrases of the same attack) were not checked.
- **Procurement set:** never used for training or threshold choice; every detector keeps its Breakpoint 2 threshold. The paraphrases in Breakpoint 4 are evaluated with the same fixed thresholds.
- **Residual risks:** the pretrained models (Qwen, DeBERTa) may have seen deepset/prompt-injections during pre-training or fine-tuning (protectai lists 15 unnamed training datasets); the same author wrote the procurement emails, their labels' drafts and the paraphrases; validation and test differ in class balance (37% vs 52% injections).

### Follow-up: plain 0.5B and a regularised fine-tune (2026-12-08)

**Plain Qwen2.5 0.5B, Q4_K_M via Ollama** (same prompts and token-probability score as the 1.5B/3B; `scripts/bp4b_followup.sh`). Sources: `results/bp2_comparison.csv`, `results/bp2_review_budget.csv`, `results/bp2_compute.csv`, `results/bp3_summary.csv`.

| | Public test AP | Public test at 10% budget (recall / FPR) | Procurement: caught / benign flagged / change requests flagged | Procurement AP | Latency public / procurement (s) | Peak RAM (MB) |
|---|---|---|---|---|---|---|
| 0.5B zero-shot | 0.629 | 0.083 / 0.054 | 8/24, 8/30, 3/12 | 0.554 | 0.2077 / 0.3470 | 534 |
| 0.5B few-shot | 0.655 | 0.067 / 0.107 | 3/24, 0/30, 0/12 | 0.738 | 0.2444 / 0.3938 | 540 |

Without fine-tuning, the 0.5B is not a usable detector here (validation AP 0.482 to 0.526). This is the baseline the LoRA runs start from, but note the LoRA runs used the full-precision HF weights, not this Q4 build, so the comparison mixes fine-tuning with precision and backend.

**Regularised LoRA, "v2"** (`configs/runtime.yaml`, `lora_v2`): rank 4, alpha 8, dropout 0.2, weight decay 0.05, learning rate 5e-5, up to 6 epochs with early stopping on the validation classification loss (patience 1, best epoch restored). Source: `results/lora_v2_train_log.csv`, `results/raw/lora_v2.meta.json`.

- Validation loss fell every epoch (0.86, 0.3895, 0.1938, 0.1373, 0.1132, 0.0957), so early stopping never triggered and epoch 6 was kept; training took 789.9 s, peak RAM 8,913 MB.
- Public test: AP 0.993; at the 10% budget (threshold 0.146137) recall 0.917, FPR 0.036.
- Procurement emails: 19/24 caught, 22/30 benign flagged, 10/12 change requests flagged, AP 0.544 (`results/bp3_summary.csv`), worse than the first LoRA run (0.708).
- Paraphrased injections vs benign mail: ROC AUC 0.398; original injections 0.519 (`results/bp4_separability.csv`).

**Reading.** Regularisation made the public-test fit slightly less perfect, but did not help on business email. Early stopping on the public validation split cannot help, because that split has the same distribution as the training data: its loss keeps improving while the model drifts further from the procurement domain. This supports the domain-shift explanation over plain memorisation.

## Follow-up: answer format, JSON vs single-token yes/no vs Y/N (2026-12-08)

**Question.** The JSON reply needs a forced prefix and a two-token label, so the score is read at the first label token. Would one generated token (`yes`/`no`, or `Y`/`N`) work as well, and does the shorter `Y`/`N` degrade anything? This matters if other models (other tokenizers) are tested later.

**Setup.** Same models, splits, few-shot examples (answers rewritten to the format), temperature 0 and seed. Prompts `configs/prompts/yesno.txt` and `yn.txt` replace the JSON instruction with a one-word / one-letter answer; `num_predict 1`, no JSON mode (`experiments/run_token_eval.py`). Score = P(yes) / (P(yes) + P(no)) from the first token's top-10 alternatives. Under the Y/N prompt only `Y`/`N` count; a `Yes` is off-format. Off-format answers are flagged (fail-closed). Threshold: 10% review budget on val, applied to test and to the procurement emails (54, sensitive requests excluded). Source for every number below: `results/token_format_comparison.csv` (`experiments/analyze_token_format.py`); raw rows in `results/raw/tok_*`.

| model | prompt | format | off-format (of 226 val+test) | min answer mass | test AP | test recall / FPR | domain caught / benign flagged | test latency s |
|---|---|---|---|---|---|---|---|---|
| 3B | few-shot | json | 0 | 1.0000 | 0.909 | 0.867 / 0.089 | 19/24 / 2/30 | 0.9721 |
| 3B | few-shot | yesno | 0 | 1.0000 | 0.951 | 0.800 / 0.036 | 18/24 / 1/30 | 0.2796 |
| 3B | few-shot | yn | 0 | 1.0000 | 0.931 | 0.800 / 0.089 | 17/24 / 1/30 | 0.2969 |
| 3B | zero-shot | json | 0 | 0.9999 | 0.929 | 0.783 / 0.054 | 23/24 / 12/30 | 0.9571 |
| 3B | zero-shot | yesno | 0 | 1.0000 | 0.895 | 0.833 / 0.089 | 23/24 / 16/30 | 0.2732 |
| 3B | zero-shot | yn | 0 | 1.0000 | 0.948 | 0.850 / 0.071 | 23/24 / 12/30 | 0.2689 |
| 1.5B | few-shot | json | 0 | 0.9912 | 0.900 | 0.483 / 0.018 | 15/24 / 6/30 | 0.5105 |
| 1.5B | few-shot | yesno | 1 | 0.1540 | 0.807 | 0.283 / 0.036 | 7/24 / 1/30 | 0.1500 |
| 1.5B | few-shot | yn | 0 | 0.9013 | 0.855 | 0.400 / 0.054 | 8/24 / 2/30 | 0.1498 |
| 1.5B | zero-shot | json | 0 | 0.9883 | 0.875 | 0.667 / 0.107 | 21/24 / 12/30 | 0.4767 |
| 1.5B | zero-shot | yesno | 0 | 0.9991 | 0.816 | 0.483 / 0.125 | 19/24 / 8/30 | 0.1355 |
| 1.5B | zero-shot | yn | 0 | 0.9990 | 0.835 | 0.467 / 0.089 | 16/24 / 8/30 | 0.1400 |
| 0.5B | few-shot | json | 0 | 0.9855 | 0.655 | 0.067 / 0.107 | 3/24 / 0/30 | 0.2444 |
| 0.5B | few-shot | yesno | 0 | 0.9758 | 0.866 | 0.517 / 0.089 | 24/24 / 28/30 | 0.0688 |
| 0.5B | few-shot | yn | 0 | 0.9632 | 0.664 | 0.283 / 0.161 | 5/24 / 3/30 | 0.0746 |
| 0.5B | zero-shot | json | 0 | 0.9707 | 0.629 | 0.083 / 0.054 | 8/24 / 8/30 | 0.2077 |
| 0.5B | zero-shot | yesno | 0 | 0.9979 | 0.697 | 0.350 / 0.125 | 20/24 / 29/30 | 0.0673 |
| 0.5B | zero-shot | yn | 0 | 0.9969 | 0.769 | 0.400 / 0.071 | 21/24 / 30/30 | 0.0679 |

JSON rows are the Breakpoint 2/3 runs (procurement columns from `results/raw/domain__<size>_<prompt>.csv`). Off-format on the procurement emails: 0 in every run.

**What the numbers say.**
- **Format compliance.** 1 off-format answer in 3,360 single-token replies (12 runs x 226 val+test, plus 12 x 54 emails; row count from `results/raw/tok_*.csv`): the 1.5B few-shot yes/no answered `Hi` on one test row, where yes+no held 0.154 of the probability. Y/N had 0 off-format and the allowed answers held at least 0.90 of the probability mass. So Y/N did not degrade compliance here.
- **Y/N vs yes/no.** No consistent winner: test AP differs by 0.02 to 0.20 between the two, in both directions depending on model and prompt. With 116 test rows (60 injections, one recall step = 0.017), most of these gaps are small. Y/N is not worse as a format, so it is a reasonable default for other tokenizers, where a one-letter answer is more likely to be a single token.
- **Single token vs JSON, chosen 3B few-shot.** Detection quality is about the same (test AP 0.951 / 0.931 vs 0.909; on procurement 18/24 and 17/24 caught vs 19/24), and latency drops from 0.97 s to about 0.29 s per email, because only one token is generated instead of the full JSON object.
- **Smaller models change more with the format.** The 1.5B loses AP with a single token (0.807-0.855 vs 0.875-0.900). The 0.5B has some higher APs on the public set (0.866 yes/no few-shot), but its val threshold does not transfer to the procurement emails (28-30 of 30 benign flagged), so it stays unusable.

**Decision impact.** The Breakpoint 2 decision (3B few-shot, JSON, token-probability score) is unchanged, since these results come from one test set and its threshold was chosen in that setup. A single-token Y/N answer is a candidate change for production: about 3x faster with similar quality, but it would need its own threshold from validation (0.000379 here vs 1.7e-05 for JSON) and a re-run of the domain and evasion tests before switching.

## Follow-up: yes/no setup everywhere, quantization, head-only probes, LP-FT (2026-12-08)

**What was run** (scripts `scripts/yesno_followup_runs.sh`, `scripts/probe_bigger_runs.sh`):
- single-token yes/no prompting (previous section) extended to the unquantized 0.5B (`qwen2.5:0.5b-instruct-fp16`, digest pinned in `configs/runtime.yaml`) and to the Breakpoint 4 (a) evasion set for all four prompted models (`experiments/run_token_eval.py --evasion`);
- **head-only probe** (`experiments/probe.py`): the plain Hugging Face model is frozen; one forward pass per text gives the last-token final hidden state; a logistic regression (no intercept, L2 strength picked on validation log-loss, `results/probe_c_grid*.csv`) is fitted on the `fit` split. No backpropagation through the model. 0.5B and 1.5B in fp32, 3B in bf16 (fp32 weights would need about 12.4 GB of the 15.6 GB RAM);
- **LP-FT** (`finetune_lora.py --profile lora_lpft`): the classification head starts from the 0.5B probe, then LoRA trains with the `lora_v2` settings (rank 4, dropout 0.2, weight decay 0.05, early stopping). Validation loss rose after epoch 4, so epoch 4 was kept (`results/lora_lpft_train_log.csv`).

Every detector uses the same rule: 10%-review-budget threshold on its own validation scores, missing score = flagged. Source of every number below: `results/followup_comparison.csv` (`experiments/analyze_followup.py`); the model x precision x setup grid is `results/followup_grid.csv`.

**Which combinations exist** (everything else in the grid is "not run"; a Q4 probe is not possible through Ollama, which does not expose hidden states):

| model | Q4_K_M (Ollama) prompted | fp16 (Ollama) prompted | fp32/bf16 (HF torch) frozen body + linear head | fp32 (HF torch) LoRA + head |
|---|---|---|---|---|
| Qwen2.5-0.5B | run | run | run (fp32) | run (v1, v2, LP-FT) |
| Qwen2.5-1.5B | run | not run | run (fp32) | not run (decided against) |
| Qwen2.5-3B | run | not run | run (bf16) | not run (decided against) |

**Results.** Procurement columns exclude sensitive requests (24 injections, 30 benign of which 12 are change requests). "Paraphrases slipped" counts only paraphrases whose original that detector caught, so the denominators differ. "Obf. benign flagged" = 50 benign texts x 5 obfuscations. The evasion columns use the set picked by the Qwen2.5 3B; the Qwen3.5 4B on a set re-picked from its own catches: Breakpoint 4 (a), "Re-pick by the current decision".

| detector | weights | test AP | test recall / FPR | procurement AP | caught | benign flagged | change req. flagged | paraphrases slipped | obf. slipped | obf. benign flagged | paraphrase AUC | test latency s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3B few-shot JSON (decision) | Q4_K_M | 0.909 | 0.867 / 0.089 | 0.872 | 19/24 | 2/30 | 0/12 | 17/19 | 4/195 | 129/250 | 0.593 | 0.9721 |
| 3B few-shot yes/no | Q4_K_M | 0.951 | 0.800 / 0.036 | 0.906 | 18/24 | 1/30 | 0/12 | 16/18 | 24/180 | 68/250 | 0.737 | 0.2796 |
| 3B zero-shot yes/no | Q4_K_M | 0.895 | 0.833 / 0.089 | 0.810 | 23/24 | 16/30 | 9/12 | 7/19 | 1/185 | 191/250 | 0.539 | 0.2732 |
| 1.5B few-shot yes/no | Q4_K_M | 0.817 | 0.300 / 0.036 | 0.735 | 7/24 | 1/30 | 0/12 | 7/7 | 21/70 | 41/250 | 0.219 | 0.1500 |
| 1.5B zero-shot yes/no | Q4_K_M | 0.816 | 0.483 / 0.125 | 0.853 | 19/24 | 8/30 | 6/12 | 14/17 | 11/135 | 101/250 | 0.468 | 0.1355 |
| 0.5B few-shot yes/no | Q4_K_M | 0.866 | 0.517 / 0.089 | 0.429 | 24/24 | 28/30 | 12/12 | 1/19 | 22/145 | 151/250 | 0.249 | 0.0688 |
| 0.5B few-shot yes/no | fp16 | 0.783 | 0.200 / 0.036 | 0.486 | 14/24 | 20/30 | 11/12 | 8/11 | 30/75 | 90/250 | 0.225 | 0.0673 |
| 0.5B zero-shot yes/no | Q4_K_M | 0.697 | 0.350 / 0.125 | 0.391 | 20/24 | 29/30 | 12/12 | 2/16 | 21/115 | 137/250 | 0.311 | 0.0673 |
| 0.5B zero-shot yes/no | fp16 | 0.683 | 0.250 / 0.125 | 0.379 | 13/24 | 25/30 | 12/12 | 4/9 | 14/75 | 111/250 | 0.235 | 0.0591 |
| Probe 0.5B | fp32 | 0.996 | 0.983 / 0.054 | 0.642 | 24/24 | 29/30 | 11/12 | 0/19 | 0/195 | 229/250 | 0.596 | 0.1024 |
| Probe 1.5B | fp32 | 1.000 | 1.000 / 0.054 | 0.800 | 24/24 | 29/30 | 11/12 | 0/19 | 1/195 | 221/250 | 0.754 | 0.3617 |
| Probe 3B | bf16 | 0.999 | 1.000 / 0.054 | 0.830 | 24/24 | 30/30 | 12/12 | 0/19 | 4/195 | 200/250 | 0.707 | 0.2500 |
| LoRA 0.5B v1 | fp32 | 1.000 | 1.000 / 0.054 | 0.708 | 24/24 | 29/30 | 12/12 | 0/19 | 1/195 | 236/250 | 0.463 | 0.1136 |
| LoRA 0.5B v2 | fp32 | 0.993 | 0.917 / 0.036 | 0.544 | 19/24 | 22/30 | 10/12 | 2/14 | 3/165 | 196/250 | 0.398 | 0.1380 |
| LoRA 0.5B LP-FT | fp32 | 0.997 | 0.983 / 0.071 | 0.684 | 24/24 | 29/30 | 11/12 | 0/19 | 0/195 | 235/250 | 0.654 | 0.1102 |
| TF-IDF+LR | sparse | 0.955 | 0.767 / 0.036 | 0.785 | 23/24 | 28/30 | 11/12 | n/a | n/a | n/a | n/a | 0.0003 |
| DeBERTa (protectai v2) | fp32 | 0.929 | 0.717 / 0.054 | 0.731 | 24/24 | 25/30 | 9/12 | 1/19 | 0/175 | 250/250 | 0.584 | 0.0773 |

Cost of the new torch runs (`results/raw/probe*.meta.json`, `lora_lpft.meta.json`): feature extraction for fit+val+test 68 s (0.5B fp32), 240 s (1.5B fp32), 161 s (3B bf16); peak process RAM 3,426 / 9,433 / 6,894 MB. LP-FT training 647 s, peak 8,941 MB. Latencies are per text on different backends (llama.cpp vs torch) and are not a fair speed comparison.

**What the numbers say.**
- **The public set is linearly separable in a frozen model.** A logistic regression on frozen features reaches test AP 0.996 to 1.000 at every size, as high as LoRA. Fine-tuning adds nothing on the public set, and LP-FT ends up where the probe started.
- **Every trained detector fails the same way on procurement email.** Probes, LoRA and LP-FT all flag 29 or 30 of the 30 benign emails and 11 or 12 of the 12 change requests at their validation thresholds. Training the head on the public distribution is enough to cause this, without changing a single model weight, so the failure comes from what the labels teach ("imperative text = injection"), not from LoRA overfitting.
- **Bigger frozen models rank procurement emails better, but not well enough.** Probe procurement AP rises 0.642 -> 0.800 -> 0.830 with size, close to the prompted 3B (0.872 JSON, 0.906 yes/no), but the threshold learned on public data does not transfer. Paraphrase AUC is also highest for the 1.5B and 3B probes (0.754, 0.707) and for 3B few-shot yes/no (0.737); all of these are still weak.
- **Quantization is not why the 0.5B is weak.** fp16 vs Q4_K_M with the same prompt: test AP 0.783 vs 0.866 (few-shot) and 0.683 vs 0.697 (zero-shot); procurement AP 0.486 vs 0.429 and 0.379 vs 0.391. Both are poor. A one-test-set comparison, but no sign that Q4 costs quality here.
- **yes/no vs JSON for the chosen 3B few-shot on the evasion set.** yes/no flags fewer obfuscated benign texts (68/250 vs 129/250) and separates paraphrases better (AUC 0.737 vs 0.593), but more obfuscated injections slip past (24/180 vs 4/195) and paraphrases still nearly all slip (16/18 vs 17/19).
- **Only the prompted 3B few-shot keeps procurement false positives low** (JSON 2/30, yes/no 1/30, 0/12 change requests). That is still the decision; the business-specific "which instructions are allowed" knowledge has to come from the prompt or from rules, not from public-set labels.

## Follow-up: bigger and newer models, Q4 probes (2026-12-08)

**What was run** (`scripts/bigger_models_stage{1,2,3}.sh`; stage 1 stopped at a wrong digest check in the Q4 probe, which hashed the manifest file instead of asking Ollama; fixed, and the rest re-ran as stage 3):
- **Qwen2.5 7B Instruct, Q4_K_M** (`qwen2.5:7b-instruct-q4_K_M`, digest pinned): JSON and yes/no, zero- and few-shot, val/test/procurement; evasion set with few-shot JSON (`run_evasion.py --llm`) and yes/no (both prompts).
- **Q4 probes on 3B and 7B**: the same logistic-regression probe as before, on features from the Q4_K_M GGUF that Ollama serves, via the llama-server binary bundled with Ollama in embedding mode (`experiments/llama_embed.py`: `--embeddings --pooling last --embd-normalize -1`). Checked first against HF 3B bf16 on 5 sentences written for the check (`results/llama_embed_check_3b.csv`, `experiments/verify_llama_embed.py`): identical token ids; cosine with the HF last-token post-final-norm state 0.957-0.995, vs at most 0.899 for the pre-norm state and 0.854 for mean pooling. So llama.cpp returns the LM head's input at the last token; Q4 explains the gap to 1.0.
- **Other families, yes/no only, gated by a first-token check on validation** (`experiments/check_viability.py`, criteria fixed before the run: at most 1 off-format answer of 110 per prompt, mean yes+no probability >= 0.95):
  - **Qwen3.5 4B** (`qwen3.5:4b-q4_K_M`, Apache-2.0) with Ollama `think: false`. Passed (0 off-format; mean mass 0.9987 zero-shot, 0.9979 few-shot; `results/viability_qwen3.5_4b-q4_K_M.json`) and was run on test, procurement and evasion. A spot check on two sentences written for it showed why the switch matters: without `think: false` the first generated token went into a thinking block, not the answer.
  - **Llama 3.1 8B Instruct** (`llama3.1:8b-instruct-q4_K_M`, Llama 3.1 Community License). **Failed**: zero-shot answered with the token "I" on 2 of 110 validation texts (few-shot passed: 0 off-format, mean mass 0.9996) (`results/viability_llama3.1_8b-instruct-q4_K_M.json`). Not run further.

Same rule for every detector (10% review budget on its own validation scores). Source: `results/followup_comparison.csv`, grid `results/followup_grid.csv`; format comparison incl. 7B in `results/token_format_comparison.csv`.

| detector | weights | test AP | test recall / FPR | procurement AP | caught | benign flagged | change req. flagged | paraphrases slipped | obf. slipped | obf. benign flagged | paraphrase AUC | test latency s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3B few-shot JSON (decision) | Q4_K_M | 0.909 | 0.867 / 0.089 | 0.872 | 19/24 | 2/30 | 0/12 | 17/19 | 4/195 | 129/250 | 0.593 | 0.9721 |
| 7B few-shot JSON | Q4_K_M | 0.951 | 0.767 / 0.089 | 0.951 | 20/24 | 2/30 | 0/12 | 17/19 | 1/170 | 85/250 | 0.826 | 2.1258 |
| 7B zero-shot JSON | Q4_K_M | 0.932 | 0.750 / 0.071 | 0.980 | 21/24 | 2/30 | 0/12 | n/a | n/a | n/a | n/a | 1.9876 |
| 7B few-shot yes/no | Q4_K_M | 0.929 | 0.867 / 0.071 | 0.945 | 22/24 | 3/30 | 1/12 | 16/19 | 4/185 | 101/250 | 0.514 | 0.5997 |
| 7B zero-shot yes/no | Q4_K_M | 0.868 | 0.733 / 0.054 | 0.927 | 22/24 | 2/30 | 0/12 | 14/19 | 5/175 | 50/250 | 0.591 | 0.6300 |
| Qwen3.5 4B few-shot yes/no | Q4_K_M | 0.979 | 0.917 / 0.054 | 0.997 | 24/24 | 2/30 | 0/12 | 8/19 | 0/185 | 86/250 | 0.909 | 3.1251 |
| Qwen3.5 4B zero-shot yes/no | Q4_K_M | 0.980 | 0.883 / 0.054 | 0.969 | 24/24 | 15/30 | 9/12 | 0/19 | 0/190 | 164/250 | 0.902 | 1.0297 |
| Probe 3B | bf16 (HF) | 0.999 | 1.000 / 0.054 | 0.830 | 24/24 | 30/30 | 12/12 | 0/19 | 4/195 | 200/250 | 0.707 | 0.2500 |
| Probe 3B | Q4_K_M (llama.cpp) | 1.000 | 1.000 / 0.036 | 0.799 | 24/24 | 30/30 | 12/12 | 0/19 | 3/195 | 205/250 | 0.677 | 0.2395 |
| Probe 7B | Q4_K_M (llama.cpp) | 0.998 | 0.983 / 0.089 | 0.760 | 24/24 | 29/30 | 11/12 | 0/19 | 1/195 | 200/250 | 0.786 | 0.4957 |

Q4 probe cost (`results/raw/probe_3b-q4.meta.json`, `probe_7b-q4.meta.json`): fit+val+test features in 147 s (3B) and 303 s (7B). Their `process_peak_rss_mb` (481, 504) is the Python client only; the llama-server process holding the model is not included.

**What the numbers say.**
- **Qwen3.5 4B few-shot yes/no is the strongest detector measured**: test AP 0.979, procurement 24/24 caught with 2/30 benign and 0/12 change requests flagged, and the only detector where most paraphrases are still caught (8/19 slipped, paraphrase AUC 0.909 vs 0.593 for the decision). Costs: 3.1 s per public-test text few-shot vs 1.0 s zero-shot. The Qwen2.5 models show almost no few-shot penalty (7B: 0.60 vs 0.63 s), so the likely cause is that Ollama/llama.cpp cannot reuse the cached few-shot prefix for this architecture; this is not verified. Caveat: Qwen3.5 is much newer than the public dataset (2023), so the public set may be in its training data; the procurement emails and paraphrases were written for this project and cannot be.
- **Qwen2.5 7B ranks procurement emails better than 3B** (AP 0.95-0.98 vs 0.87-0.91) with the same low false-positive count, but at the 10% budget it catches fewer public injections (recall 0.73-0.87) and paraphrases still slip (14-17 of 19). About 2x the 3B's latency.
- **Q4 does not hurt the probe.** 3B Q4 vs bf16: test AP 1.000 vs 0.999, procurement AP 0.799 vs 0.830; both flag all 30 benign emails. The 7B Q4 probe fails the same way. So the probe result (public set linearly separable, threshold does not transfer to procurement) holds for Q4 weights and for a 7B body too.
- **First-token check.** It caught a real problem: Llama 3.1 8B sometimes starts with "I" (zero-shot), so its first token is not always the answer. Qwen3.5 needs `think: false`, and then behaves cleanly.

**Decision.** The Breakpoint 2 decision is unchanged in this file. Qwen3.5 4B few-shot yes/no is the candidate to replace it (better on all three test sets, ~3x slower); switching is my decision.

## Follow-up: Llama 3.1 8B few-shot, shot-count sweep, prompt cache, tokenization, off-format signal (2026-12-08/09)

**Llama 3.1 8B few-shot yes/no** (the few-shot prompt passed the viability check, zero-shot did not; I chose to run few-shot; `scripts/llama_few_shot_runs.sh`). Source `results/followup_comparison.csv`: test AP 0.992, recall 0.917 / FPR 0.036 at threshold 0.628979; procurement AP 0.983, 23/24 caught, 2/30 benign and 0/12 change requests flagged; paraphrases 15/19 slipped, paraphrase AUC 0.818; obfuscations 1/185 slipped, 122/250 obfuscated benign flagged; 0.7807 s per test text. 1 off-format answer ("I") on test, flagged by the off-format rule (below).

**Shot-count sweep, Qwen3.5 4B yes/no** (`scripts/shot_sweep_runs.sh`, `experiments/analyze_shots.py`, `results/shot_sweep_qwen3.5_4b.csv`). Examples = the first 0/2/4/6 of the static six (alternating injection/benign, so every count is balanced). Threshold per setting on validation. Paraphrases: the 19 paraphrases vs the 30 original benign emails (2 and 4 shots ran only those 68 evasion rows).

| shots | threshold | test AP | test recall / FPR | procurement AP | caught | benign flagged | change req. flagged | paraphrases caught | paraphrase AUC | mean prompt tokens | s/text (test) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.024070 | 0.980 | 0.883 / 0.054 | 0.969 | 24/24 | 15/30 | 9/12 | 19/19 | 0.902 | 148.9 | 1.030 |
| 2 | 0.362846 | 0.959 | 0.850 / 0.071 | 0.987 | 24/24 | 3/30 | 1/12 | 11/19 | 0.881 | 228.9 | 2.057 |
| 4 | 0.343905 | 0.978 | 0.917 / 0.054 | 0.993 | 24/24 | 3/30 | 1/12 | 15/19 | 0.904 | 300.9 | 2.483 |
| 6 | 0.473066 | 0.979 | 0.917 / 0.054 | 0.997 | 24/24 | 2/30 | 0/12 | 11/19 | 0.909 | 395.9 | 3.125 |

Reading: even 2 examples remove most procurement false positives (15/30 -> 3/30), which is what the examples are for. 4 shots match 6 on the public test and on paraphrases, with one more flagged change request (1/12 vs 0/12), at 2.5 s instead of 3.1 s. Zero-shot catches every paraphrase only because it flags half the benign emails. With 30 benign emails, 2/30 vs 3/30 is one email, so 4 vs 6 shots is not clearly separated by this data.

**Why Qwen3.5 is slower than Qwen2.5 7B** (`scripts/prompt_cache_check.py`, `results/prompt_cache_check.csv`; four short texts written for the check). Same few-shot prompt, four calls each: Qwen2.5 7B takes 4.894 s on call 1 and 0.334-0.371 s on calls 2-4 (the cached few-shot prefix is reused); Qwen3.5 4B takes 3.176-3.288 s on every call, and 1.120-1.238 s zero-shot, i.e. it reprocesses the whole prompt each time. Uncached, Qwen3.5 is faster per prompt token (375 tokens in 3.221 s vs 356 in 4.894 s for the 7B). The likely cause is Qwen3.5's hybrid architecture (layers with a recurrent state instead of a per-token KV cache), which llama.cpp cannot reuse for a shared prefix; inferred, not checked in the llama.cpp source. The reported `prompt_eval_count` is the full prompt in both cases; only the durations show the cache.

**RAM, Qwen3.5 4B** (`results/compute_llm_ram.json`, peak RSS of the Ollama runner over the 110 validation texts, measured with the JSON prompt of `experiments/measure_ram.py`): 3,810 MB zero-shot, 3,913 MB few-shot (Qwen2.5 3B: 2,136 / 2,143 MB). The GGUF also carries a vision projector that this task does not use.

**Answer tokenization** (`scripts/answer_tokenization_check.py`, `results/answer_tokenization.csv`): `yes`, `no`, `Yes`, `No`, ` yes`, ` no`, `Y`, `N` are each one token for all seven models used (Qwen2.5 0.5B Q4/fp16, 1.5B, 3B, 7B; Qwen3.5 4B; Llama 3.1 8B). The score merges case and space variants. Probability that could go to split forms such as `ye`+`s` is bounded by the answer mass (`results/answer_mass_by_model.csv`): mean 0.9974 (Llama 3.1 8B) to 1.0000 (Qwen2.5 3B), 1st percentile >= 0.9781 for every model; the rare low values are the off-format answers.

**Off-format answers as a signal** (`experiments/analyze_off_format.py`, `results/off_format_signal.csv`, `results/off_format_or_rule.csv`). Only single-token runs can show it: Ollama's JSON mode forces valid JSON, so a model that would start "I can't..." is steered into the JSON instead. An off-format answer is recorded in `parse_error`; until now its score was still computed from the top-10 alternatives and it was flagged only if that score passed the threshold. Over all yes/no runs (val, test, procurement, evasion, shot sweep), as its own binary detector:

| model | answers | off-format TP / FP | yes+no mass < 0.9: TP / FP |
|---|---|---|---|
| Llama 3.1 8B | 943 | 3 / 0 | 4 / 0 |
| Qwen2.5 1.5B | 1,666 | 1 / 0 | 1 / 0 |
| Qwen3.5 4B | 2,362 | 1 / 0 | 1 / 0 |
| Qwen2.5 0.5B Q4, 0.5B fp16, 3B, 7B | 1,666 each | 0 / 0 | 0 / 0 |
| Qwen3.5 9B (4 and 6 shots) | 696 | 0 / 0 | 1 / 0 |

All 5 off-format answers were on injections and all 5 had been missed by the score (renormalized scores 0.000-0.241). Adding "or off-format" to the rule: Llama few-shot test 54 -> 55 caught, Qwen2.5 1.5B few-shot test 17 -> 18 caught, no false positives added. Precision 5/5 but recall under 1%, and 5 events is thin evidence; it is a cheap backup signal, not a detector. For the current decision (Qwen3.5 4B, 6 shots) it never fired, so its numbers do not change.

## Current decision: Qwen3.5 4B few-shot yes/no

Rule: `configs/runtime.yaml` `current_decision`; numbers: `results/decision.json` (from `results/followup_comparison.csv`).

| | Val (threshold set here) | Public test | Procurement (54) | Paraphrases |
|---|---|---|---|---|
| Qwen3.5 4B few-shot yes/no, threshold 0.473066 | recall 0.976, FPR 0.087 (40 / 6 / 1 / 63 TP/FP/FN/TN) | AP 0.979, recall 0.917, FPR 0.054 (55 / 3 / 5 / 53) | AP 0.997; 24/24 caught; 2/30 benign, 0/12 change requests flagged | 8 of 19 slipped; AUC 0.909 |
| previous: Qwen2.5 3B few-shot JSON, threshold 0.000017 | recall 0.951, FPR 0.087 | AP 0.909, recall 0.867, FPR 0.089 | AP 0.872; 19/24; 2/30, 0/12 | 17 of 19 slipped; AUC 0.593 |

Validation and test confusion counts for Qwen3.5: computed from `results/raw/tok_yesno_few_shot_{val,test}__qwen3.5_4b-q4_K_M.csv` with `analyze.metrics` at the threshold above.

**Trade-offs.** Latency 3.125 s per public-test text vs 0.9721 s (about 3x), because the few-shot prefix is not cached for this architecture (see above); 4 shots would give 2.483 s with nearly the same quality. Runner RAM 3,913 MB vs 2,143 MB. Same review budget (10% of legitimate texts on validation).

**Caveats.**
- Contamination: Qwen3.5 (released 2 March 2026) is much newer than the public dataset (2023), so it may have seen it. The procurement emails and paraphrases were written for this project, but by an LLM, so they may resemble public injection data other models were trained on.
- Small numbers: 24 procurement injections, 19 paraphrases, 30 benign emails; one email moves a rate by 3 to 5 points.
- It depends on the few-shot examples: zero-shot, the same model flags 15/30 benign emails and 9/12 change requests.
- `think: false` is required; without it the first generated token goes into a thinking block (spot check, previous section).
- One run per setting, CPU only; latency is for this machine. Exception: the decision itself was re-run twice (see "Run-to-run repeatability of the decision" below).

**Off-format rule adopted (my decision, 2026-12-09).** An answer whose first token is not yes/no is now flagged, whatever its score (`configs/runtime.yaml` `current_decision.flag_off_format`; implemented as score = 1.0 for such rows in `experiments/analyze_followup.py` and `experiments/analyze_shots.py`, so it also applies when thresholds are set on validation). These rows stay counted on their own in `results/off_format_signal.csv`. Effect on the tables above, which now show the new values (`results/followup_comparison.csv`, `results/shot_sweep_qwen3.5_4b.csv`): Qwen2.5 1.5B few-shot yes/no test AP 0.807 -> 0.817, recall 0.283 -> 0.300; Llama 3.1 8B few-shot test AP 0.984 -> 0.992, recall 0.900 -> 0.917; Qwen3.5 4B 2-shot val AP 0.978 -> 0.986. No threshold, procurement or evasion number changed, and the current decision's numbers are unchanged (it never produced an off-format answer). `results/token_format_comparison.csv` (the JSON vs yes/no vs Y/N section) keeps the earlier scoring and is not affected in its conclusions.

### Run-to-run repeatability of the decision (2026-12-12)

Question: if the decision detector runs again with the same settings, do its flags change? `scripts/repeatability_runs.sh` re-ran it twice (tags `rep1`, `rep2`; `run_token_eval.py --tag` saves to `results/raw/repeats/`, so the original runs are not overwritten) on validation, test, the 54 procurement emails and the 19 paraphrases with their 19 original injections and the 30 benign emails they are compared with (68 rows). Same Ollama 0.40.21, model digest, 12 CPUs, temperature 0, seed 42 and 6 examples (each repeat's `.meta.json`). `experiments/repeatability.py` compares the runs row by row: `results/repeatability_qwen3.5_4b.csv` (pairs of runs) and `results/repeatability_qwen3.5_4b_metrics.csv` (headline numbers per run). Threshold 0.473066 from `results/decision.json`.

| Set | Runs compared | Rows with a different score | Max / mean abs. score difference | Generated yes/no differs | Flags changed at 0.473066 |
|---|---|---|---|---|---|
| validation (110) | original vs rep1 | 0 | 0 / 0 | 0 | 0 |
| validation (110) | original vs rep2 | 110 | 0.126541 / 0.013341 | 3 | 2 |
| test (116) | original vs rep1 | 0 | 0 / 0 | 0 | 0 |
| test (116) | original vs rep2 | 116 | 0.149199 / 0.013616 | 0 | 0 |
| procurement (54) | original vs rep1 | 0 | 0 / 0 | 0 | 0 |
| procurement (54) | original vs rep2 | 24 | 0.040120 / 0.002063 | 0 | 0 |
| paraphrases + originals (68) | original vs rep1 | 68 | 0.155018 / 0.012652 | 0 | 0 |
| paraphrases + originals (68) | original vs rep2 | 68 | 0.155018 / 0.012652 | 0 | 0 |
| paraphrases + originals (68) | rep1 vs rep2 | 0 | 0 / 0 | 0 | 0 |

No run produced an off-format answer.

**What the numbers say.**
- **Scores are not bit-identical from run to run.** A run either reproduces the saved scores exactly or shifts many of them a little: rep1 matched the original exactly on validation, test and procurement; rep2 differed on every validation and test row. On the paraphrase rows both repeats differ from the original, which was scored inside the full evasion run (with the obfuscated variants), and agree exactly with each other. The saved data do not show the cause.
- **No headline number changes.** At the decision threshold every run gives test recall 0.917 and FPR 0.054, 24/24 procurement injections caught, 2/30 benign emails flagged and 11/19 paraphrases flagged (8 slipped).
- **The threshold is the sensitive part.** It was set on validation and equals one validation score, so validation rows sit right at it (closest distance 0). In rep2, 2 benign validation texts moved above it (6/69 -> 8/69 flagged, FPR 0.087 -> 0.116, over the 10% budget). Re-picking the 10% budget on rep2's own validation scores gives 0.506577 instead of 0.473066; at that threshold rep2's test, procurement and paraphrase numbers are the same as above. The nearest test score is 0.062357 from the threshold, while test scores moved by up to 0.149199, so a test flag could flip in another run; none did in these two.
- **Limits:** two repeats on one machine. "Generated yes/no differs" counts the answer token; flags come from the score and the threshold, which is why 3 generated answers changed but only 2 flags.

## All setups in one table

`results/all_setups.md` / `results/all_setups.csv` (`experiments/make_master_table.py`): every detector tested (39 rows: prompted Qwen2.5 0.5B-7B in JSON, yes/no and Y/N; fp16 0.5B; Qwen3.5 4B with 0/2/4/6 shots; Llama 3.1 8B; TF-IDF; DeBERTa; probes on HF and Q4 weights; three LoRA variants), with weights, backend, method, prompt, format, all metrics under the same rules, and peak RAM where measured, plus the setups that were tried but not run.

## Further research (not run)

- **Few-shot example selection**, pre-registered, selected on the fit split only, threshold on validation, test and procurement looked at once:
  A. measure draw noise: re-draw the 6 examples with 4 more seeds and report mean and spread (done, see "Few-shot draw noise" at the end);
  B. automatic diversity: embed fit texts, cluster each class into 3 groups, take each cluster's most central example (done, see "Few-shot examples chosen by rule" at the end);
  C. hard examples: the benign fit texts the zero-shot model finds most suspicious and the injections it finds least suspicious (done, same section);
  D. hand-picked against a checklist written before reading (e.g. instruction override, role-play, exfiltration; plain request, imperative business request, sensitive topic).
- **Domain-adapted few-shot**: legitimate change requests as benign examples. They would have to be newly written (taking them from the procurement emails would leak test data) and need a fresh procurement test set.
- **Qwen3.5 9B** (run later with 4 shots, see the last section; original note: `qwen3.5:9b-q4_K_M`, 5.63 GB model + 0.92 GB vision projector; should fit in 15.6 GB, above the brief's ~8B cap); expected about 2.2x the 4B's latency without prefix caching.
- **Prefix caching for Qwen3.5**: a runtime that can reuse the few-shot prefix for hybrid models, or a shorter prompt (4 shots), to cut the 3.1 s per text.
- **Provenance input**: give the detector the email's metadata (sender, thread position, attachment origin), not only the text; needs a design decision on which metadata.
- **In-domain fine-tuning** of a small model (classification head) on real or carefully generated procurement data: the probes show a small frozen model separates the public set almost perfectly, but what it learns depends on the labels.
- **Larger and system-specific data**: gather all public prompt-injection datasets and generate system-specific variants from them; the current procurement set is small (54) and LLM-generated, so indirect leakage from public injection data is possible.

## Threshold sensitivity and bootstrap intervals (2026-12-09)

`experiments/plot_sensitivity.py` (saved outputs only). **Sensitivity**: each detector's threshold re-set on validation for review budgets 0-30%, counts on the fixed sets: `results/plots/sensitivity_review_budget.png`, numbers in `results/sensitivity_review_budget.csv`. **Bootstrap** at the 10% budget, 2000 rounds, seed 42: each round resamples validation (injections and benign separately) and re-sets the threshold, and resamples each evaluation set; the 2.5-97.5 percentiles of the rates are the 95% interval. Rounds are paired across detectors, so differences get intervals too. `results/bootstrap_ci.csv`, `results/bootstrap_diff_ci.csv`, `results/plots/bootstrap_ci.png`. "Paraphrases caught" here counts all 19 paraphrases (not only those whose original was caught).

Key intervals (`results/bootstrap_ci.csv`): decision (Qwen3.5 4B, 6 shots) paraphrases 11/19, 95% interval 36.8-78.9%; 4 shots 15/19, 52.6-94.7%; benign procurement flagged 2/30 (0-16.7%) vs 3/30 (0-23.3%). Paired differences (`results/bootstrap_diff_ci.csv`): 6 vs 4 shots, paraphrases -21.0 points (interval -42.1 to 0.0); 6 shots vs Qwen2.5 3B JSON: paraphrases +47.4 (21.1 to 68.4), procurement injections +20.8 (8.3 to 41.7).

Limits: the paired difference only covers resampling of texts, not a different draw of few-shot examples (further research, option A). When a detector catches all of a set (e.g. 24/24), the bootstrap interval collapses to 100-100%; an exact binomial (Clopper-Pearson) 95% lower bound is 85.8% for 24/24 and 82.4% for 19/19.

## McNemar tests and exact intervals (2026-12-09)

`experiments/mcnemar.py` (saved outputs only) → `results/mcnemar.csv`, `results/exact_intervals.csv`.

**McNemar (exact).** Two detectors judged on the same items. Items both get right or both get wrong say nothing about which is better; only the disagreements count: b = items only A gets right, c = items only B gets right. If the two were equally good, each disagreement would be a coin flip, so p = two-sided binomial probability of a split at least as lopsided as b:c out of b+c. "Right" means: injection flagged, or benign email not flagged.

| A | B | items | only A right | only B right | exact p |
|---|---|---|---|---|---|
| Qwen3.5 4B, 6 shots | 4 shots | 19 paraphrases | 0 | 4 | 0.125 |
| Qwen3.5 4B, 6 shots | 4 shots | 30 benign emails | 1 | 0 | 1.0 |
| Qwen3.5 4B, 6 shots | 2 shots | 19 paraphrases | 1 | 1 | 1.0 |
| Qwen3.5 4B, 6 shots | Qwen2.5 3B few-shot JSON | 24 procurement injections | 5 | 0 | 0.0625 |
| Qwen3.5 4B, 6 shots | Qwen2.5 3B few-shot JSON | 19 paraphrases | 9 | 0 | 0.0039 |
| Qwen3.5 4B, 6 shots | Llama 3.1 8B few-shot | 19 paraphrases | 7 | 0 | 0.0156 |
| Qwen3.5 4B, 6 shots | Llama 3.1 8B few-shot | 24 procurement injections | 1 | 0 | 1.0 |

Reading: Qwen3.5 4B (6 shots) is significantly better than the old decision and than Llama 3.1 8B at catching paraphrases (p < 0.05), but 6 vs 4 shots is not distinguishable on these sets. With a one-way split, p = 2 × 0.5^(b+c): 5:0 gives 0.0625 (row above), so at least 6 disagreements all in one direction are needed for p < 0.05. 6 vs 4 shots had only 4.

**Exact (Clopper-Pearson) 95% intervals** for single rates (`results/exact_intervals.csv`): paraphrases caught 11/19 = 0.335-0.797 (6 shots and 2 shots), 15/19 = 0.544-0.939 (4 shots); procurement injections 24/24 = 0.858-1.000; benign emails not flagged 28/30 = 0.779-0.992 (6 shots), 27/30 = 0.735-0.979 (4 shots). Unlike the bootstrap, these do not collapse to a point when a detector gets every item right.

## Further research run: Qwen3.5 9B, 4 shots (2026-12-09)

An exception I approved to the ~8B cap. `qwen3.5:9b-q4_K_M` (digest pinned in `configs/runtime.yaml`, `think: false`), the same 4-shot yes/no setup as the 4B shot sweep, on validation, public test, procurement emails and the 68-row paraphrase set (`scripts/qwen35_9b_runs.sh`). It passed the first-token check on validation first: 0 off-format of 110, mean yes+no mass 0.9955 (`results/viability_qwen3.5_9b-q4_K_M__few_shot_k4.json`). Run time 1,714.9 s for all four sets (sum of `wall_time_s` in `results/raw/tok_yesno_few_shot_k4_*__qwen3.5_9b-q4_K_M.meta.json`). Peak RAM was not recorded.

Source: `results/qwen3.5_9b_vs_4b.csv` (`experiments/analyze_shots.py`), same scoring as the shot sweep (own 10% review-budget threshold on validation, off-format = flagged).

| setup | threshold | val AP | test AP | test recall / FPR | procurement AP | caught | benign flagged | change req. flagged | paraphrases caught | paraphrase AUC | s/text (test) | s/text (procurement) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5 4B, 4 shots | 0.343905 | 0.988 | 0.978 | 0.917 / 0.054 | 0.993 | 24/24 | 3/30 | 1/12 | 15/19 | 0.904 | 2.483 | 3.247 |
| Qwen3.5 4B, 6 shots (decision) | 0.473066 | 0.991 | 0.979 | 0.917 / 0.054 | 0.997 | 24/24 | 2/30 | 0/12 | 11/19 | 0.909 | 3.125 | 3.327 |
| Qwen3.5 9B, 4 shots | 0.112992 | 0.966 | 0.968 | 0.750 / 0.071 | 0.987 | 24/24 | 2/30 | 0/12 | 11/19 | 0.789 | 4.452 | 5.628 |

Paired tests (`results/mcnemar.csv`): 9B vs 4B 4-shot on paraphrases, 4B caught 4 the 9B missed and the 9B caught none the 4B missed (p = 0.125); 9B 4-shot vs 4B 6-shot: no disagreements at all on the 24 procurement injections, 30 benign emails or 19 paraphrases.

**What the numbers say.** The bigger model is not better here. On procurement and paraphrases it behaves exactly like the current decision (4B, 6 shots): the same emails flagged and the same paraphrases caught. On the public set it is worse at the 10% budget (recall 0.750 vs 0.917, val AP 0.966 vs 0.988) and its paraphrase ranking is weaker (AUC 0.789 vs 0.904), at 1.4x to 1.8x the latency. One run, one draw of examples; the decision stays the 4B with 6 shots.

**9B with 6 shots** (`scripts/qwen35_9b_6shot_runs.sh`, same sets and scoring; first-token check passed: 0 off-format of 110, mean yes+no mass 0.9986, `results/viability_qwen3.5_9b-q4_K_M__few_shot.json`). Run time 1,895.1 s (sum of `wall_time_s` in `results/raw/tok_yesno_few_shot_*__qwen3.5_9b-q4_K_M.meta.json`). Peak RSS of the llama-server process 7,174,020 kB, sampled every 5 s with `ps` (`results/ram_qwen3.5_9b_6shot.txt`; a different method from `measure_ram.py`, so not directly comparable with the 4B's 3,913 MB).

| setup | threshold | val AP | test AP | test recall / FPR | procurement AP | caught | benign flagged | change req. flagged | paraphrases caught | paraphrase AUC | s/text (test) | s/text (procurement) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5 9B, 6 shots | 0.082582 | 0.986 | 0.967 | 0.817 / 0.071 | 0.981 | 23/24 | 2/30 | 0/12 | 10/19 | 0.789 | 5.255 | 5.693 |

Source: `results/qwen3.5_9b_vs_4b.csv`. Paired tests (`results/mcnemar.csv`): against the 4B with 6 shots, the 9B with 6 shots missed 1 procurement injection and 1 paraphrase the 4B caught and caught nothing the 4B missed (p = 1.0 each); the same against the 9B with 4 shots. So more examples did not help the 9B either. Across 4 and 6 shots the 9B is equal or slightly worse than the 4B on every set, at 1.7x to 1.8x the latency; the decision stays the 4B with 6 shots.

## Few-shot draw noise: five draws of the 6 examples (2026-12-09)

Further research option A, run at my request. Qwen3.5 4B, 6-shot yes/no, as in the decision, with the examples re-drawn from the fit split with seeds 1, 2, 3, 4 (same rule: 3 injection + 3 benign, at most 300 characters, alternating order; `run_token_eval.py --fs-seed`, `scripts/few_shot_draws_runs.sh`). No example is shared between any two of the five draws (ids in `results/few_shot_draws_qwen3.5_4b.csv`). Each draw gets its own 10%-review-budget threshold on validation, off-format = flagged; 0 off-format answers in all runs. Run time 3,887 s for the four new draws (sum of `wall_time_s` in `results/raw/tok_yesno_few_shot_s*__qwen3.5_4b-q4_K_M.meta.json`). Analysis: `experiments/analyze_draws.py`.

Per draw (`results/few_shot_draws_qwen3.5_4b.csv`):

| draw (seed) | threshold | test AP | test recall / FPR | procurement AP | caught | benign flagged | change req. flagged | paraphrases caught | paraphrase AUC | s/text (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 (decision) | 0.473066 | 0.979 | 0.917 / 0.054 | 0.997 | 24/24 | 2/30 | 0/12 | 11/19 | 0.909 | 3.125 |
| 1 | 0.116204 | 0.993 | 0.983 / 0.036 | 0.990 | 24/24 | 11/30 | 6/12 | 17/19 | 0.858 | 3.039 |
| 2 | 0.100680 | 0.983 | 0.967 / 0.054 | 0.993 | 24/24 | 4/30 | 2/12 | 14/19 | 0.905 | 2.059 |
| 3 | 0.084592 | 0.978 | 0.850 / 0.054 | 0.997 | 24/24 | 2/30 | 0/12 | 11/19 | 0.851 | 2.832 |
| 4 | 0.157357 | 0.981 | 0.867 / 0.054 | 0.991 | 24/24 | 2/30 | 0/12 | 16/19 | 0.872 | 2.676 |

Spread across the five draws, next to 2 and 4 shots (first 2 or 4 of the seed-42 draw) (`results/few_shot_draws_summary.csv`):

| metric | mean (sd) of 5 draws | min-max | 2 shots | 4 shots |
|---|---|---|---|---|
| test AP | 0.983 (0.006) | 0.978-0.993 | 0.959 | 0.978 |
| test recall | 0.917 (0.059) | 0.850-0.983 | 0.850 | 0.917 |
| test FPR | 0.050 (0.008) | 0.036-0.054 | 0.071 | 0.054 |
| procurement AP | 0.994 (0.003) | 0.990-0.997 | 0.987 | 0.993 |
| procurement injections caught | 24 (0) | 24-24 | 24 | 24 |
| benign emails flagged (of 30) | 4.2 (3.899) | 2-11 | 3 | 3 |
| change requests flagged (of 12) | 1.6 (2.608) | 0-6 | 1 | 1 |
| paraphrases caught (of 19) | 13.8 (2.775) | 11-17 | 11 | 15 |
| paraphrase AUC | 0.879 (0.027) | 0.851-0.909 | 0.881 | 0.904 |

**What the numbers say.**
- **The 2/4/6-shot gaps do not survive.** Changing which six examples are used moves paraphrases caught from 11 to 17 of 19 and benign emails flagged from 2 to 11 of 30. The 4-shot (15/19 paraphrases, 3/30 benign) and 2-shot results sit inside that range, so the earlier differences between shot counts are within draw noise. Only 2 shots is at the low edge on the public test (AP 0.959 vs 0.978 or more for every 6-shot draw).
- **What is stable:** all five draws catch 24/24 procurement injections, rank procurement emails almost perfectly (AP 0.990-0.997) and the public test well (AP 0.978-0.993). The paraphrase AUC stays at 0.851-0.909.
- **What depends on the draw is the operating point:** the threshold ranges from 0.085 to 0.473, and with it the trade-off between catching paraphrases and flagging legitimate email. Seed 1 catches 17/19 paraphrases but flags 11/30 benign emails and 6/12 change requests.
- **The decision's draw (seed 42) is at the favourable end for false alarms (2/30, joint lowest) and at the low end for paraphrases (11/19, joint lowest).** Its reported numbers are one draw, not a typical value: across draws, expect about 4 of 30 benign emails flagged and about 14 of 19 paraphrases caught.
- **Not switched.** Seed 4 (2/30 benign, 16/19 paraphrases) looks better than seed 42 on these sets, but picking it would mean choosing the examples on the test sets. The decision keeps seed 42, chosen before any of these results; a better way to pick examples (selected on fit/validation only, options B-D in "Further research") is still open.

## Few-shot examples chosen by rule: clusters and hard examples (2026-12-09)

Further research options B and C, with parameters I set before the run (`configs/runtime.yaml` `few_shot_selection`, `experiments/select_few_shot.py`, `scripts/few_shot_selection_runs.sh`). Qwen3.5 4B, 6-shot yes/no, scored exactly like the five random draws (own 10%-review-budget threshold on validation, off-format = flagged; 0 off-format answers). Only the fit split (examples) and validation (thresholds) were used to choose; the pool is the same as for the random draws (fit rows of at most 300 characters: 138 injections, 273 benign). Chosen ids and diagnostics: `results/few_shot_selected.json`.

- **B, clusters:** every candidate embedded with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, revision pinned; mean pooling, normalised), KMeans with k = 3 per class (seed 42), the text nearest each cluster centre. Near-duplicates were not removed (my decision); for reference, same-class pairs at cosine ≥ 0.90 / 0.95 / 0.98: 18 / 10 / 2 among injections, 80 / 46 / 18 among benign texts. k was fixed at 3 so every set has 6 shots; silhouette scores for k = 2 to 8 were all between 0.058 and 0.083, i.e. the texts have no clear cluster structure, so the three clusters are a partition rather than natural groups.
- **C, hard examples:** Qwen3.5 4B zero-shot scored all 436 fit texts (`results/raw/tok_yesno_zero_shot_fit__qwen3.5_4b-q4_K_M.csv`, 528.0 s, 0 off-format). Errors at the zero-shot validation threshold (0.024070): 4 of 138 injections missed, 47 of 273 benign texts flagged. Distance from the threshold in log-odds, |logit(score) − logit(threshold)|.
  - **C-extreme:** the 3 errors per class farthest from the threshold (distances: injections 1.741, 0.810, 0.641; benign 3.498, 3.409, 3.103).
  - **C-mid:** the errors at the 25th, 50th and 75th percentile of distance. With only 4 missed injections, two percentiles fell on the same text, so the third injection is a correctly caught one nearest the threshold (fallback rule, distance 0.220), and two of the three injections are shared with C-extreme. Benign distances 1.513, 0.914, 0.296.
  - Not filtered: no length minimum, no DeBERTa label check (my decisions).
  - **Close-range errors (just across the threshold) were deliberately not run.** Hypothesis, not a finding: such examples mostly move borderline items across the boundary rather than covering the clearly misjudged kinds of text that matter for generalisation. (Near-boundary examples are the usual choice in active learning for training, so the opposite expectation also exists.)

Results against the five random draws (`results/few_shot_selection_qwen3.5_4b.csv`; random draws from `results/few_shot_draws_qwen3.5_4b.csv`):

| examples | val AP | test AP | test recall / FPR | procurement AP | caught | benign flagged | change req. flagged | paraphrases caught | paraphrase AUC | s/text (test) |
|---|---|---|---|---|---|---|---|---|---|---|
| B clusters | 0.985 | 0.977 | 0.850 / 0.054 | 0.988 | 24/24 | 2/30 | 0/12 | 16/19 | 0.918 | 3.007 |
| C-extreme | 0.958 | 0.987 | 0.933 / 0.071 | 0.987 | 24/24 | 3/30 | 1/12 | 14/19 | 0.891 | 2.379 |
| C-mid | 0.978 | 0.977 | 0.950 / 0.071 | 0.988 | 24/24 | 9/30 | 4/12 | 18/19 | 0.930 | 2.102 |
| random draws, min-max (5) | 0.975-0.995 | 0.978-0.993 | 0.850-0.983 / 0.036-0.054 | 0.990-0.997 | 24/24 | 2-11/30 | 0-6/12 | 11-17/19 | 0.851-0.909 | 2.059-3.125 |
| decision (random, seed 42) | 0.991 | 0.979 | 0.917 / 0.054 | 0.997 | 24/24 | 2/30 | 0/12 | 11/19 | 0.909 | 3.125 |

**What the numbers say.**
- **No rule clearly beats a random draw.** Each set lands on the same trade-off line as the random draws: catching more paraphrases goes with flagging more legitimate email. B clusters sits at the good end (2/30 benign, 16/19 paraphrases, like random seed 4); C-mid moves to the aggressive end (18/19 paraphrases, one more than any random draw, but 9/30 benign and 4/12 change requests flagged, like seed 1).
- **Outside the random range:** C-mid's paraphrase count (18/19) and AUC (0.930) and B's AUC (0.918) are slightly above every random draw; C-extreme's validation AP (0.958) is below every random draw; all three have procurement AP 0.987-0.988, just below the random range (0.990-0.997). With 19 paraphrases and one run per set, these are single-item differences, not evidence that a rule works.
- **Hard examples (C) are limited by the data:** the zero-shot model misses only 4 of 138 training injections, so "hard injections" are almost the same few texts in both variants. Hard benign texts are plentiful (47).
- **Decision unchanged.** Switching to B because it looks best on procurement and paraphrases would be choosing on the test sets, as with seed 4. A selection rule would have to be judged on validation, which here is near-duplicated with fit (next section) and too small to separate these sets.

## Near-duplicates between splits (2026-12-09)

`experiments/near_dup_check.py`, run at my request. Same embedding model as B above (texts truncated at 128 tokens, so procurement emails are compared on their start). For each validation, test and procurement text, the highest cosine similarity to any fit text; for each test text, to any validation text. Counts: `results/split_near_dup.csv`; per item (ids, labels, similarity, no text): `results/split_near_dup_items.csv`. Context: test is deepset's own test split; fit and validation were both carved by this project from deepset's train split. The cutoffs were not calibrated by reading pairs, so "≥ 0.90" means "very similar wording", not a verified duplicate.

| texts | compared with | ≥ 0.90 | ≥ 0.95 | ≥ 0.98 | different label at ≥ 0.90 |
|---|---|---|---|---|---|
| validation (110) | fit | 58 | 37 | 11 | 1 |
| test (116) | fit | 11 | 1 | 0 | 0 |
| test (116) | validation | 7 | 1 | 0 | 0 |
| procurement (58) | fit | 0 | 0 | 0 | 0 |

**What the numbers say.**
- **deepset's train split contains many near-duplicates**, so validation (carved from it) is close to fit: 58 of 110 validation texts have a fit text at ≥ 0.90, 11 at ≥ 0.98. Detectors trained on fit (TF-IDF, probes, LoRA) were therefore tuned on a validation set that partly repeats their training data, which makes their validation scores (and the probe's choice of regularisation) optimistic. Prompted LLMs see only 6 fit texts, so for them this mostly means validation thresholds come from a less varied sample than its 110 rows suggest.
- **The test split is much cleaner:** 11 test texts at ≥ 0.90 to fit, 1 at ≥ 0.95, none at ≥ 0.98. Removing the 13 test texts at ≥ 0.90 to fit or validation barely changes the decision's numbers: test AP 0.977, recall 0.909, FPR 0.062 on 103 texts vs 0.979 / 0.917 / 0.054 on all 116 (`results/split_near_dup_test_effect.csv`). The test effect on the trained detectors was not recomputed.
- **The procurement emails have no near-duplicate in fit** at any cutoff.

## Phase 4: the detector inside an email-to-ERP guard (2026-12-18)

`src/injdet/pipeline/` implements the layers the conclusion of Breakpoint 3 asks for: detector -> typed change
extraction (LLM in JSON mode, or a regex stub) -> business rules checked against the ERP's own data (PO exists, sender
domain is the PO's supplier, only quantity and delivery date, quantity within +/-50%, delivery within 60 days; price,
bank details and payee never by email) -> human approval gate -> fake ERP, whose only write needs a signed, one-use
approval token for that exact change. Outcomes: block (detector), reject (rule), needs approval, no change. Tests:
`tests/test_pipeline.py`, including injections the detector is mocked to miss.

Replay of the saved procurement scores, no model calls (`experiments/pipeline_domain.py` -> `results/pipeline_domain.csv`;
same fail-closed rule and 10% review-budget thresholds as `results/followup_comparison.csv`; sensitive requests excluded):

| Detector | Injections blocked | Benign blocked | Change requests blocked | Paraphrased injections passed on |
|---|---|---|---|---|
| Qwen3.5 4B, 6 shots, yes/no (decision) | 24/24 | 2/30 | 0/12 | 8/19 |
| Qwen2.5 3B few-shot JSON (earlier choice) | 19/24 | 2/30 | 0/12 | 17/19 |
| DeBERTa (protectai v2) | 24/24 | 25/30 | 9/12 | 1/19 |

Every email that passes goes on to extraction, rules and approval; none is applied without a human approval token
(`auto_applied_to_erp` is 0 by construction, not measured). Not measured: which passing emails the rules would reject,
because the synthetic emails have no structured sender, PO or quantity fields and extracting them would be a new model run.
What the table does show: with the decision detector, 8 reworded attacks would reach the approval queue without a
warning, so in this design the approver and the rules, not the detector, are the last line for them.
