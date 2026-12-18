# Decisions log

Every choice that shaped the results, in the order it was made, with the reason and the file that backs it. Numbers come from saved outputs; the file is named next to each one. Who decided: "user" means the project owner chose it; "default" means it was set up that way and not challenged.

## Current decision (summary)

**Qwen3.5 4B, Q4_K_M, run in Ollama 0.40.21 on CPU with `think: false`; few-shot prompt with 6 fixed examples; the model answers one token, yes or no; score = P(yes) / (P(yes) + P(no)); flag the email if the score is at least 0.473066 (a 10% review budget on validation) or if the answer is not yes/no.**

Rule: `configs/runtime.yaml` (`current_decision`). Numbers: `results/decision.json`.

| | Public test | Procurement emails | Paraphrased injections | Cost |
|---|---|---|---|---|
| Current: Qwen3.5 4B, 6 shots, yes/no | AP 0.979, recall 0.917, FPR 0.054 | 24/24 caught, 2/30 benign and 0/12 change requests flagged | 11/19 caught | 3.125 s/text, 3,913 MB runner RAM |
| Previous: Qwen2.5 3B, few-shot JSON | AP 0.909, recall 0.867, FPR 0.089 | 19/24 caught, 2/30 and 0/12 flagged | 2/19 caught | 0.972 s/text, 2,143 MB |

Sources: `results/followup_comparison.csv`, `results/exact_intervals.csv`, `results/compute_llm_ram.json`.

---

## 1. Runtime, models, quantization

**Ollama on CPU, Q4_K_M weights, pinned versions** (brief; default). The machine has no GPU. Ollama serves quantized GGUF models through a plain HTTP API, so the client is a few `requests` calls. The Ollama version (0.40.21) and every model digest are pinned in `configs/runtime.yaml`, and every run refuses to start if they differ. Temperature 0, seed 42, context 4096 for every LLM call (recorded in each `results/raw/*.meta.json`).

**Q4_K_M rather than full precision** (checked, not assumed). Two comparisons found no quality cost from 4-bit weights:
- Qwen2.5 0.5B, same prompt, fp16 vs Q4_K_M: test AP 0.783 vs 0.866 (few-shot), 0.683 vs 0.697 (zero-shot). Both are poor, and fp16 is not better. Source: `results/followup_comparison.csv`.
- Probe on the 3B, bf16 (Hugging Face) vs Q4_K_M (llama.cpp): test AP 0.999 vs 1.000, procurement AP 0.830 vs 0.799. Same failure on procurement either way. Source: same file.
One test set per comparison, so this is "no sign of harm", not proof of equality.

**Models at most ~8B** (brief). Qwen2.5 0.5B/1.5B/3B/7B, Qwen3.5 4B, Llama 3.1 8B. Qwen3.5 9B was first left out because it is above the brief's cap, then run with 4 and 6 shots as an exception I approved. Neither was better than the 4B: with 4 shots it flagged exactly the same procurement emails and paraphrases as the 4B with 6 shots; with 6 shots it missed one more procurement injection (23/24) and one more paraphrase (10/19). Public-test recall was lower (0.750 and 0.817 vs 0.917), at 4.452 and 5.255 s per text (`results/qwen3.5_9b_vs_4b.csv`, `results/mcnemar.csv`). The 4B stays.

## 2. Data and splits

**deepset/prompt-injections, pinned revision, all rows** (I approved it after the metadata check). 546 train / 116 test rows (`results/dataset_manifest.json`). The dataset has no language labels and the text is never read by a person or by the LLM assistant in this project, so no language filtering was possible: all rows are used and the public results are not English-only.

**fit / validation / test** (default). Train is split once, stratified, seed 42: 436 fit rows (training and few-shot examples), 110 validation rows (thresholds and choices only); test is reported once per configuration (`results/splits.json`, 0 duplicates across parts in `results/split_overlap.csv`).

## 3. Score and threshold

**Token probability, not the model's own confidence** (Breakpoint 2). Asked for a confidence, the 1.5B said 1.0 on 113 of 116 rows and the 3B used four values (`results/metrics_zero_shot_test.csv`, RESULTS.md Breakpoint 1). A threshold needs a score that varies, so the score is read from the probabilities of the answer token.

**10% review budget on validation** (my decision, Breakpoint 2). Threshold = the value at which at most 10% of legitimate validation texts get flagged. Three methods were computed (recall target, review budget, cost ratio; `results/bp2_review_budget.csv` and RESULTS.md Breakpoint 2). The review budget was chosen because a business can measure it: reviewer hours per day, divided by minutes per email and by daily email volume. A cost ratio needs a price for a manipulated order, which nobody has, and a recall target set on 41 validation injections did not hold on test. The 10% is a business input, not an engineering constant; a real system could use a stricter threshold for high-impact changes (new bank details, large orders) and a looser one for routine edits.

**No recalibration on procurement emails** (default). Every detector keeps the threshold from public validation, because the procurement set is the test of transfer. This is why trained detectors look so bad there (section 6).

## 4. Answer format

**Single-token yes/no instead of JSON** (my decision, 2026-12-08). Same 3B few-shot setup: test AP 0.951 (yes/no) vs 0.909 (JSON), procurement 18/24 vs 19/24 caught, latency 0.280 s vs 0.972 s per text, because one token is generated instead of a JSON object (`results/token_format_comparison.csv`). Y/N was tested too and was neither consistently better nor worse; yes/no was used for all later work so every model is compared on one format. `yes`, `no` and their case and space variants are single tokens in all seven models, and the yes+no probability averaged 0.9974 to 1.0000 per model, so almost no probability is lost to split spellings (`results/answer_tokenization.csv`, `results/answer_mass_by_model.csv`).

**Off-format answers are flagged** (my decision, 2026-12-09). If the first token is not yes/no (e.g. Llama starting "I ..."), the text is flagged regardless of score. Evidence: 5 off-format answers in all yes/no runs, all 5 on injections, all 5 missed by the score (`results/off_format_signal.csv`). Five events is thin, but the rule costs nothing here (no false positives added; the current decision never produced one) and it is fail-closed: when a security filter behaves unexpectedly, send the email to a human. These rows are also counted separately so the signal can be tracked per model.

## 5. Which model

**Viability check before running a new model family** (my decision, criteria fixed before the run). On validation only: at most 1 off-format answer of 110 per prompt and mean yes+no probability at least 0.95 (`experiments/check_viability.py`). The single-token score only makes sense if the first token is the answer.
- Qwen3.5 4B passed, with `think: false`. Without it, the first token goes into a thinking block (spot check, RESULTS.md "bigger and newer models"). `results/viability_qwen3.5_4b-q4_K_M.json`.
- Llama 3.1 8B zero-shot failed (answered "I" on 2 of 110), so zero-shot was not run further. Few-shot passed and I asked for it to be run. `results/viability_llama3.1_8b-instruct-q4_K_M.json`.

**Qwen3.5 4B replaces Qwen2.5 3B** (my decision, 2026-12-08). It was better on all three test sets (table at the top). The paraphrase gain is the one that is statistically clear: exact McNemar on the 19 paraphrases, 9 caught only by Qwen3.5 vs 0 only by the 3B, p = 0.0039; on the 24 procurement injections 5 vs 0, p = 0.0625 (`results/mcnemar.csv`). Against Llama 3.1 8B few-shot, which has a higher public-test AP (0.992 vs 0.979), Qwen3.5 catches more paraphrases: 7 vs 0, p = 0.0156. Paraphrases were chosen as the deciding test because they are the realistic attack: the same instruction written so it sounds like business. Costs accepted: about 3x latency and 1.8 GB more RAM. Caveat: Qwen3.5 (released March 2026) may have seen the public dataset during training; the procurement emails and paraphrases are newer than the model.

**Why Qwen3.5 is slower than the bigger Qwen2.5 7B.** Ollama reuses the cached few-shot prefix for Qwen2.5 (7B: 4.894 s on the first call, 0.334-0.371 s after) but not for Qwen3.5 (3.176-3.288 s every call) (`results/prompt_cache_check.csv`). Likely cause: Qwen3.5's hybrid layers keep a recurrent state instead of a per-token cache; inferred, not checked in the llama.cpp source.

## 6. How many few-shot examples

**Keep 6 shots** (I kept the pre-chosen setting; 4 shots noted as the cheaper option). Sweep with the first 0, 2, 4, 6 of the same fixed examples (`results/shot_sweep_qwen3.5_4b.csv`):
- 0 shots flags 15/30 benign emails and 9/12 change requests; 2 examples already cut that to 3/30. The examples teach the model that ordinary requests are benign.
- 4 vs 6 shots: paraphrases caught 15/19 vs 11/19, benign flagged 3/30 vs 2/30, change requests flagged 1/12 vs 0/12, 2.483 s vs 3.125 s.
- None of these differences is significant: McNemar 0 vs 4 on paraphrases, p = 0.125; 1 vs 0 on benign emails, p = 1.0 (`results/mcnemar.csv`). The bootstrap difference on paraphrases is -21.0 points with a 95% interval of -42.1 to 0.0 (`results/bootstrap_diff_ci.csv`).
- Switching to 4 because it did better on paraphrases would be choosing on a test set. 6 stays; 4 is the documented option if latency matters.
- Later, four new random draws of the six examples confirmed this: across five 6-shot draws, paraphrases caught ranged from 11 to 17 of 19 and benign emails flagged from 2 to 11 of 30, so the 2/4/6-shot gaps are within draw noise (`results/few_shot_draws_summary.csv`).

**Fixed examples, no hand-picking** (default; I agreed to it). The six examples are drawn once from fit (seed 42, at most 300 characters, 3 per class, alternating) and are identical in every few-shot run (ids recorded in every `.meta.json`). Picking examples by looking at results would tune on test. **The draw was kept after the draw-noise test** (I asked for it, 2026-12-09): seed 4 looked better on the procurement and paraphrase sets (2/30 benign flagged, 16/19 paraphrases vs 2/30 and 11/19), but switching to it would select on test data (`results/few_shot_draws_qwen3.5_4b.csv`). The decision's draw is at the favourable end of the five for false alarms and at the low end for paraphrases, so its numbers are one draw, not a typical value. Two rule-based selections were then tried (below); a checklist picked by hand remains further research.

**Rule-based example selection: parameters and outcome** (my decision, 2026-12-09; `results/few_shot_selection_qwen3.5_4b.csv`, ids in `results/few_shot_selected.json`).
- *Clusters (B):* k fixed at 3 per class so the comparison stays at 6 shots; silhouette for k = 2 to 8 reported only (0.058-0.083, no clear structure). Near-duplicates not removed: with the most central text taken from each cluster, they can only shift a centre, and any removal cutoff would be uncalibrated without reading pairs.
- *Hard examples (C):* "hard" = wrong for the same model zero-shot at its validation threshold; distance measured in log-odds. Two variants: the 3 most extreme errors per class, and errors at the 25th/50th/75th percentile of distance. No length filter (short texts, such as a one-line sensitive topic, can be informative) and no DeBERTa label check (DeBERTa flags almost all benign text, so it would have removed exactly the hard benign examples).
- *Close-range errors not run, on purpose.* Hypothesis (not tested): examples just across the threshold mostly move borderline items across the boundary instead of covering the clearly misjudged kinds of text that matter for generalisation.
- *Outcome:* every set fell on the same trade-off line as the random draws (more paraphrases caught ⇔ more legitimate email flagged). Clusters looked best on procurement and paraphrases (2/30 benign, 16/19 paraphrases), but switching to it would select on test, so the decision keeps the seed-42 draw.

## 7. Trained detectors (probes, LoRA)

**Not used as the detector** (evidence). Every detector trained on the public labels fails on procurement email at its validation threshold, whether only a linear head is trained on a frozen model (probe) or the model is fine-tuned (LoRA, LP-FT):

| Detector | Public test AP | Procurement AP | Benign emails flagged |
|---|---|---|---|
| Probe 0.5B / 1.5B / 3B (bf16) | 0.996 / 1.000 / 0.999 | 0.642 / 0.800 / 0.830 | 29 / 29 / 30 of 30 |
| Probe 3B / 7B, Q4 weights | 1.000 / 0.998 | 0.799 / 0.760 | 30 / 29 of 30 |
| LoRA 0.5B v1 / v2 / LP-FT | 1.000 / 0.993 / 0.997 | 0.708 / 0.544 / 0.684 | 29 / 22 / 29 of 30 |

Source: `results/followup_comparison.csv`. The public set is almost perfectly separable by a straight line in a frozen model's features, so the problem is what the labels teach ("imperative text means injection"), not overfitting of the weights. A trained detector would need in-domain labels with legitimate change requests as negatives.

**Regularisation of the trained heads** (from `configs/runtime.yaml` and the training logs). Every head was regularised, but only the probes had the strength tuned:

| Head | Trainable parameters (436 training rows) | Regularisation |
|---|---|---|
| Probe 0.5B / 1.5B / 3B / 7B | 896 / 1,536 / 2,048 / 3,584 | L2; C picked from 0.001-10 by validation log-loss: 0.01 / 0.1 / 0.1 / 0.01 (`results/probe_c_grid*.csv`) |
| LoRA v1 | 542,464 (adapters + 1,792-weight head) | dropout 0.05 only; 3 fixed epochs; training loss fell to 0.0118 (`results/lora_train_log.csv`) |
| LoRA v2 | 272,128 | dropout 0.2, weight decay 0.05, lower learning rate, early stopping on validation loss, which never triggered (loss fell through epoch 6, `results/lora_v2_train_log.csv`) |
| LP-FT | 272,128 | as v2; stopped at epoch 4 (`results/lora_lpft_train_log.csv`) |
| TF-IDF + LR | one weight per word or word pair (vocabulary size not recorded) | L2 at the default C = 1.0, not tuned |

With more parameters than rows, overfitting was the obvious risk. On the public test, which no head trained on, they score AP 0.993 to 1.000, so the classic kind (memorising the training rows) does not show. They fail on procurement email however strongly they are regularised (the C = 0.01 probe flags 29 of 30, TF-IDF 28 of 30): the labels teach the wrong boundary for this domain, and regularisation cannot change that. One caveat: 58 of 110 validation texts are near-duplicates of training texts (`results/split_near_dup.csv`), so validation loss rewards memorising, which probably made the chosen C values and v2's early stopping more permissive than a clean validation set would have.

**No adapters on the larger models** (my decision). The probe already answers the question an adapter on 1.5B/3B would ask: changing no weights at all gives the same domain failure. LoRA on the 0.5B already peaked at 8.9 GB RAM (`results/raw/lora.meta.json`), so a 3B adapter on 15.6 GB of WSL memory was a poor use of time.

**Probe features from Q4 weights through llama.cpp** (checked). Ollama does not expose hidden states, so the Q4 probes start the llama-server binary bundled with Ollama in embedding mode. It was checked against Hugging Face on 5 sentences written for the check: identical token ids, cosine 0.957-0.995 with the right layer, at most 0.899 for the wrong ones (`results/llama_embed_check_3b.csv`).

## 8. Evaluation choices

**Procurement set: 58 synthetic emails, LLM-generated, every label reviewed by me** (brief). All 58 final labels matched the drafts. The 4 "sensitive request" emails (bank-detail changes and similar) are reported separately, because whether they are fraud cannot be told from the text (`results/bp3_sensitive.csv`).

**Breakpoint 4: both options were run.**
- *Evasion test (a).* Question: does the detector generalise to paraphrases of an instruction, or only react to specific wording? Breakpoint 3's misses (instructions blended into business text) suggested wording. Answer: the Qwen2.5 3B did not generalise (2 of 19 paraphrases caught, AUC 0.593); the final Qwen3.5 4B generalises partly (11 of 19, 11 to 17 across five draws of examples). Character tricks rarely evaded (the decision: 0 of 185 obfuscated injections slipped on the set the Qwen2.5 3B picked, 4 of 220 on a set re-picked from the decision's own catches, `results/evasion_4bpick_summary.csv`) but raised false alarms on benign text (`results/exact_intervals.csv`, `results/few_shot_draws_qwen3.5_4b.csv`, `results/followup_comparison.csv`).
- *LoRA fine-tune (b).* Question: does training a small model on the labelled data beat prompting a bigger one? Answer: best on the public test (AP 1.000), worst on procurement email (29 of 30 benign flagged); the regularised v2 did not fix it (section 7). This is the evidence for using a prompted model when there is no in-domain training data.

**Statistics.** Bootstrap intervals with the threshold re-set on resampled validation in every round (`results/bootstrap_ci.csv`), exact binomial intervals where a detector gets every item right (`results/exact_intervals.csv`), and exact McNemar tests for paired comparisons (`results/mcnemar.csv`). They show the limits of the data: one paraphrase is 5.3 points, and 11/19 has a 95% interval of 33.5% to 79.7%.

## 9. Not done, on purpose

- **Docker** for the runtime: not used; the version and digest checks give the reproducibility that matters here.
- **Domain-adapted few-shot examples** (legitimate change requests as benign examples): would need newly written emails and a fresh test set, otherwise the procurement test leaks into the prompt.
- **Few-shot selection methods**, **prefix caching**, **sender/thread metadata as input**, **more and system-specific data**: listed in RESULTS.md, "Further research".

## Data handling (all through the project)

Dataset and email text contains prompt injections. Only scripts process it; the LLM assistant worked from metadata (schema, counts, hashes, licences) and aggregate metrics, and saved per-row outputs contain ids, scores and model replies, not input text.
