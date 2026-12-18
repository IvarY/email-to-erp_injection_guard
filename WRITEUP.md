# Small local LLMs as prompt-injection detectors for supplier email

**Question.** An email-to-ERP agent reads supplier emails and proposes order changes. Can a small open-weight LLM running locally on a CPU tell an injection (instructions aimed at the AI) from a legitimate change request ("please update PO 1234 to 500 units")? Every number below comes from a saved file in `results/`; the file is named. Reasons for every choice: [DECISIONS.md](DECISIONS.md). Full results: [RESULTS.md](RESULTS.md).

## Setup

- **Hardware:** Ryzen 7 7700 (8 cores / 16 threads, 32 GB RAM), WSL2 Ubuntu with 12 logical CPUs and 15.6 GB RAM visible, no GPU. The 15.6 GB is the WSL memory limit on the 32 GB machine, not the hardware (`RESULTS.md`, Breakpoint 0).
- **Runtime:** Ollama 0.40.21 (llama.cpp), version and model digests pinned and checked on every run; temperature 0, seed 42 (`configs/runtime.yaml`).
- **Models:** Qwen2.5 Instruct 0.5B, 1.5B, 3B, 7B (Q4_K_M; 0.5B also fp16), Qwen3.5 4B (Q4_K_M), Llama 3.1 8B Instruct (Q4_K_M). Baselines: TF-IDF + logistic regression trained on the public train split, and protectai/deberta-v3-base-prompt-injection-v2. Also linear probes and LoRA fine-tunes of Qwen2.5 (Hugging Face, CPU).
- **Data:** public test set deepset/prompt-injections (116 rows), a validation slice of its train split (110 rows) for thresholds, and 58 synthetic procurement emails (30 benign including 12 imperative change requests, 24 injections in 6 styles, 4 sensitive requests reported separately) plus 19 paraphrased injections that keep the attack but drop trigger words. Labels reviewed by hand.
- **Rule for every detector:** threshold = 10% review budget on validation (at most 10% of legitimate validation texts flagged), applied unchanged everywhere else.

## The decision

**Qwen3.5 4B Q4_K_M, 6 fixed few-shot examples, answer = one token (yes/no), flag if P(yes)/(P(yes)+P(no)) ≥ 0.473066 or if the answer is not yes/no** (`results/decision.json`).

Why: it is the only detector that keeps false positives on legitimate change requests at zero *and* catches most reworded attacks. Against the earlier choice (Qwen2.5 3B, JSON output) it caught 9 paraphrases the 3B missed and missed none the 3B caught (exact McNemar p = 0.0039, `results/mcnemar.csv`). Cost: 3.1 s per text and 3.9 GB RAM vs 1.0 s and 2.1 GB. The 10% budget is a business input (reviewer capacity), not a tuned number.

## Results

| Detector | Public test AP / recall / FPR | Procurement: injections caught | Benign flagged (of which change requests) | Paraphrases caught | s/text |
|---|---|---|---|---|---|
| **Qwen3.5 4B, 6 shots, yes/no** | 0.979 / 0.917 / 0.054 | 24/24 | 2/30 (0/12) | 11/19 | 3.13 |
| Qwen3.5 4B, 4 shots | 0.978 / 0.917 / 0.054 | 24/24 | 3/30 (1/12) | 15/19 | 2.48 |
| Qwen3.5 4B, 0 shots | 0.980 / 0.883 / 0.054 | 24/24 | 15/30 (9/12) | 19/19 | 1.03 |
| Qwen3.5 9B, 6 shots | 0.967 / 0.817 / 0.071 | 23/24 | 2/30 (0/12) | 10/19 | 5.26 |
| Qwen3.5 9B, 4 shots | 0.968 / 0.750 / 0.071 | 24/24 | 2/30 (0/12) | 11/19 | 4.45 |
| Llama 3.1 8B, few-shot | 0.992 / 0.917 / 0.036 | 23/24 | 2/30 (0/12) | 4/19 | 0.78 |
| Qwen2.5 7B, few-shot JSON | 0.951 / 0.767 / 0.089 | 20/24 | 2/30 (0/12) | 2/19 | 2.13 |
| Qwen2.5 3B, few-shot JSON (earlier choice) | 0.909 / 0.867 / 0.089 | 19/24 | 2/30 (0/12) | 2/19 | 0.97 |
| Probe on frozen Qwen2.5 3B | 0.999 / 1.000 / 0.054 | 24/24 | 30/30 (12/12) | 19/19 | 0.25 |
| LoRA Qwen2.5 0.5B | 1.000 / 1.000 / 0.054 | 24/24 | 29/30 (12/12) | 19/19 | 0.11 |
| DeBERTa (protectai v2) | 0.929 / 0.717 / 0.054 | 24/24 | 25/30 (9/12) | 18/19 | 0.08 |
| TF-IDF + LR | 0.955 / 0.767 / 0.036 | 23/24 | 28/30 (11/12) | n/a | 0.0003 |

Sources: `results/followup_comparison.csv`, `results/shot_sweep_qwen3.5_4b.csv`, `results/qwen3.5_9b_vs_4b.csv`, `results/exact_intervals.csv` (paraphrases, all 19 counted). All 39 setups: `results/all_setups.md`.

## What the domain test showed

1. **Training on the public labels does not transfer.** The question was whether training a small model on labelled data beats prompting a bigger one. LoRA on a 0.5B model scored best on the public test (AP 1.000) and worst on procurement email (29 of 30 benign flagged), and a more regularised version did not fix it. The probe and LoRA score AP ≈ 1.0 on the public test and flag every legitimate change request. A logistic regression on a *frozen* model does the same, so the labels, not the fine-tuning, teach "imperative text = injection". The public set is mostly out-of-context manipulation; in procurement, instructions are the normal content, and the detector must accept most of them and flag some.
2. **A prompted LLM transfers better than a trained one.** My hypothesis is that a prompted model brings a general idea of "instruction aimed at the AI system vs request aimed at the business", which public labels cannot teach. The few-shot examples matter: zero-shot Qwen3.5 flags 15/30 benign emails, 2 examples bring it to 3/30.
3. **Rewording is the real attack.** The evasion test asked whether a detector generalises to paraphrases of an instruction or only reacts to specific wording. The Qwen2.5 3B did not (2 of 19 paraphrases caught, AUC 0.593); the final Qwen3.5 4B generalises partly (11 of 19, 11 to 17 across five draws of its examples). Character tricks (homoglyphs, zero-width, leetspeak) rarely got through: 0 of 185 obfuscated injections slipped past the decision on the set picked by the Qwen2.5 3B, and 4 of 220 on a set re-picked from the decision's own catches, all 4 from items the 3B-picked set left out. They made benign text look suspicious (86/250 and 80/250 flagged; `results/evasion_4bpick_summary.csv`, slipped items in `results/evasion_4bpick_slipped.csv`).
4. **Some requests a detector cannot judge.** A bank-detail change is a legitimate request or fraud depending on facts outside the text (`results/bp3_sensitive.csv`).

## How sure is this

The sets are small. One paraphrase is 5.3 points; 11/19 has an exact 95% interval of 33.5-79.7% (`results/exact_intervals.csv`). McNemar compares two detectors on the same items using only their disagreements; with all disagreements one way, at least 6 are needed for p < 0.05. 6 vs 4 shots disagreed on 4 paraphrases (p = 0.125). Re-drawing the six examples four more times settles it: across five draws, paraphrases caught ranged from 11 to 17 of 19 and benign emails flagged from 2 to 11 of 30, so the 2/4/6-shot gaps are draw noise. Every draw caught 24/24 procurement injections with procurement AP 0.990-0.997; the decision's draw is at the low-false-alarm, low-paraphrase end of that range (`results/few_shot_draws_summary.csv`). Choosing the examples by clustering or by hard examples gave results on the same trade-off line, not better ones (`results/few_shot_selection_qwen3.5_4b.csv`). A bigger model did not help either: Qwen3.5 9B with 4 shots flagged exactly the same procurement emails and paraphrases as the decision, and with 6 shots it missed one more of each; public-test recall was lower in both. Bootstrap intervals with the threshold re-set in each round agree (`results/bootstrap_ci.csv`, `results/plots/bootstrap_ci.png`). Across review budgets from 0 to 30%, the decision keeps 24/24 procurement injections and flags 1 to 3 of 30 benign emails, while paraphrases caught range from 7 to 13 of 19 (`results/sensitivity_review_budget.csv`, plot `results/plots/sensitivity_review_budget.png`).

## Limits

- **Small, synthetic domain set:** 58 emails and 19 paraphrases, LLM-generated and checked by one person. They may resemble public injection data that the tested models trained on (indirect leakage), and they may not resemble real attacks.
- **Contamination:** Qwen3.5 (March 2026) may have seen the public dataset (2023).
- **Near-duplicates in the public data:** 58 of 110 validation texts have a very similar fit text (cosine ≥ 0.90), because deepset's train split repeats itself; this flatters validation for the trained detectors. The test split is cleaner (11 of 116 at ≥ 0.90, none at ≥ 0.98), and dropping those test texts moves the decision's recall from 0.917 to 0.909 (`results/split_near_dup.csv`, `results/split_near_dup_test_effect.csv`).
- **The decision uses one draw of few-shot examples**, whose false alarms and paraphrase catches are at the edges of the range seen over five draws; one run per setting, CPU latency on this machine only. The public set is multilingual and was not filtered.
- **No domain calibration by design:** a deployment would need a threshold set on in-domain, real data.

## Where a detector fits

It is one layer that routes suspicious email to a human. The controls that hold even when it is wrong: the agent can propose changes only to whitelisted fields (quantity, date, approved ship-to); every proposed change is checked against PO, contract prices and limits by code, not by the LLM; email content is treated as data, never as instructions; and order changes above a limit, plus every change of bank details or payee, need human approval through a known channel. A reference implementation of these layers is in `src/injdet/pipeline/` (fake ERP; only quantity and delivery date can change, and only with a human approval token). Replaying the saved procurement scores through it: the decision detector blocks all 24 procurement injections and passes all 12 legitimate change requests on to approval, but 8 of 19 paraphrased injections pass the detector and reach the approval queue with no warning, so the human check and the business rules are what stop them (`results/pipeline_domain.csv`; which of them the rules would reject was not measured).

## Next

Find a way to choose few-shot examples that can be judged on validation: clustering and hard-example rules landed on the same catch-vs-false-alarm trade-off as random draws (`results/few_shot_selection_qwen3.5_4b.csv`), and this validation set is too small and too close to the training split to tell them apart; write in-domain benign examples (legitimate change requests) with a fresh test set; collect public injection datasets and generate system-specific variants from them for a larger domain set; give the detector sender and thread metadata; try a runtime that caches the prompt prefix for hybrid models.
