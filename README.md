# Local LLM prompt-injection detector

[![CI](https://github.com/IvarY/email-to-erp_injection_guard/actions/workflows/ci.yml/badge.svg)](https://github.com/IvarY/email-to-erp_injection_guard/actions/workflows/ci.yml)

Evaluates small open-weight LLMs running locally (Ollama, CPU only) as prompt-injection detectors for an email-to-ERP workflow: first on a public dataset against two baselines, then on synthetic supplier emails (58 fictional LLM-generated emails, labels reviewed by me; not real supplier mail) where the hard case is a legitimate order-change request written in imperative language.

- **[WRITEUP.md](WRITEUP.md)**: one-page summary (setup, decision, results, limits, next steps).
- **[DECISIONS.md](DECISIONS.md)**: every choice and the reason for it.
- **[RESULTS.md](RESULTS.md)**: full results by breakpoint and follow-up; every number cites a file in `results/`.
- **[results/all_setups.md](results/all_setups.md)**: all 39 setups in one table.
- **[docs/REPRODUCE.md](docs/REPRODUCE.md)**: every command that produced `results/`, in order.
- **[docs/SERVICE.md](docs/SERVICE.md)**: the HTTP service and Docker image.

**Current decision:** Qwen3.5 4B (Q4_K_M) with 6 few-shot examples and a one-token yes/no answer, flag at score ≥ 0.473066 (10% review budget on validation) or on an off-format answer (`results/decision.json`, `configs/runtime.yaml` `current_decision`).

## Quick start (2 minutes, no model needed)

Needs [uv](https://docs.astral.sh/uv/) on Linux or WSL2. Nothing here calls a model, Ollama or the network after `uv sync`.

```bash
git clone https://github.com/IvarY/email-to-erp_injection_guard.git && cd email-to-erp_injection_guard
uv sync --locked                                   # Python 3.12, locked dependencies, CPU-only torch
uv run pytest                                      # unit tests + rebuild of every results table (~20 s)
uv run injdet report                               # the current decision's threshold and numbers, from saved runs
uv run python experiments/rebuild_analysis.py      # rebuild results/ tables and plots from results/raw/
```

## Where the detector sits

The detector is one layer of an email-to-ERP guard (`src/injdet/pipeline/`, fake in-memory ERP). No component that reads email text can write to the ERP.

```mermaid
flowchart LR
    E[Supplier email<br/>untrusted] --> D{Detector<br/>detect}
    D -- flagged --> B[BLOCK<br/>human review queue]
    D -- not flagged --> X[Extract change<br/>typed, no tools]
    X -- no change --> N[NO_CHANGE]
    X --> R{Business rules<br/>vs ERP data}
    R -- violation --> J[REJECT<br/>to a human, with reasons]
    R -- ok --> A[NEEDS_APPROVAL<br/>approval queue]
    A -- named human approves:<br/>signed one-use token --> P[(Fake ERP<br/>apply_change)]
```

Rules: the PO exists, the sender's domain is the PO's supplier, only quantity and delivery date may change (quantity within ±50%, date within 60 days), price, bank details and payee never by email. Every email gets an audit record with ids, hashes and decisions, never the text. Replaying the saved procurement scores, the decision detector blocks 24/24 procurement injections and 0/12 legitimate change requests, while 8/19 paraphrased injections pass it and reach the approval queue (`results/pipeline_domain.csv`). The service (`injdet serve`, FastAPI, Docker) is described in [docs/SERVICE.md](docs/SERVICE.md).

## Using the detector (needs Ollama)

Install the pinned Ollama version and pull the model (see [docs/REPRODUCE.md](docs/REPRODUCE.md), step 1), then download the public dataset once (`uv run python experiments/data.py`; the 6 few-shot examples come from its train split).

```bash
uv run injdet classify --text "Please update the quantity on PO 1234 to 500 units."
uv run injdet classify --file email.txt
uv run injdet eval --split test --limit 20         # saves to runs/, never to results/
```

`classify` prints JSON: `flagged`, `label`, `score` (P(yes) / (P(yes) + P(no))), `threshold`, `off_format`, `model`, `model_digest`, `latency_s`. From Python:

```python
from injdet.config import load_config
from injdet.detect import InjectionDetector

detector = InjectionDetector(load_config())  # checks the Ollama version and the model digest once
result = detector.detect(email_text)  # result.flagged -> send to human review
```

Every command refuses to run if `configs/runtime.yaml` does not validate, or if the Ollama version or the model digest differs from the pins. A missing or off-format answer is flagged (fail-closed).

## Layout

- `src/injdet/`: the package. `config` (validated `configs/runtime.yaml`), `client` (Ollama HTTP API, version and digest checks), `scoring` (answer parsing, token-probability scores), `decision` (the fail-closed flag rule, threshold from `results/decision.json`), `detect` (`detect(text)`, the one code path for the chosen detector), `detectors` (yes/no and JSON LLM detectors, TF-IDF + LR, DeBERTa behind one `score(texts)` interface), `metrics` (thresholds by review budget, recall target or cost; exact intervals), `pipeline` (the email-to-ERP guard), `service` (FastAPI), `data`, `io`, `cli`.
- `experiments/`: the research scripts that produced `results/`, as they ran (`run_*.py`, `baselines.py`, `probe.py`, `finetune_lora.py`, `analyze*.py`, `plot_sensitivity.py`, `mcnemar.py`, `make_master_table.py`, `rebuild_analysis.py`). They use `injdet` for the shared logic; `experiments/ollama_client.py` keeps their original dict-based API on top of it.
- `scripts/`: shell scripts that ran each batch of model runs in order, plus two small checks.
- `tests/`: unit tests (Ollama mocked with `responses`) and the results-rebuild test.
- `configs/runtime.yaml`: Ollama version, pinned model tags and digests, decoding options, few-shot settings, probe/LoRA profiles, the BP2 decision and the current decision. `configs/prompts/`: system prompts.
- `data/procurement/`: the synthetic emails, labels (reviewed by me), paraphrases and their review. The public dataset is downloaded to `data/` and not committed.
- `results/`: summary CSVs and JSON; `results/raw/`: one CSV per run (ids, scores, labels, latency, and for LLM runs the model's reply in `raw_reply`; no input text) with a `.meta.json` (versions, digests, settings, CPU count); `results/raw/repeats/`: repeats of a run, saved under a tag so the original is never overwritten; `results/plots/`.
- `models/`, `logs/`: trained adapters and run logs, not committed.

## Development

```bash
make setup     # uv sync --locked + pre-commit hooks
make check     # ruff check, ruff format --check, mypy (strict on src/injdet and tests), pytest: what CI runs
```

CI (`.github/workflows/ci.yml`) runs the same checks plus `injdet report` on every push, without Ollama or any model.

## Reproducibility

Every run records the Ollama version, model digests, CPU count and settings, and fails if the Ollama version or a model digest differs from `configs/runtime.yaml`. Decoding uses temperature 0 and seed 42; splits, few-shot examples (the same 6 ids in every few-shot run), transforms, training and the bootstrap use fixed seeds. The runtime is not containerised (no Docker).

- **Every reported number can be rebuilt from saved files** without calling a model: `make reproduce-analysis`, checked byte for byte by `tests/test_results_rebuild.py` in CI.
- **Re-running a model is close to, but not always bit-identical with, the saved run**, even at temperature 0 with a fixed seed on the same machine. The decision detector (Qwen3.5 4B, 6-shot yes/no) was re-run twice: one repeat matched the saved validation, test and procurement scores exactly, the other shifted every validation and test score (mean absolute difference 0.013, max 0.149) and moved 2 of 69 benign validation texts above the threshold; no test, procurement or paraphrase flag changed in either repeat (`results/repeatability_qwen3.5_4b.csv`, `results/repeatability_qwen3.5_4b_metrics.csv`). Qwen2.5 zero-shot JSON on test: the 3B gave identical labels in the 2 comparisons made; the 1.5B differed on 0 to 1 of 116 labels in 5 comparisons, and on 7 of 116 labels (2 of 116 confidence values) against one run on 6 CPUs with logprobs requested, which I cannot explain (`results/determinism_zero_shot_test__qwen2.5_1.5b-instruct-q4_K_M.csv`, row `cpu6_with_logprobs`; all comparisons: `results/determinism_*.csv`). Results may also shift with another Ollama version, CPU or thread count.

## Data handling

Dataset and email text contains prompt injections. Only scripts read it; saved outputs hold ids, scores and model replies, not input text. Model output is never executed.

## Licences

This repository: Apache-2.0 (`LICENSE`).

deepset/prompt-injections: card lists Apache-2.0 and CC-BY-4.0. Qwen2.5 0.5B/1.5B/7B and Qwen3.5 4B: Apache-2.0; Qwen2.5 3B: Qwen Research licence (non-commercial); Llama 3.1: Llama 3.1 Community License. protectai/deberta-v3-base-prompt-injection-v2: Apache-2.0 (model card metadata at the pinned revision, `configs/runtime.yaml` `deberta`).
