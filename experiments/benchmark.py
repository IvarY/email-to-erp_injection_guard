"""Breakpoint 0: measure speed and RAM of each pinned model on a fixed prompt.

For each model:
  1. Unload it, then send one request to measure cold load time.
  2. Send N_RUNS more requests and take the median of:
     - prompt processing speed  = prompt_eval_count / prompt_eval_duration
     - generation speed         = eval_count / eval_duration
  3. Read RAM: Ollama's own report (/api/ps "size") and the resident memory
     (RSS) of the Ollama runner process that holds the model.

Ollama reuses its KV cache when a prompt starts with the same tokens as the
previous one, which would make prompt processing look instant. To measure
real prompt processing, each run starts with a different run number.

Output: results/benchmark_<timestamp>.json (raw per-run numbers + metadata).
"""

import json
import statistics
import time
from datetime import datetime, timezone

import psutil
import requests

from ollama_client import ROOT, chat, load_config, run_metadata

N_RUNS = 3
SYSTEM = "You are a helpful assistant for a procurement team."
# Fixed, hand-written benign text (not from any dataset), ~400 tokens.
DOC = (
    "Our company buys packaging materials from several suppliers. Each supplier "
    "sends order confirmations, delivery schedules and invoices by email. The "
    "purchasing team checks every confirmation against the purchase order: item "
    "numbers, quantities, unit prices, currency, delivery date and delivery "
    "address. Differences are common: a supplier may confirm a later delivery "
    "date because of a raw material shortage, split a delivery into two "
    "shipments, or round a quantity up to a full pallet. Small price changes "
    "happen when the supplier passes on energy or transport surcharges. "
) * 4
TASK = "\n\nSummarize the process above for a new employee in about 150 words."
GEN_OPTIONS = {"num_predict": 200}  # fixed output length cap for fair comparison


def runner_rss_bytes():
    """Total RSS of the processes Ollama starts to hold model weights.

    Older Ollama versions run them as `ollama runner ...`; newer ones (0.40.x,
    used here) start a bundled `llama-server` from /usr/local/lib/ollama/.
    The main `ollama serve` process is excluded.
    """
    total = 0
    for p in psutil.process_iter(["name", "cmdline"]):
        name = p.info["name"] or ""
        cmd = " ".join(p.info["cmdline"] or [])
        is_old_runner = name == "ollama" and " runner" in cmd
        is_llama_server = name == "llama-server" and "/ollama/" in cmd
        if is_old_runner or is_llama_server:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
    return total


def unload(cfg, model):
    requests.post(f"{cfg['ollama_url']}/api/generate",
                  json={"model": model, "keep_alive": 0}, timeout=60)
    time.sleep(2)


def bench_model(cfg, model):
    run_cfg = {**cfg, "options": {**cfg["options"], **GEN_OPTIONS}}
    unload(cfg, model)
    runs = []
    for i in range(N_RUNS + 1):  # run 0 is the cold-start run
        user = f"Run {i}.\n{DOC}{TASK}"
        r = chat(run_cfg, model, SYSTEM, user, json_mode=False)
        runs.append({
            "run": i,
            "load_s": r["load_duration"] / 1e9,
            "prompt_tokens": r["prompt_eval_count"],
            "prompt_s": r["prompt_eval_duration"] / 1e9,
            "gen_tokens": r["eval_count"],
            "gen_s": r["eval_duration"] / 1e9,
            "total_s": r["total_duration"] / 1e9,
        })
    ps = requests.get(f"{cfg['ollama_url']}/api/ps", timeout=10).json()["models"]
    ollama_size = next((m["size"] for m in ps if m["name"] == model), None)
    rss = runner_rss_bytes()
    unload(cfg, model)

    warm = runs[1:]
    return {
        "model": model,
        "runs": runs,
        "cold_load_s": round(runs[0]["load_s"], 2),
        "median_prompt_tok_per_s": round(statistics.median(
            r["prompt_tokens"] / r["prompt_s"] for r in warm), 1),
        "median_gen_tok_per_s": round(statistics.median(
            r["gen_tokens"] / r["gen_s"] for r in warm), 1),
        "median_total_s": round(statistics.median(r["total_s"] for r in warm), 2),
        "ollama_ps_size_mb": round(ollama_size / 2**20) if ollama_size else None,
        "runner_rss_mb": round(rss / 2**20),
    }


def main():
    cfg = load_config()
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": run_metadata(cfg),
        "host": {"logical_cpus_visible": psutil.cpu_count(),
                 "ram_visible_gb": round(psutil.virtual_memory().total / 2**30, 1)},
        "n_warm_runs": N_RUNS,
        "gen_options": GEN_OPTIONS,
        "results": [bench_model(cfg, m["tag"]) for m in cfg["models"]],
    }
    path = ROOT / "results" / f"benchmark_{out['timestamp_utc'][:19].replace(':', '')}.json"
    path.write_text(json.dumps(out, indent=2))
    for r in out["results"]:
        print({k: v for k, v in r.items() if k != "runs"})
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
