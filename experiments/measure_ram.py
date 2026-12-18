"""Peak RAM of the Ollama runner for each LLM configuration (Breakpoint 2).

The prediction runs (run_eval.py) did not record memory. This script repeats
the classification over the validation split for each model x prompt, with
the model unloaded first so the runner process starts fresh, and then reads
the runner's peak resident memory (VmHWM in /proc/<pid>/status).
Predictions are NOT saved; this pass only measures memory.

Output: results/compute_llm_ram.json
"""

import json
import os
import time
from datetime import datetime, timezone

import psutil
import requests

from classify import classify
from data import load_eval_split
from ollama_client import ROOT, load_config
from run_eval import pick_few_shot

PROMPT = ROOT / "configs" / "prompts" / "zero_shot.txt"


def runner_pids():
    """PIDs of the llama-server processes Ollama starts to hold model weights."""
    pids = []
    for p in psutil.process_iter(["name", "cmdline"]):
        if p.info["name"] == "llama-server" and "/ollama/" in " ".join(p.info["cmdline"] or []):
            pids.append(p.pid)
    return pids


def peak_rss_mb(pid):
    """Peak resident set size of a process since it started (VmHWM), in MB."""
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024)
    return None


def unload_all(cfg):
    for m in cfg["models"]:
        requests.post(f"{cfg['ollama_url']}/api/generate",
                      json={"model": m["tag"], "keep_alive": 0}, timeout=60)
    time.sleep(3)


def main():
    import sys
    only = sys.argv[1:]   # optional model tags; results are merged into the existing file
    cfg = load_config()
    df = load_eval_split("val")
    system_prompt = PROMPT.read_text()
    results = []
    for m in cfg["models"]:
        model = m["tag"]
        if only and model not in only:
            continue
        for prompt in ("zero_shot", "few_shot"):
            examples = pick_few_shot(cfg)[0] if prompt == "few_shot" else []
            unload_all(cfg)
            for text in df["text"]:
                classify(cfg, model, text, system_prompt, examples)
            pids = runner_pids()
            peaks = [peak_rss_mb(p) for p in pids]
            results.append({"model": model, "prompt": prompt, "rows": len(df),
                            "runner_processes": len(pids), "peak_rss_mb": sum(peaks)})
            print(results[-1], flush=True)
    unload_all(cfg)
    out = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "logical_cpus_visible": os.cpu_count(), "split": "val",
           "note": "peak RSS (VmHWM) of the Ollama llama-server runner; excludes the Python client",
           "results": results}
    path = ROOT / "results" / "compute_llm_ram.json"
    if only and path.exists():
        old = json.loads(path.read_text())
        out["results"] = [r for r in old["results"] if r["model"] not in only] + results
        out["note"] += f"; {', '.join(only)} added {out['timestamp_utc']}, others from {old['timestamp_utc']}"
    (ROOT / "results" / "compute_llm_ram.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
