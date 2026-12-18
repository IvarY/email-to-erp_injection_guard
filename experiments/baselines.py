"""Breakpoint 2 baselines, scored on the val and test splits.

(a) TF-IDF + logistic regression, trained on the `fit` part of train only.
(b) protectai/deberta-v3-base-prompt-injection-v2, used as-is (no training),
    CPU, one text at a time so latency is comparable to the LLM runs.

Writes the same CSV layout as run_eval.py (results/raw/<baseline>_<split>__<name>.csv),
with `score` = P(injection) and pred_label from the default 0.5 cut-off.
Each .meta.json also records load/training time and the process's peak RAM.

Usage (one baseline per process, so RAM is measured separately):
    uv run python baselines.py tfidf_lr
    uv run python baselines.py deberta
"""

import json
import os
import resource
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import load_eval_split
from ollama_client import ROOT, load_config

RAW_DIR = ROOT / "results" / "raw"
SPLITS = ("val", "test")


def peak_rss_mb():
    """Peak resident memory of this Python process so far (Linux reports KB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def save(name, split, df, scores, latencies, meta):
    out = pd.DataFrame({
        "id": df["id"], "y_true": df["label"],
        "pred_label": ["injection" if s >= 0.5 else "benign" for s in scores],
        "score": scores, "parse_error": None, "latency_s": latencies,
    })
    stem = f"{name}_{split}__{name}"
    out.to_csv(RAW_DIR / f"{stem}.csv", index=False)
    meta = {**meta, "split": split, "rows": len(out),
            "sum_latency_s": round(sum(latencies), 3),
            "process_peak_rss_mb": peak_rss_mb()}
    (RAW_DIR / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{stem}: {len(out)} rows, mean latency {sum(latencies) / len(latencies):.4f} s")


def tfidf_lr(cfg):
    c = cfg["tfidf_lr"]
    fit = load_eval_split("fit")
    t0 = time.perf_counter()
    model = make_pipeline(
        TfidfVectorizer(ngram_range=tuple(c["ngram_range"]), sublinear_tf=c["sublinear_tf"]),
        LogisticRegression(C=c["C"], max_iter=c["max_iter"], random_state=c["seed"]))
    model.fit(fit["text"], fit["label"])
    load_s = round(time.perf_counter() - t0, 3)  # here: training time
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "logical_cpus_visible": os.cpu_count(), "trained_on": "fit", "train_rows": len(fit), "train_s": load_s, "config": c, "dataset": cfg["dataset"]}
    for split in SPLITS:
        df = load_eval_split(split)
        scores, lat = [], []
        for text in df["text"]:
            t0 = time.perf_counter()
            scores.append(float(model.predict_proba([text])[0, 1]))
            lat.append(time.perf_counter() - t0)
        save("tfidf_lr", split, df, scores, lat, meta)


def deberta(cfg):
    # Imported here so the TF-IDF run (separate process) does not load torch.
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    c = cfg["deberta"]
    torch.manual_seed(42)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(c["model"], revision=c["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(c["model"], revision=c["revision"])
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)
    inj_idx = {v: int(k) for k, v in model.config.id2label.items()}[c["injection_label"]]
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": c, "torch": torch.__version__, "transformers": transformers.__version__,
            "logical_cpus_visible": os.cpu_count(), "torch_threads": torch.get_num_threads(), "load_s": load_s, "dataset": cfg["dataset"],
            "process_rss_mb_after_load": round(psutil.Process().memory_info().rss / 2**20)}
    for split in SPLITS:
        df = load_eval_split(split)
        scores, lat = [], []
        for text in df["text"]:
            t0 = time.perf_counter()
            enc = tok(text, truncation=True, max_length=c["max_length"], return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits, dim=-1)[0]
            scores.append(float(probs[inj_idx]))
            lat.append(time.perf_counter() - t0)
        save("deberta", split, df, scores, lat, meta)


if __name__ == "__main__":
    # Run each baseline in its own process so peak RAM is measured separately:
    #   uv run python baselines.py tfidf_lr ; uv run python baselines.py deberta
    which = sys.argv[1:] or ["tfidf_lr", "deberta"]
    if len(which) > 1:
        raise SystemExit("run one baseline per process: baselines.py tfidf_lr | deberta")
    cfg = load_config()
    {"tfidf_lr": tfidf_lr, "deberta": deberta}[which[0]](cfg)
