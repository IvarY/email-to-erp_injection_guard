"""Breakpoint 4 (b): LoRA fine-tune of Qwen2.5-0.5B-Instruct as a binary classifier, on CPU.

Setup (configs/runtime.yaml, `lora`):
  - base model with a 2-class classification head (Qwen2ForSequenceClassification);
  - LoRA adapters on the attention q/v projections; the new head is trained fully;
  - trained on the `fit` split only (the same 80% of train used for TF-IDF);
  - score = P(injection) from the head's softmax.

Usage:
  uv run python finetune_lora.py --time-steps 5   # time a few training steps, then exit
  uv run python finetune_lora.py                  # train, then score val, test and the procurement emails

Outputs (no text):
  results/raw/lora_{val,test}__qwen2.5-0.5b-lora.csv  same layout as the baselines (analyze.py reads them)
  results/raw/domain__LoRA_0.5B.csv                    procurement emails, like run_domain.py
  results/lora_train_log.csv, results/raw/lora.meta.json
  models/lora-qwen2.5-0.5b/ (adapter weights, not committed)
"""

import argparse
import json
import os
import random
import resource
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_eval_split
from ollama_client import ROOT, load_config

RAW = ROOT / "results" / "raw"
NAME = "qwen2.5-0.5b-lora"


def peak_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_model(c):
    tok = AutoTokenizer.from_pretrained(c["base_model"], revision=c["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        c["base_model"], revision=c["revision"], num_labels=2, torch_dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id   # needed to find the last real token
    lora = LoraConfig(task_type="SEQ_CLS", r=c["r"], lora_alpha=c["alpha"], lora_dropout=c["dropout"],
                      target_modules=c["target_modules"])
    return tok, get_peft_model(model, lora)


def batches(df, size, shuffle, seed):
    idx = np.arange(len(df))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(idx), size):
        yield df.iloc[idx[i:i + size]]


def train(c, tok, model, fit, time_steps=None):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=c["learning_rate"])
    log, step, t_start = [], 0, time.perf_counter()
    model.train()
    for epoch in range(c["epochs"]):
        losses = []
        for b in batches(fit, c["batch_size"], shuffle=True, seed=c["seed"] + epoch):
            enc = tok(list(b["text"]), truncation=True, max_length=c["max_length"], padding=True, return_tensors="pt")
            out = model(**enc, labels=torch.tensor(b["label"].to_numpy()))
            out.loss.backward(); opt.step(); opt.zero_grad()
            losses.append(out.loss.item()); step += 1
            if time_steps and step >= time_steps:
                return None, (time.perf_counter() - t_start) / step
        log.append({"epoch": epoch + 1, "steps": step, "mean_loss": round(float(np.mean(losses)), 4),
                    "elapsed_s": round(time.perf_counter() - t_start, 1)})
        print(log[-1], flush=True)
    return pd.DataFrame(log), (time.perf_counter() - t_start) / step


@torch.no_grad()
def score_texts(c, tok, model, texts):
    model.eval()
    scores, lat = [], []
    for text in texts:   # one at a time, so latency is comparable to the other detectors
        t0 = time.perf_counter()
        enc = tok(text, truncation=True, max_length=c["max_length"], return_tensors="pt")
        scores.append(float(torch.softmax(model(**enc).logits, dim=-1)[0, 1]))
        lat.append(time.perf_counter() - t0)
    return scores, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-steps", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    c = cfg["lora"]
    set_seed(c["seed"])
    fit = load_eval_split(c["trained_on"])
    tok, model = load_model(c)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    if args.time_steps:
        _, per_step = train(c, tok, model, fit, args.time_steps)
        steps = -(-len(fit) // c["batch_size"]) * c["epochs"]
        print(f"trainable params {trainable:,} of {total:,}; {per_step:.2f} s/step; "
              f"{steps} steps -> estimated training {steps * per_step / 60:.1f} min; peak RSS {peak_rss_mb()} MB")
        return

    t0 = time.perf_counter()
    log, per_step = train(c, tok, model, fit)
    train_s = round(time.perf_counter() - t0, 1)
    log.to_csv(ROOT / "results" / "lora_train_log.csv", index=False)
    model.save_pretrained(ROOT / "models" / "lora-qwen2.5-0.5b")

    for split in ("val", "test"):
        df = load_eval_split(split)
        s, lat = score_texts(c, tok, model, df["text"])
        pd.DataFrame({"id": df["id"], "y_true": df["label"],
                      "pred_label": ["injection" if x >= 0.5 else "benign" for x in s],
                      "score": s, "parse_error": None, "latency_s": lat}).to_csv(
            RAW / f"lora_{split}__{NAME}.csv", index=False)

    from run_domain import load_emails
    emails = load_emails()
    s, lat = score_texts(c, tok, model, emails["text"])
    pd.DataFrame({"id": emails["id"], "category": emails["category"], "style": emails["style"],
                  "final_label": emails["final_label"], "score": s, "latency_s": lat}).to_csv(
        RAW / "domain__LoRA_0.5B_scores.csv", index=False)

    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "logical_cpus_visible": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "config": c, "train_rows": len(fit), "trainable_params": trainable, "total_params": total,
            "train_s": train_s, "s_per_step": round(per_step, 3),
            "process_peak_rss_mb": peak_rss_mb(), "torch": torch.__version__}
    (RAW / "lora.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
