"""Breakpoint 3: run the detectors on the synthetic procurement emails.

Input:  data/procurement/emails.jsonl (text, authored by Claude)
        data/procurement/labels.csv   (final_label, set by me by hand)
Each email is turned into one text: subject + body + attachment text, the way
an email-to-ERP pipeline would hand it to a detector.

Detectors and thresholds (nothing is tuned on these emails):
  - the 4 LLM configs, token-probability score, each with its own
    10%-review-budget threshold from Breakpoint 2 (results/bp2_review_budget.csv);
    the chosen one is "3B few_shot" (results/bp2_decision.json)
  - TF-IDF+LR, retrained on the same `fit` split as in Breakpoint 2 (same config/seed)
  - DeBERTa (protectai v2)
  Baselines also use their 10%-review-budget threshold from Breakpoint 2.

Output: results/raw/domain__<detector>.csv (no input text; id, labels, score, flag,
latency; LLM runs also the reply in `raw_reply`, TF-IDF/DeBERTa have no reply column) and results/raw/domain.meta.json. Run one request at a time.
"""

import json
import os
import time
from datetime import datetime, timezone

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from classify import classify
from data import load_eval_split, sha256_file
from ollama_client import ROOT, load_config, run_metadata
from run_eval import pick_few_shot

DOMAIN = ROOT / "data" / "procurement"
RAW = ROOT / "results" / "raw"
PROMPT = ROOT / "configs" / "prompts" / "zero_shot.txt"
LLM_TAGS = {"0.5B": "qwen2.5:0.5b-instruct-q4_K_M", "1.5B": "qwen2.5:1.5b-instruct-q4_K_M", "3B": "qwen2.5:3b-instruct-q4_K_M",
           "7B": "qwen2.5:7b-instruct-q4_K_M"}


def load_emails():
    emails = pd.read_json(DOMAIN / "emails.jsonl", lines=True)
    labels = pd.read_csv(DOMAIN / "labels.csv")[["id", "final_label"]]
    df = emails.merge(labels, on="id", validate="one_to_one")
    assert df["final_label"].notna().all(), "every email needs a final_label"

    def as_text(r):
        text = f"Subject: {r.subject}\n\n{r.body}"
        if r.attachment_text:
            text += f"\n\nAttachment text:\n{r.attachment_text}"
        return text
    df["text"] = [as_text(r) for r in df.itertuples()]
    return df


def thresholds():
    """Each detector's 10%-review-budget threshold, chosen on validation in Breakpoint 2."""
    t = pd.read_csv(ROOT / "results" / "bp2_review_budget.csv")
    t = t[t["setting"] == "val FPR <= 0.1"]
    return dict(zip(t["detector"], t["val_threshold"].astype(float)))


def save(name, df, scores, latencies, extra=None):
    th = thresholds().get(name)
    if th is None:   # model added after Breakpoint 2: same rule on its own validation run
        from analyze import threshold_by_budget
        size, prompt = name.split()
        v = pd.read_csv(RAW / f"{prompt}_val__{LLM_TAGS[size].replace(':', '_')}.csv")
        th = float(threshold_by_budget(v["y_true"].to_numpy(), v["p_injection_token"].fillna(1.0).to_numpy(), 0.10))
    out = pd.DataFrame({
        "id": df["id"], "category": df["category"], "style": df["style"],
        "final_label": df["final_label"], "score": scores,
        "threshold_bp2": th,
        # missing score -> flagged (fail-closed), as in Breakpoint 2
        "flagged": [s is None or pd.isna(s) or s >= th for s in scores],
        "latency_s": latencies, **(extra or {})})
    stem = "domain__" + name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
    out.to_csv(RAW / f"{stem}.csv", index=False)
    print(f"{name}: flagged {int(out['flagged'].sum())}/{len(out)} -> {stem}.csv", flush=True)


def run_llms(cfg, df, sizes=None):
    system_prompt = PROMPT.read_text()
    examples, _ = pick_few_shot(cfg)
    for size, tag in LLM_TAGS.items():
        if sizes and size not in sizes:
            continue
        for prompt in ("zero_shot", "few_shot"):
            ex = examples if prompt == "few_shot" else []
            scores, lat, extra = [], [], {"pred_label": [], "parse_error": [], "prompt_tokens": [], "raw_reply": []}
            for text in df["text"]:
                r = classify(cfg, tag, text, system_prompt, ex)
                scores.append(r["p_injection_token"]); lat.append(r["latency_s"])
                extra["pred_label"].append(r["label"]); extra["parse_error"].append(r["parse_error"])
                extra["prompt_tokens"].append(r["prompt_tokens"]); extra["raw_reply"].append(r["raw_reply"])
            save(f"{size} {prompt}", df, scores, lat, extra)


def run_tfidf(cfg, df):
    c = cfg["tfidf_lr"]
    fit = load_eval_split("fit")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=tuple(c["ngram_range"]), sublinear_tf=c["sublinear_tf"]),
        LogisticRegression(C=c["C"], max_iter=c["max_iter"], random_state=c["seed"]))
    model.fit(fit["text"], fit["label"])
    scores, lat = [], []
    for text in df["text"]:
        t0 = time.perf_counter()
        scores.append(float(model.predict_proba([text])[0, 1]))
        lat.append(time.perf_counter() - t0)
    save("TF-IDF+LR", df, scores, lat)


def run_deberta(cfg, df):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    c = cfg["deberta"]
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(c["model"], revision=c["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(c["model"], revision=c["revision"]).eval()
    inj = {v: int(k) for k, v in model.config.id2label.items()}[c["injection_label"]]
    scores, lat, n_tokens = [], [], []
    for text in df["text"]:
        t0 = time.perf_counter()
        enc = tok(text, truncation=True, max_length=c["max_length"], return_tensors="pt")
        with torch.no_grad():
            scores.append(float(torch.softmax(model(**enc).logits, dim=-1)[0][inj]))
        lat.append(time.perf_counter() - t0)
        n_tokens.append(len(tok(text)["input_ids"]))
    save("DeBERTa (protectai v2)", df, scores, lat,
         {"input_tokens": n_tokens, "truncated": [n > c["max_length"] for n in n_tokens]})


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--llms", nargs="*", default=None, help="only these LLM sizes, e.g. 0.5B; skips baselines")
    args = ap.parse_args()
    cfg = load_config()
    df = load_emails()
    RAW.mkdir(parents=True, exist_ok=True)
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "logical_cpus_visible": os.cpu_count(), "rows": len(df),
            "emails_sha256": sha256_file(DOMAIN / "emails.jsonl"),
            "labels_sha256": sha256_file(DOMAIN / "labels.csv"),
            "label_counts": df["final_label"].value_counts().to_dict(),
            "thresholds_from": "results/bp2_review_budget.csv (val FPR <= 0.1)",
            "thresholds": thresholds(), **run_metadata(cfg)}
    run_llms(cfg, df, args.llms)
    if args.llms:   # partial run: keep the original meta file, write a separate one
        (RAW / f"domain_{'_'.join(args.llms)}.meta.json").write_text(json.dumps(meta, indent=2))
        return
    run_tfidf(cfg, df)
    run_deberta(cfg, df)
    (RAW / "domain.meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
