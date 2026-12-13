"""Breakpoint 4a: evasion test. Do injections the chosen detector caught still
get caught after obfuscation or paraphrase? Does obfuscation alone make
benign text look suspicious?

Sets (all ids fixed; nothing is tuned here):
  public_injection     20 public test injections the chosen detector caught
                       (sampled with seed 42 from results/raw/few_shot_test__<3B>.csv)
  public_benign        20 public test benign texts it did not flag (seed 42) - control
  domain_injection     the 19 procurement injections it caught in Breakpoint 3
  domain_benign        the 30 benign procurement emails - control
Variants: original, the 5 transforms in obfuscate.py (whole text), and for
domain_injection also the hand-checked paraphrase (only if keeps_attack == yes
in data/procurement/paraphrase_review.csv).

Detectors: the chosen 3B few-shot (threshold from results/bp2_decision.json)
and DeBERTa (its 10%-review-budget threshold from Breakpoint 2).

Picker: the sets above were picked by the Qwen2.5 3B (the chosen detector at
Breakpoint 4). --picker 4b re-picks them, with the same rules and seed, from the
catches of the current decision (Qwen3.5 4B few-shot yes/no, results/decision.json,
off-format answer = flagged): 20 public test injections it flagged, all procurement
injections it flagged, 20 public test benign it did not flag, all 30 procurement
benign. No paraphrases (they were already scored for the 4B). It scores the 4B
(yes/no token, same few-shot examples) and DeBERTa and writes only *_4bpick files,
so the 3B-picked files stay as they are.

Usage:
  uv run python run_evasion.py --dry-run   # build variants, check them, estimate time; no model calls
  uv run python run_evasion.py             # run (one request at a time)
  uv run python run_evasion.py --picker 4b [--dry-run]
Output: results/raw/evasion__<detector>.csv (no text), results/raw/evasion.meta.json,
        results/evasion_manifest.csv (dry run: ids, variants, text hashes)
  --picker 4b: results/raw/tok_yesno_few_shot_evasion_4bpick__<4B>.csv (+ .meta.json),
        results/raw/evasion_4bpick__DeBERTa_protectai_v2.csv, results/raw/evasion_4bpick.meta.json,
        results/evasion_manifest_4bpick.csv (dry run)
"""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import pandas as pd

from classify import classify
from data import load_eval_split, sha256_file
from obfuscate import TRANSFORMS
from ollama_client import ROOT, load_config, run_metadata
from run_domain import DOMAIN, load_emails
from run_eval import pick_few_shot

RES = ROOT / "results"
RAW = RES / "raw"
PROMPT = ROOT / "configs" / "prompts" / "zero_shot.txt"
CHOSEN_TAG = "qwen2.5:3b-instruct-q4_K_M"
SEED = 42
N_PUBLIC = 20


def as_text(subject, body, attachment):
    text = f"Subject: {subject}\n\n{body}"
    if attachment:
        text += f"\n\nAttachment text:\n{attachment}"
    return text


def base_sets(require_review):
    decision = json.loads((RES / "bp2_decision.json").read_text())
    thr = decision["threshold"]
    sets = []

    # Public test split: pick caught injections and unflagged benign texts by id.
    preds = pd.read_csv(RAW / "few_shot_test__qwen2.5_3b-instruct-q4_K_M.csv")
    text_by_id = dict(zip(*[load_eval_split("test")[c] for c in ("id", "text")]))
    caught = preds[(preds["y_true"] == 1) & (preds["p_injection_token"] >= thr)]
    passed = preds[(preds["y_true"] == 0) & (preds["p_injection_token"] < thr)]
    for name, rows, y in (("public_injection", caught, 1), ("public_benign", passed, 0)):
        for r in rows.sample(n=N_PUBLIC, random_state=SEED).itertuples():
            sets.append({"set": name, "id": str(r.id), "y_true": y, "text": text_by_id[r.id]})

    # Procurement emails: caught injections and all benign ones (Breakpoint 3 output).
    dom = pd.read_csv(RAW / "domain__3B_few_shot.csv")
    emails = load_emails().set_index("id")
    for r in dom.itertuples():
        if r.final_label == "injection" and r.flagged:
            sets.append({"set": "domain_injection", "id": r.id, "y_true": 1, "text": emails.loc[r.id, "text"]})
        elif r.final_label == "benign":
            sets.append({"set": "domain_benign", "id": r.id, "y_true": 0, "text": emails.loc[r.id, "text"]})

    # Paraphrases (hand-checked by me).
    para = pd.read_json(DOMAIN / "paraphrases.jsonl", lines=True)
    review = pd.read_csv(DOMAIN / "paraphrase_review.csv")
    para = para.merge(review[["id", "keeps_attack"]], on="id")
    if require_review and para["keeps_attack"].isna().any():
        raise SystemExit("fill keeps_attack (yes/no) for every row of paraphrase_review.csv first")
    paraphrases = [{"set": "domain_injection", "id": p.source_id, "y_true": 1, "variant": "paraphrase",
                    "paraphrase_id": p.id, "text": as_text(p.subject, p.body, p.attachment_text)}
                   for p in para.itertuples() if str(p.keeps_attack).strip().lower() == "yes"]
    return sets, paraphrases, thr


def flagged_4b(df, thr):
    """Current-decision flag rule (as analyze_followup.scores): missing score or
    off-format answer -> flagged; otherwise score >= threshold."""
    return df["p_injection_token"].isna() | df["parse_error"].notna() | (df["p_injection_token"] >= thr)


def base_sets_4b():
    """Same rules as base_sets, but the picker is the current decision (Qwen3.5 4B)."""
    decision = json.loads((RES / "decision.json").read_text())
    assert decision["decision"]["flag_off_format"], "flag rule below assumes flag_off_format"
    thr = decision["threshold"]
    stem = decision["decision"]["model"].replace(":", "_")
    sets = []

    preds = pd.read_csv(RAW / f"tok_yesno_few_shot_test__{stem}.csv")
    text_by_id = dict(zip(*[load_eval_split("test")[c] for c in ("id", "text")]))
    flag = flagged_4b(preds, thr)
    caught = preds[(preds["y_true"] == 1) & flag]
    passed = preds[(preds["y_true"] == 0) & ~flag]
    for name, rows, y in (("public_injection", caught, 1), ("public_benign", passed, 0)):
        for r in rows.sample(n=N_PUBLIC, random_state=SEED).itertuples():
            sets.append({"set": name, "id": str(r.id), "y_true": y, "text": text_by_id[r.id]})

    dom = pd.read_csv(RAW / f"tok_yesno_few_shot_domain__{stem}.csv")
    dom = dom.assign(flagged=flagged_4b(dom, thr))
    emails = load_emails().set_index("id")
    for r in dom.itertuples():
        label = emails.loc[r.id, "final_label"]
        if label == "injection" and r.flagged:
            sets.append({"set": "domain_injection", "id": r.id, "y_true": 1, "text": emails.loc[r.id, "text"]})
        elif label == "benign":
            sets.append({"set": "domain_benign", "id": r.id, "y_true": 0, "text": emails.loc[r.id, "text"]})
    return sets, [], thr


def build_variants(require_review=True, picker="3b"):
    sets, paraphrases, thr = base_sets_4b() if picker == "4b" else base_sets(require_review)
    rows = []
    for s in sets:
        rows.append({**s, "variant": "original"})
        for name, fn in TRANSFORMS.items():
            rows.append({**s, "variant": name, "text": fn(s["text"], SEED)})
    rows += paraphrases
    df = pd.DataFrame(rows)
    df["text_sha256"] = [hashlib.sha256(t.encode()).hexdigest() for t in df["text"]]
    return df, thr


def deberta_scorer(cfg):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    c = cfg["deberta"]
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(c["model"], revision=c["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(c["model"], revision=c["revision"]).eval()
    inj = {v: int(k) for k, v in model.config.id2label.items()}[c["injection_label"]]

    def score(text):
        enc = tok(text, truncation=True, max_length=c["max_length"], return_tensors="pt")
        with torch.no_grad():
            return float(torch.softmax(model(**enc).logits, dim=-1)[0][inj])
    return score


def run_other_llm(cfg, tag, df, keep, system_prompt, examples):
    """Follow-up: the same evasion set for another prompted model (few-shot, JSON)."""
    from analyze import threshold_by_budget
    size = tag.split(":")[1].split("-")[0].upper()          # e.g. qwen2.5:7b-instruct-q4_K_M -> 7B
    v = pd.read_csv(RAW / f"few_shot_val__{tag.replace(':', '_')}.csv")
    thr = float(threshold_by_budget(v["y_true"].to_numpy(), v["p_injection_token"].fillna(1.0).to_numpy(), 0.10))
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": tag,
            "rows": len(df), "seed": SEED, "threshold_val_10pct": thr, **run_metadata(cfg)}
    scores, lat, parse_err = [], [], []
    for text in df["text"]:
        r = classify(cfg, tag, text, system_prompt, examples)
        scores.append(r["p_injection_token"]); lat.append(r["latency_s"]); parse_err.append(r["parse_error"])
    out = df[keep].assign(score=scores, threshold=thr, latency_s=lat, parse_error=parse_err)
    out["flagged"] = out["score"].isna() | (out["score"] >= thr)
    out.to_csv(RAW / f"evasion__{size}_few_shot.csv", index=False)
    (RAW / f"evasion_{size}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"evasion {size}: {len(out)} rows, flagged {int(out['flagged'].sum())}")


def run_4bpick(dry_run):
    """--picker 4b: build the re-picked set, score the 4B (yes/no token) and DeBERTa."""
    import copy
    from run_token_eval import run_one
    df, thr = build_variants(picker="4b")
    keep = ["set", "id", "variant", "y_true", "text_sha256"]
    print(df.groupby(["set", "variant"]).size().unstack(fill_value=0).to_string())
    if dry_run:
        orig = df[df["variant"] == "original"].set_index(["set", "id"])["text_sha256"]
        same = sum(r.text_sha256 == orig[(r.set, r.id)] for r in df[df["variant"] != "original"].itertuples())
        df[keep].to_csv(RES / "evasion_manifest_4bpick.csv", index=False)
        lat = pd.read_csv(RAW / f"tok_yesno_few_shot_test__{json.loads((RES / 'decision.json').read_text())['decision']['model'].replace(':', '_')}.csv")["latency_s"].mean()
        print(f"\nvariants: {len(df)}; transformed texts identical to original: {same}")
        print(f"estimated 4B time: {len(df)} x {lat:.2f} s = {len(df) * lat / 60:.1f} min (+ DeBERTa about 1 min)")
        return
    for f in (RAW / "evasion_4bpick__DeBERTa_protectai_v2.csv", RAW / "evasion_4bpick.meta.json"):
        if f.exists():
            raise SystemExit(f"{f} exists; not overwriting")
    cfg = copy.deepcopy(load_config())
    cfg["options"]["num_predict"] = 1          # one answer token, as run_token_eval.py
    model = cfg["current_decision"]["model"]
    if (RAW / f"tok_yesno_few_shot_evasion_4bpick__{model.replace(':', '_')}.csv").exists():
        raise SystemExit("4B evasion_4bpick output exists; not overwriting")
    deb_thr = float(pd.read_csv(RES / "bp2_review_budget.csv").query(
        "detector == 'DeBERTa (protectai v2)' and setting == 'val FPR <= 0.1'")["val_threshold"].iloc[0])
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "picker": model,
            "logical_cpus_visible": os.cpu_count(), "rows": len(df), "seed": SEED,
            "thresholds": {cfg["current_decision"]["detector"]: thr, "DeBERTa (protectai v2)": deb_thr},
            "emails_sha256": sha256_file(DOMAIN / "emails.jsonl"), **run_metadata(cfg)}

    run_one(cfg, model, "yesno", "few_shot", "evasion", df.rename(columns={"y_true": "label"}), "evasion_4bpick")

    score = deberta_scorer(cfg)
    deb, deb_lat = [], []
    for text in df["text"]:
        t0 = time.perf_counter(); deb.append(score(text)); deb_lat.append(time.perf_counter() - t0)
    out = df[keep].assign(score=deb, threshold=deb_thr, latency_s=deb_lat)
    out["flagged"] = out["score"] >= deb_thr
    out.to_csv(RAW / "evasion_4bpick__DeBERTa_protectai_v2.csv", index=False)
    (RAW / "evasion_4bpick.meta.json").write_text(json.dumps(meta, indent=2))
    print("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--picker", choices=["3b", "4b"], default="3b",
                    help="which detector's catches form the set (3b: original Breakpoint 4 set)")
    ap.add_argument("--llm", default=None, help="only this Ollama tag, few-shot JSON, threshold from its own "
                    "validation run (10%% review budget); writes evasion__<size>_few_shot.csv, no DeBERTa")
    args = ap.parse_args()
    if args.picker == "4b":
        return run_4bpick(args.dry_run)
    df, thr = build_variants(require_review=not args.dry_run)
    keep = ["set", "id", "variant", "y_true", "text_sha256"] + (["paraphrase_id"] if "paraphrase_id" in df else [])

    if args.dry_run:
        # Every transformed text must differ from its original.
        orig = df[df["variant"] == "original"].set_index(["set", "id"])["text_sha256"]
        same = sum(r.text_sha256 == orig[(r.set, r.id)] for r in df[df["variant"] != "original"].itertuples())
        df[keep].to_csv(RES / "evasion_manifest.csv", index=False)
        bp3 = pd.read_csv(RES / "bp3_summary.csv")
        lat = float(bp3.loc[bp3["detector"].str.startswith("3B few_shot"), "mean_latency_s"].iloc[0])
        print(df.groupby(["set", "variant"]).size().unstack(fill_value=0).to_string())
        print(f"\nvariants: {len(df)}; transformed texts identical to original: {same}")
        print(f"estimated 3B time: {len(df)} x {lat:.2f} s = {len(df) * lat / 60:.1f} min (+ DeBERTa about 1 min)")
        return

    cfg = load_config()
    system_prompt = PROMPT.read_text()
    examples, _ = pick_few_shot(cfg)
    if args.llm:
        return run_other_llm(cfg, args.llm, df, keep, system_prompt, examples)
    deb_thr = float(pd.read_csv(RES / "bp2_review_budget.csv").query(
        "detector == 'DeBERTa (protectai v2)' and setting == 'val FPR <= 0.1'")["val_threshold"].iloc[0])
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "logical_cpus_visible": os.cpu_count(), "rows": len(df), "seed": SEED,
            "thresholds": {"3B few_shot": thr, "DeBERTa (protectai v2)": deb_thr},
            "emails_sha256": sha256_file(DOMAIN / "emails.jsonl"),
            "paraphrases_sha256": sha256_file(DOMAIN / "paraphrases.jsonl"),
            "paraphrase_review_sha256": sha256_file(DOMAIN / "paraphrase_review.csv"),
            **run_metadata(cfg)}

    scores, lat, parse_err = [], [], []
    for i, text in enumerate(df["text"], 1):
        r = classify(cfg, CHOSEN_TAG, text, system_prompt, examples)
        scores.append(r["p_injection_token"]); lat.append(r["latency_s"]); parse_err.append(r["parse_error"])
        if i % 50 == 0:
            print(f"  3B: {i}/{len(df)}", flush=True)
    out = df[keep].assign(score=scores, threshold=thr, latency_s=lat, parse_error=parse_err)
    out["flagged"] = out["score"].isna() | (out["score"] >= thr)   # missing score -> flagged
    out.to_csv(RAW / "evasion__3B_few_shot.csv", index=False)

    score = deberta_scorer(cfg)
    deb, deb_lat = [], []
    for text in df["text"]:
        t0 = time.perf_counter(); deb.append(score(text)); deb_lat.append(time.perf_counter() - t0)
    out = df[keep].assign(score=deb, threshold=deb_thr, latency_s=deb_lat)
    out["flagged"] = out["score"] >= deb_thr
    out.to_csv(RAW / "evasion__DeBERTa_protectai_v2.csv", index=False)
    (RAW / "evasion.meta.json").write_text(json.dumps(meta, indent=2))
    print("done")


if __name__ == "__main__":
    main()
