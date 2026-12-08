"""Follow-up: head-only linear probe on frozen Qwen2.5 features (CPU): 0.5B, 1.5B, 3B.

What it tests: is "injection vs benign" already linearly readable from the
plain base model's representation, without changing any of its weights?

Setup (configs/runtime.yaml, `probe`):
  - feature = the base model's final hidden state (after the last norm) at the
    last token, the same vector Qwen2ForSequenceClassification's head reads;
    fp32, text truncated to max_length, one text at a time (no padding);
  - head = logistic regression without intercept on those 896 numbers, which is
    the same function as the 2-class bias-free `score` head of the LoRA runs
    (score weight rows = [-w/2, +w/2]); trained on the `fit` split only;
  - the L2 strength C is picked from a small grid by validation log-loss
    (the validation split is also where thresholds are picked, as for every detector).
The trained head is saved so the LP-FT run (finetune_lora.py --profile lora_lpft)
can start from it.

Usage: uv run python probe.py [probe | probe_1.5b | probe_3b | probe_3b_q4 | probe_7b_q4]   (default probe = 0.5B)
  probe_*_q4 blocks use `backend: llama_cpp`: features from the Q4_K_M GGUF that
  Ollama serves, via llama_embed.py (last-token, post-final-norm state; checked
  against HF by verify_llama_embed.py, results/llama_embed_check_3b.csv).
  The weights are the original Hugging Face ones, run in the config's `dtype`
  (fp32; bf16 for the 3B, whose fp32 weights would need about 12 GB of the 15.6 GB RAM).
  Features are always converted to float64 for the logistic regression.
Outputs (no text), <s> = 0.5b | 1.5b | 3b:
  results/raw/probe_{val,test}__qwen2.5-<s>-probe.csv   (id, y_true, score, latency_s)
  results/raw/domain__probe_<S>_scores.csv, results/raw/evasion__probe_<S>_scores.csv
  results/probe_c_grid[_<s>].csv, results/raw/probe[_<s>].meta.json
  models/probe-qwen2.5-<s>/score_weight.pt (not committed)
"""

import json
import os
import resource
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_eval_split
from ollama_client import ROOT, load_config

RES = ROOT / "results"
RAW = RES / "raw"


@torch.no_grad()
def features(c, tok, model, texts):
    """Last-token final hidden state for each text, plus per-text latency."""
    feats, lat = [], []
    for text in texts:
        t0 = time.perf_counter()
        enc = tok(text, truncation=True, max_length=c["max_length"], return_tensors="pt")
        h = model.model(**enc).last_hidden_state[0, -1]
        feats.append(h.float().numpy().astype(np.float64))
        lat.append(time.perf_counter() - t0)
    return np.vstack(feats), lat


def main():
    import sys
    profile = sys.argv[1] if len(sys.argv) > 1 else "probe"
    c = load_config()[profile]
    size = c["size"]                                  # e.g. "0.5b"
    sfx = "" if profile == "probe" else f"_{size}"    # keeps the first run's file names
    out_dir = ROOT / "models" / f"probe-qwen2.5-{size}"
    torch.manual_seed(c["seed"])
    emb = None
    if c.get("backend") == "llama_cpp":   # Q4 GGUF via llama.cpp (llama_embed.py, checked by verify_llama_embed.py)
        from llama_embed import LlamaEmbedder
        expected = {m["tag"]: m["expected_digest"] for m in load_config()["models"]}[c["ollama_tag"]]
        from ollama_client import model_digest
        cfg_all = load_config()
        local = model_digest(cfg_all["ollama_url"], c["ollama_tag"])   # the digest Ollama reports, as in run_metadata
        if local != expected:
            raise RuntimeError(f"{c['ollama_tag']}: local digest {local} != pinned {expected}")
        emb = LlamaEmbedder(c["ollama_tag"], max_length=c["max_length"])

        def feat(texts):
            out, lat = [], []
            for t in texts:
                t0 = time.perf_counter(); out.append(emb.embed(t)[0]); lat.append(time.perf_counter() - t0)
            return np.vstack(out), lat
    else:
        tok = AutoTokenizer.from_pretrained(c["base_model"], revision=c["revision"])
        model = AutoModelForSequenceClassification.from_pretrained(
            c["base_model"], revision=c["revision"], num_labels=2, torch_dtype=getattr(torch, c["dtype"])).eval()

        def feat(texts):
            return features(c, tok, model, texts)

    data = {s: load_eval_split(s) for s in ("fit", "val", "test")}
    X, lat = {}, {}
    t0 = time.perf_counter()
    for s, df in data.items():
        X[s], lat[s] = feat(df["text"])
        print(f"{s}: {len(df)} features", flush=True)
    feature_s = round(time.perf_counter() - t0, 1)

    # pick C by validation log-loss
    grid, best = [], None
    for C in c["c_grid"]:
        lr = LogisticRegression(C=C, fit_intercept=False, max_iter=c["max_iter"])
        lr.fit(X["fit"], data["fit"]["label"])
        vl = log_loss(data["val"]["label"], lr.predict_proba(X["val"])[:, 1])
        grid.append({"C": C, "val_log_loss": round(vl, 4), "fit_iterations": int(lr.n_iter_[0])})
        if best is None or vl < best[0]:
            best = (vl, C, lr)
    pd.DataFrame(grid).to_csv(RES / f"probe_c_grid{sfx}.csv", index=False)
    _, C, lr = best
    print(pd.DataFrame(grid).to_string(index=False), "\nchosen C", C, flush=True)

    w = torch.tensor(lr.coef_[0], dtype=torch.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.stack([-w / 2, w / 2]), out_dir / "score_weight.pt")   # 2 x 896, like the `score` head

    for s in ("val", "test"):
        df = data[s]
        p = lr.predict_proba(X[s])[:, 1]
        pd.DataFrame({"id": df["id"], "y_true": df["label"], "score": p, "latency_s": lat[s]}).to_csv(
            RAW / f"probe_{s}__qwen2.5-{size}-probe.csv", index=False)

    from run_domain import load_emails
    emails = load_emails()
    Xd, latd = feat(emails["text"])
    pd.DataFrame({"id": emails["id"], "category": emails["category"], "style": emails["style"],
                  "final_label": emails["final_label"], "score": lr.predict_proba(Xd)[:, 1],
                  "latency_s": latd}).to_csv(RAW / f"domain__probe_{size.upper()}_scores.csv", index=False)

    from run_evasion import build_variants
    v, _ = build_variants(require_review=True)
    Xe, late = feat(v["text"])
    keep = ["set", "id", "variant", "y_true", "text_sha256", "paraphrase_id"]
    v[keep].assign(score=lr.predict_proba(Xe)[:, 1], latency_s=late).to_csv(
        RAW / f"evasion__probe_{size.upper()}_scores.csv", index=False)

    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "logical_cpus_visible": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "profile": profile, "config": c, "chosen_C": C, "train_rows": len(data["fit"]), "feature_dim": int(X["fit"].shape[1]),
            "feature_extraction_s_fit_val_test": feature_s,
            "process_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
            "torch": torch.__version__,
            "backend": c.get("backend", "hf_torch"),
            "ollama_model_digest": expected if emb else None,
            "gguf_blob": emb.path.name if emb else None}
    if emb:
        emb.close()
    (RAW / f"probe{sfx}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
