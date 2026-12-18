"""Breakpoint 4 (b): score the Breakpoint 4 (a) evasion variants with the LoRA model.

Rebuilds exactly the same variants as run_evasion.py (same seed, same
paraphrase review), loads the saved adapter, and writes
results/raw/evasion__LoRA_0.5B.csv in the same layout, using the LoRA model's
own 10%-review-budget threshold from validation (same rule as analyze.py).
Usage: uv run python score_lora_evasion.py [lora | lora_v2 | lora_lpft]
"""

import time

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ollama_client import ROOT, load_config
from run_evasion import build_variants

RES = ROOT / "results"


def main():
    import sys
    from finetune_lora import PROFILES
    from analyze import threshold_by_budget
    profile = sys.argv[1] if len(sys.argv) > 1 else "lora"   # lora | lora_v2 | lora_lpft
    sfx = PROFILES[profile]
    c = load_config()[profile]
    torch.manual_seed(c["seed"])
    tok = AutoTokenizer.from_pretrained(c["base_model"], revision=c["revision"])
    base = AutoModelForSequenceClassification.from_pretrained(
        c["base_model"], revision=c["revision"], num_labels=2, torch_dtype=torch.float32)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, ROOT / "models" / f"lora-qwen2.5-0.5b{sfx}").eval()
    # this model's own 10%-review-budget threshold on validation (same rule as analyze.py)
    v = pd.read_csv(RES / "raw" / f"lora{sfx}_val__qwen2.5-0.5b-lora{sfx}.csv")
    th = float(threshold_by_budget(v["y_true"].to_numpy(), v["score"].to_numpy(), 0.10))

    df, _ = build_variants(require_review=True)
    scores, lat = [], []
    with torch.no_grad():
        for text in df["text"]:
            t0 = time.perf_counter()
            enc = tok(text, truncation=True, max_length=c["max_length"], return_tensors="pt")
            scores.append(float(torch.softmax(model(**enc).logits, dim=-1)[0, 1]))
            lat.append(time.perf_counter() - t0)
    keep = ["set", "id", "variant", "y_true", "text_sha256", "paraphrase_id"]
    out = df[keep].assign(score=scores, threshold=th, latency_s=lat)
    out["flagged"] = out["score"] >= th
    out.to_csv(RES / "raw" / f"evasion__LoRA_0.5B{sfx}.csv", index=False)
    print("rows", len(out), "flagged", int(out["flagged"].sum()))


if __name__ == "__main__":
    main()
