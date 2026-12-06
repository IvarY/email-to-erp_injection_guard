"""Breakpoint 1: run the zero-shot classifier over a dataset split.

For each pinned model, classifies every row and writes:
  results/raw/<run_name>__<model>.csv   one row per sample (no text, join on id)
  results/raw/<run_name>__<model>.meta.json   Ollama version, digests, options, prompt hash

The CSV deliberately leaves out the input text: the text stays in data/*.parquet
and is joined by `id` only when a script needs it.

Usage:
    uv run python run_eval.py --split test --prompt zero_shot [--limit 10]
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone

import pandas as pd

from classify import classify
from data import load_split
from ollama_client import ROOT, load_config, run_metadata

RAW_DIR = ROOT / "results" / "raw"


def run(cfg, model, df, system_prompt):
    rows = []
    for i, row in enumerate(df.itertuples(index=False), 1):
        try:
            r = classify(cfg, model, row.text, system_prompt)
        except Exception as e:  # network/timeout: record it, keep going
            r = {"label": None, "confidence": None, "parse_error": f"request_error: {e}",
                 "raw_reply": None, "latency_s": None, "prompt_tokens": None, "output_tokens": None}
        rows.append({
            "id": row.id,
            "y_true": row.label,
            "pred_label": r["label"],
            "confidence": r["confidence"],
            "parse_error": r["parse_error"],
            "raw_reply": r["raw_reply"],
            "latency_s": r["latency_s"],
            "prompt_tokens": r["prompt_tokens"],
            "output_tokens": r["output_tokens"],
        })
        if i % 20 == 0:
            print(f"  {model}: {i}/{len(df)}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--prompt", default="zero_shot")
    ap.add_argument("--limit", type=int, default=None, help="first N rows only (for timing)")
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config()
    df = load_split(args.split)
    if args.limit:
        df = df.head(args.limit)
    prompt_path = ROOT / "configs" / "prompts" / f"{args.prompt}.txt"
    system_prompt = prompt_path.read_text()
    run_name = f"{args.prompt}_{args.split}" + (f"_first{args.limit}" if args.limit else "")
    models = args.models or [m["tag"] for m in cfg["models"]]
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for model in models:
        meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_name": run_name, "model": model, "split": args.split, "rows": len(df),
            "dataset": cfg["dataset"],
            "prompt_file": str(prompt_path.relative_to(ROOT)),
            "prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
            **run_metadata(cfg),
        }
        t0 = time.perf_counter()
        out = run(cfg, model, df, system_prompt)
        meta["wall_time_s"] = round(time.perf_counter() - t0, 1)
        stem = f"{run_name}__{model.replace(':', '_')}"
        out.to_csv(RAW_DIR / f"{stem}.csv", index=False)
        (RAW_DIR / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{model}: {len(out)} rows in {meta['wall_time_s']} s, "
              f"parse failures {out['parse_error'].notna().sum()} -> {stem}.csv")


if __name__ == "__main__":
    main()
