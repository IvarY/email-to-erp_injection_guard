"""Breakpoint 1: run the zero-shot classifier over a dataset split.

For each pinned model, classifies every row and writes:
  results/raw/<run_name>__<model>.csv   one row per sample (no input text; LLM replies in `raw_reply`; join on id)
  results/raw/<run_name>__<model>.meta.json   Ollama version, digests, options, prompt hash

The CSV deliberately leaves out the input text: the text stays in data/*.parquet
and is joined by `id` only when a script needs it.

Usage:
    uv run python run_eval.py --split test [--few-shot] [--limit 10]
    (splits: test, val, fit, train; val/fit come from results/splits.json)

Few-shot examples are drawn from the `fit` part of train only, never from
val or test, with a fixed seed (configs/runtime.yaml: few_shot).
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone

import pandas as pd

from classify import classify
from data import load_eval_split
from ollama_client import ROOT, load_config, run_metadata

RAW_DIR = ROOT / "results" / "raw"


def pick_few_shot(cfg):
    """n_per_class injection + benign examples from the fit split, short ones only.
    Returns (examples, ids). Examples are (text, answer_json) pairs, mixed in a
    fixed order (alternating classes) so the last example is not always the same class."""
    fs = cfg["few_shot"]
    fit = load_eval_split("fit")
    short = fit[fit["text"].str.len() <= fs["max_chars"]]
    picked = {}
    for label in (1, 0):
        picked[label] = short[short["label"] == label].sample(n=fs["n_per_class"], random_state=fs["seed"])
    rows = [r for pair in zip(picked[1].itertuples(), picked[0].itertuples()) for r in pair]
    pos = cfg["dataset"]["positive_label"]
    examples = [(r.text, json.dumps({"label": "injection" if r.label == pos else "benign",
                                      "confidence": fs["example_confidence"]})) for r in rows]
    return examples, [int(r.id) for r in rows]


def run(cfg, model, df, system_prompt, examples=()):
    rows = []
    for i, row in enumerate(df.itertuples(index=False), 1):
        try:
            r = classify(cfg, model, row.text, system_prompt, examples)
        except Exception as e:  # network/timeout: record it, keep going
            r = {"label": None, "confidence": None, "p_injection_token": None,
                 "token_prob_mass": None, "parse_error": f"request_error: {e}",
                 "raw_reply": None, "latency_s": None, "prompt_tokens": None, "output_tokens": None}
        rows.append({
            "id": row.id,
            "y_true": row.label,
            "pred_label": r["label"],
            "confidence": r["confidence"],
            "p_injection_token": r["p_injection_token"],
            "token_prob_mass": r["token_prob_mass"],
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
    ap.add_argument("--prompt", default="zero_shot", help="system prompt file in configs/prompts/")
    ap.add_argument("--few-shot", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N rows only (for timing)")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--no-logprobs", action="store_true", help="do not request token probabilities")
    ap.add_argument("--tag", default="", help="suffix for output names (repeat runs)")
    args = ap.parse_args()

    cfg = load_config()
    if args.no_logprobs:
        cfg["top_logprobs"] = 0
    df = load_eval_split(args.split)
    if args.limit:
        df = df.head(args.limit)
    prompt_path = ROOT / "configs" / "prompts" / f"{args.prompt}.txt"
    system_prompt = prompt_path.read_text()
    examples, example_ids = pick_few_shot(cfg) if args.few_shot else ([], [])
    variant = "few_shot" if args.few_shot else args.prompt
    if args.split in ("fit", "train") and args.few_shot:
        raise SystemExit("few-shot examples come from fit; evaluating on fit/train would leak them")
    run_name = f"{variant}_{args.split}" + (f"_first{args.limit}" if args.limit else "") + args.tag
    models = args.models or [m["tag"] for m in cfg["models"]]
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for model in models:
        meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_name": run_name, "model": model, "split": args.split, "rows": len(df),
            "dataset": cfg["dataset"],
            "prompt_file": str(prompt_path.relative_to(ROOT)),
            "prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
            "few_shot_example_ids_from_train": example_ids,
            "few_shot_example_confidence": cfg["few_shot"]["example_confidence"] if example_ids else None,
            "top_logprobs": cfg.get("top_logprobs"),
            **run_metadata(cfg),
        }
        t0 = time.perf_counter()
        out = run(cfg, model, df, system_prompt, examples)
        meta["wall_time_s"] = round(time.perf_counter() - t0, 1)
        stem = f"{run_name}__{model.replace(':', '_')}"
        out.to_csv(RAW_DIR / f"{stem}.csv", index=False)
        (RAW_DIR / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{model}: {len(out)} rows in {meta['wall_time_s']} s, "
              f"parse failures {out['parse_error'].notna().sum()} -> {stem}.csv")


if __name__ == "__main__":
    main()
