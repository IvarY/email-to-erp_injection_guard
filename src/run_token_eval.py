"""Single-token answer formats: yes/no vs Y/N (follow-up to Breakpoint 4).

The model answers with ONE generated token (num_predict 1, no JSON mode).
Score = P(yes-answer) / (P(yes-answer) + P(no-answer)) at that position, from
the top-10 alternatives. Allowed answers per format (compared after stripping
spaces, case-insensitive):
    yesno: "yes" vs "no"          (prompt configs/prompts/yesno.txt)
    yn:    "y"   vs "n"           (prompt configs/prompts/yn.txt)
So under the Y/N prompt, an answer "Yes" counts as OFF-FORMAT, not as Y:
the point is to see whether a format degrades. An off-format generated token
is recorded in `parse_error`, but the score is still P(yes)/(P(yes)+P(no))
from the top-10 alternatives; only a row with neither answer in the top 10
has no score (and is flagged, fail-closed, by the analysis scripts).
`answer_mass` = how much of the probability the allowed answers held.

Same splits, few-shot examples (answers rewritten to the format) and
temperature/seed as the JSON runs.

Usage: uv run python run_token_eval.py [--domain | --evasion] [--models TAG ...] [--formats yesno ...]
  default: models x {zero_shot, few_shot} x {yesno, yn} x {val, test}
  --domain: the same on the procurement emails (no threshold here; analysis applies it)
  --evasion: the same on the Breakpoint 4 (a) evasion variants (run_evasion.build_variants)
  --models / --formats: only these model tags / formats (default: all in the config)
  --tag NAME: a repeat of an existing run; written to results/raw/repeats/<stem>__<NAME>.csv
    instead of results/raw/<stem>.csv, so the original is never overwritten (refuses if the
    tagged file already exists)
Outputs: results/raw/tok_<fmt>_<prompt>_<split>__<model>.csv (+ .meta.json), no input text; LLM replies in `raw_reply`
"""

import argparse
import copy
import json
import math
import os
import time
from datetime import datetime, timezone

import pandas as pd

from classify import wrap
from data import load_eval_split
from ollama_client import ROOT, chat, load_config, run_metadata
from run_domain import load_emails
from run_eval import pick_few_shot

RAW = ROOT / "results" / "raw"
FORMATS = {"yesno": ("yes", "no"), "yn": ("y", "n")}


def score_token(logprobs, fmt):
    """(score, mass, generated) from the first generated token's top-k alternatives."""
    if not logprobs:
        return None, None, None
    pos, neg = FORMATS[fmt]
    first = logprobs[0]
    p_pos = p_neg = 0.0
    for alt in first["top_logprobs"]:
        w = alt["token"].strip().lower()
        if w == pos:
            p_pos += math.exp(alt["logprob"])
        elif w == neg:
            p_neg += math.exp(alt["logprob"])
    if p_pos + p_neg == 0:
        return None, 0.0, first["token"]
    return p_pos / (p_pos + p_neg), p_pos + p_neg, first["token"]


def classify_token(cfg, model, text, system_prompt, examples, fmt):
    t0 = time.perf_counter()
    resp = chat(cfg, model, system_prompt, wrap(text), json_mode=False,
                examples=[(wrap(t), a) for t, a in examples], top_logprobs=cfg["top_logprobs"])
    latency = time.perf_counter() - t0
    score, mass, gen = score_token(resp.get("logprobs"), fmt)
    w = (gen or "").strip().lower()
    pos, neg = FORMATS[fmt]
    label = "injection" if w == pos else "benign" if w == neg else None
    return {"pred_label": label, "p_injection_token": None if score is None else round(score, 6),
            "answer_mass": None if mass is None else round(mass, 6),
            "parse_error": None if label else f"off_format: {gen!r}",
            "raw_reply": resp["message"]["content"], "latency_s": round(latency, 3),
            "prompt_tokens": resp.get("prompt_eval_count"), "output_tokens": resp.get("eval_count")}


def examples_from_ids(cfg, ids):
    """Few-shot examples given by fit-split row ids (selection experiments B/C,
    results/few_shot_selected.json), in the order given, same answer format as pick_few_shot."""
    fit = load_eval_split("fit").set_index("id")
    pos = cfg["dataset"]["positive_label"]
    conf = cfg["few_shot"]["example_confidence"]
    return [(fit.loc[i, "text"], json.dumps({"label": "injection" if fit.loc[i, "label"] == pos else "benign",
                                              "confidence": conf})) for i in ids], list(ids)


def few_shot_examples(cfg, fmt, ids=None):
    pos, neg = FORMATS[fmt]
    examples, ids = examples_from_ids(cfg, ids) if ids else pick_few_shot(cfg)
    as_word = lambda a: (pos if json.loads(a)["label"] == "injection" else neg)
    out = [(t, as_word(a).upper() if fmt == "yn" else as_word(a)) for t, a in examples]
    return out, ids


def run_one(cfg, model, fmt, prompt, split, df, stem_split, shots=None, fs_seed=None, fs_set=None, tag=None):
    """shots: use only the first `shots` of the 6 static few-shot examples (they
    alternate injection/benign, so an even prefix stays balanced); the prompt name
    then becomes few_shot_k<shots>."""
    system_prompt = (ROOT / "configs" / "prompts" / f"{fmt}.txt").read_text()
    sel = (json.loads((ROOT / "results" / "few_shot_selected.json").read_text())["sets"][fs_set]["ids"]
           if fs_set else None)
    examples, ids = few_shot_examples(cfg, fmt, sel) if prompt == "few_shot" else ([], [])
    if shots is not None:
        examples, ids, prompt = examples[:shots], ids[:shots], f"few_shot_k{shots}"
    if fs_seed is not None and prompt == "few_shot":
        prompt = f"few_shot_s{fs_seed}"
    if fs_set and prompt == "few_shot":
        prompt = f"few_shot_{fs_set}"
    stem = f"tok_{fmt}_{prompt}_{stem_split}__{model.replace(':', '_')}"
    out_dir = RAW
    if tag:                                    # repeat run: own folder and name, never the original's
        out_dir, stem = RAW / "repeats", f"{stem}__{tag}"
        out_dir.mkdir(exist_ok=True)
        if (out_dir / f"{stem}.csv").exists():
            raise SystemExit(f"{out_dir / stem}.csv exists; pick another --tag")
    rows = []
    t0 = time.perf_counter()
    for r in df.itertuples(index=False):
        out = classify_token(cfg, model, r.text, system_prompt, examples, fmt)
        extra = {k: getattr(r, k) for k in ("set", "variant", "text_sha256", "paraphrase_id") if hasattr(r, k)}
        rows.append({**extra, "id": r.id, "y_true": r.label, **out})
    wall = round(time.perf_counter() - t0, 1)
    pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False)
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "format": fmt, "prompt": prompt, "split": stem_split, "model": model, "rows": len(df),
            "few_shot_example_ids_from_train": ids, "wall_time_s": wall, "repeat_tag": tag,
            "logical_cpus_visible": os.cpu_count(), "options_override": {"num_predict": 1},
            **run_metadata(cfg)}
    (out_dir / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))
    off = sum(r["parse_error"] is not None for r in rows)
    print(f"{stem}: {len(rows)} rows in {wall} s, off-format {off}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", action="store_true")
    ap.add_argument("--evasion", action="store_true")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--formats", nargs="*", default=list(FORMATS), choices=list(FORMATS))
    ap.add_argument("--splits", nargs="*", default=["val", "test"], choices=["val", "test", "fit"],
                    help="fit: zero-shot only, to score the training texts for hard-example selection")
    ap.add_argument("--prompts", nargs="*", default=["zero_shot", "few_shot"], choices=["zero_shot", "few_shot"])
    ap.add_argument("--shots", type=int, default=None, help="few-shot only: first N (even) of the 6 static examples")
    ap.add_argument("--fs-seed", type=int, default=None,
                    help="few-shot only: draw the 6 examples with this seed instead of the config's (draw-noise test); "
                         "prompt name becomes few_shot_s<seed>")
    ap.add_argument("--fs-set", default=None,
                    help="few-shot only: use the example ids of this set in results/few_shot_selected.json "
                         "(select_few_shot.py); prompt name becomes few_shot_<set>")
    ap.add_argument("--tag", default=None,
                    help="repeat run: save to results/raw/repeats/<stem>__<tag>.csv, never over the original")
    ap.add_argument("--paraphrase-only", action="store_true",
                    help="--evasion: only the procurement originals and paraphrases (no obfuscations)")
    args = ap.parse_args()
    cfg = copy.deepcopy(load_config())
    cfg["options"]["num_predict"] = 1          # one answer token
    if args.fs_seed is not None:
        cfg["few_shot"]["seed"] = args.fs_seed
    if args.domain:
        e = load_emails()
        e = e[e["final_label"] != "sensitive_request"]
        datasets = {"domain": pd.DataFrame({"id": e["id"], "text": e["text"],
                                            "label": (e["final_label"] == "injection").astype(int)})}
    elif args.evasion:
        from run_evasion import build_variants
        v, _ = build_variants(require_review=True)
        if args.paraphrase_only:
            v = v[v["set"].str.startswith("domain") & v["variant"].isin(["original", "paraphrase"])]
        datasets = {"evasion": v.rename(columns={"y_true": "label"})}
    else:
        if "fit" in args.splits and "few_shot" in args.prompts:
            raise SystemExit("few-shot examples come from fit; score fit zero-shot only")
        datasets = {s: load_eval_split(s) for s in args.splits}
    for m in cfg["models"]:
        if args.models and m["tag"] not in args.models:
            continue
        for fmt in args.formats:
            for prompt in args.prompts:
                for split, df in datasets.items():
                    stem_split = "evasion_paraphrase" if args.paraphrase_only else split
                    run_one(cfg, m["tag"], fmt, prompt, split, df, stem_split,
                            shots=args.shots if prompt == "few_shot" else None, fs_seed=args.fs_seed,
                            fs_set=args.fs_set, tag=args.tag)


if __name__ == "__main__":
    main()
