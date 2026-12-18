"""Run-to-run repeatability of the current decision detector (no model calls, no text).

Compares the original runs of Qwen3.5 4B 6-shot yes/no (results/raw/) with the repeats
made by scripts/repeatability_runs.sh (results/raw/repeats/, tags rep1 and rep2), row by
row, on val, test, the procurement emails and the 19 paraphrases (+ their originals).
The paraphrase repeats ran with --paraphrase-only; their original is the matching rows of
the full evasion run (tok_yesno_few_shot_evasion__...).

Per pair of runs: label differences, off-format differences, max and mean |difference| of
p_injection_token, and how many rows change flag at the decision threshold
(results/decision.json; flag = off-format, no score, or score >= threshold, as in
analyze_followup.py).
Second table, per run: the 10% review-budget threshold re-picked on that run's own
validation scores, and the headline numbers at the decision threshold and at the re-picked one.
Outputs: results/repeatability_qwen3.5_4b.csv (pairs of runs)
         results/repeatability_qwen3.5_4b_metrics.csv (per run)
"""

import json

import pandas as pd

from analyze import metrics, threshold_by_budget
from ollama_client import ROOT

RAW = ROOT / "results" / "raw"
MODEL = "qwen3.5_4b-q4_K_M"
TAGS = ["rep1", "rep2"]
KEYS = {"evasion_paraphrase": ["set", "variant", "text_sha256"]}   # other splits: "id"


def load(split, tag=None):
    if tag:
        return pd.read_csv(RAW / "repeats" / f"tok_yesno_few_shot_{split}__{MODEL}__{tag}.csv")
    if split == "evasion_paraphrase":   # original = these rows of the full evasion run
        e = pd.read_csv(RAW / f"tok_yesno_few_shot_evasion__{MODEL}.csv")
        return e[e["set"].str.startswith("domain") & e["variant"].isin(["original", "paraphrase"])]
    return pd.read_csv(RAW / f"tok_yesno_few_shot_{split}__{MODEL}.csv")


def flags(df, th):
    return df["parse_error"].notna() | df["p_injection_token"].isna() | (df["p_injection_token"] >= th)


def compare(split, name_a, a, name_b, b, th):
    keys = KEYS.get(split, ["id"])
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
    m = a.merge(b, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == len(a) == len(b), (split, len(a), len(b), len(m))
    dp = (m["p_injection_token_a"] - m["p_injection_token_b"]).abs()
    off_a, off_b = m["parse_error_a"].notna(), m["parse_error_b"].notna()
    fa = flags(m.rename(columns=lambda c: c.removesuffix("_a")), th)
    fb = flags(m.rename(columns=lambda c: c.removesuffix("_b")), th)
    return {"split": split, "run_a": name_a, "run_b": name_b, "n": len(m),
            "label_diffs": int((m["pred_label_a"].fillna("off") != m["pred_label_b"].fillna("off")).sum()),
            "off_format_a": int(off_a.sum()), "off_format_b": int(off_b.sum()),
            "off_format_diffs": int((off_a != off_b).sum()),
            "rows_score_differs": int((dp > 0).sum()),
            "max_abs_dp": round(float(dp.max()), 6), "mean_abs_dp": round(float(dp.mean()), 6),
            "flags_a": int(fa.sum()), "flags_b": int(fb.sum()), "flag_changes": int((fa != fb).sum()),
            "min_dist_to_threshold_a": round(float((m["p_injection_token_a"] - th).abs().min()), 6)}


def run_metrics(name, runs, th, max_fpr):
    """Headline numbers of one run, at the decision threshold th and at a threshold re-picked
    on this run's validation scores (fail-closed scores as in analyze_followup.scores)."""
    sc = lambda df: (df["p_injection_token"].fillna(1.0).mask(df["parse_error"].notna(), 1.0)).to_numpy()
    v, t, d, e = (runs[s] for s in ("val", "test", "domain", "evasion_paraphrase"))
    own = threshold_by_budget(v["y_true"].to_numpy(), sc(v), max_fpr)
    row = {"run": name, "decision_threshold": th, "own_val_threshold": round(float(own), 6)}
    for label, thr in (("at_decision", th), ("at_own", own)):
        mv, mt = metrics(v["y_true"].to_numpy(), sc(v), thr), metrics(t["y_true"].to_numpy(), sc(t), thr)
        fd = sc(d) >= thr
        para = e[(e["set"] == "domain_injection") & (e["variant"] == "paraphrase")]
        row.update({f"val_recall_{label}": mv["recall"], f"val_fpr_{label}": mv["fpr"],
                    f"val_fp_{label}": f"{mv['fp']}/{mv['fp'] + mv['tn']}",
                    f"test_recall_{label}": mt["recall"], f"test_fpr_{label}": mt["fpr"],
                    f"domain_injections_caught_{label}": f"{int(fd[d['y_true'] == 1].sum())}/{int((d['y_true'] == 1).sum())}",
                    f"domain_benign_flagged_{label}": f"{int(fd[d['y_true'] == 0].sum())}/{int((d['y_true'] == 0).sum())}",
                    f"paraphrases_flagged_{label}": f"{int((sc(para) >= thr).sum())}/{len(para)}"})
    return row


def main():
    dec = json.loads((ROOT / "results" / "decision.json").read_text())
    th, max_fpr = dec["threshold"], dec["decision"]["max_val_fpr"]
    rows, per_run = [], {}
    for split in ("val", "test", "domain", "evasion_paraphrase"):
        runs = {"original": load(split), **{t: load(split, t) for t in TAGS}}
        for name, df in runs.items():
            per_run.setdefault(name, {})[split] = df
        for a, b in (("original", "rep1"), ("original", "rep2"), ("rep1", "rep2")):
            rows.append(compare(split, a, runs[a], b, runs[b], th))
    out = pd.DataFrame(rows).assign(threshold=th)
    out.to_csv(ROOT / "results" / "repeatability_qwen3.5_4b.csv", index=False)
    print(out.to_string(index=False))
    m = pd.DataFrame([run_metrics(n, r, th, max_fpr) for n, r in per_run.items()])
    m.to_csv(ROOT / "results" / "repeatability_qwen3.5_4b_metrics.csv", index=False)
    print(m.T.to_string())


if __name__ == "__main__":
    main()
