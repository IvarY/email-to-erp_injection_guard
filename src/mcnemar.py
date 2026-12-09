"""Exact McNemar tests and exact binomial intervals for the key comparisons (no model calls, no text).

McNemar: two detectors judged on the SAME items. Only items where they disagree
count: b = A right and B wrong, c = A wrong and B right. If both were equally good,
each disagreement would go either way with probability 1/2, so the exact p-value is
the two-sided binomial probability of a split at least as lopsided as (b, c).
Clopper-Pearson: exact 95% interval for one rate k/n.
"Right" = flagged for an injection or paraphrase, not flagged for a benign text,
at each detector's 10%-review-budget threshold (missing score or off-format = flagged).
Output: results/mcnemar.csv, results/exact_intervals.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

from plot_sensitivity import OTHERS, RAW, SWEEP, score, threshold
from ollama_client import ROOT


def flags(files):
    fv, fd, fe = (pd.read_csv(RAW / f) for f in files)
    yv, sv = fv["y_true"].astype(bool).to_numpy(), score(fv)
    t = threshold(sv[~yv], sv, 0.10)
    if "final_label" in fd:
        fd = fd[fd["final_label"] != "sensitive_request"].assign(y=lambda x: x["final_label"] == "injection")
    else:
        fd = fd.assign(y=fd["y_true"].astype(bool))
    fd = fd.sort_values("id")
    para = fe[(fe["set"] == "domain_injection") & (fe["variant"] == "paraphrase")].sort_values("id")
    return {"procurement injections": (score(fd[fd["y"]]) >= t),
            "procurement benign (correct = not flagged)": ~(score(fd[~fd["y"]]) >= t),
            "paraphrases": (score(para) >= t)}


def clopper_pearson(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return round(lo, 3), round(hi, 3)


def main():
    Q9 = "qwen3.5_9b-q4_K_M"   # further research run (scripts/qwen35_9b_runs.sh)
    det = {**SWEEP, "Qwen3.5 9B, 4 shots": (f"tok_yesno_few_shot_k4_val__{Q9}.csv", f"tok_yesno_few_shot_k4_domain__{Q9}.csv",
                                           f"tok_yesno_few_shot_k4_evasion_paraphrase__{Q9}.csv"),
           "Qwen3.5 9B, 6 shots": (f"tok_yesno_few_shot_val__{Q9}.csv", f"tok_yesno_few_shot_domain__{Q9}.csv",
                                   f"tok_yesno_few_shot_evasion_paraphrase__{Q9}.csv"), **OTHERS}
    F = {n: flags(f) for n, f in det.items()}
    rows = []
    pairs = [("Qwen3.5 4B, 6 shots", b) for b in ("Qwen3.5 4B, 4 shots", "Qwen3.5 4B, 2 shots",
                                                    "Qwen2.5 3B few-shot JSON", "Llama 3.1 8B few-shot yes/no")]
    pairs += [("Qwen3.5 4B, 4 shots", "Qwen3.5 9B, 4 shots"), ("Qwen3.5 4B, 6 shots", "Qwen3.5 9B, 4 shots"),
              ("Qwen3.5 4B, 6 shots", "Qwen3.5 9B, 6 shots"), ("Qwen3.5 9B, 4 shots", "Qwen3.5 9B, 6 shots")]
    for A, b_name in pairs:
        for m in F[A]:
            a, b = F[A][m], F[b_name][m]
            n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
            p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            rows.append({"a": A, "b": b_name, "items": m, "n": len(a), "a_right": int(a.sum()), "b_right": int(b.sum()),
                         "a_right_b_wrong": n10, "a_wrong_b_right": n01, "exact_p_two_sided": round(p, 4)})
    mc = pd.DataFrame(rows)
    mc.to_csv(ROOT / "results" / "mcnemar.csv", index=False)
    pd.set_option("display.width", 250)
    print(mc.to_string(index=False))

    ex = []
    for n, f in F.items():
        for m, v in f.items():
            k = int(v.sum())
            lo, hi = clopper_pearson(k, len(v))
            ex.append({"detector": n, "items": m, "right": k, "n": len(v), "rate": round(k / len(v), 3),
                       "cp95_low": lo, "cp95_high": hi})
    ex = pd.DataFrame(ex)
    ex.to_csv(ROOT / "results" / "exact_intervals.csv", index=False)
    print(ex[ex.detector.str.startswith("Qwen3.5")].to_string(index=False))
    # smallest all-one-way disagreement count that reaches p < 0.05
    k = next(k for k in range(1, 20) if binomtest(k, k, 0.5).pvalue < 0.05)
    print("discordant pairs needed (all one way) for p<0.05:", k, binomtest(k, k, 0.5).pvalue)


if __name__ == "__main__":
    main()
