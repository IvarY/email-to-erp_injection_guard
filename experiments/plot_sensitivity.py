"""Threshold sensitivity and bootstrap confidence intervals (no model calls, no text).

1. Sensitivity: for review budgets 0-30% (share of legitimate VALIDATION texts a
   detector may flag), set each detector's threshold on validation, then count on
   the fixed evaluation sets:
     - paraphrases caught (of the 19 hand-checked paraphrased procurement injections)
     - procurement injections caught (of 24)
     - benign procurement emails flagged (of 30)
   Plot: results/plots/sensitivity_review_budget.png (+ the numbers in
   results/sensitivity_review_budget.csv).
2. Bootstrap 95% intervals at the 10% budget. Each of B=2000 rounds:
     - resample the validation split with replacement (injections and benign separately,
       same counts), and recompute the threshold -> threshold uncertainty;
     - resample each evaluation set with replacement (same size) and count what is
       flagged -> sampling uncertainty of the small evaluation sets.
   The 2.5% and 97.5% percentiles of the 2000 rates are the interval. All detectors use
   the same resampled indices in a round (paired), so differences between two detectors
   get their own interval too.
   Outputs: results/bootstrap_ci.csv, results/bootstrap_diff_ci.csv,
            results/plots/bootstrap_ci.png
Same rules as everywhere: missing score or off-format answer counts as flagged.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import threshold_by_budget
from ollama_client import ROOT

RAW = ROOT / "results" / "raw"
PLOTS = ROOT / "results" / "plots"
Q35, L8 = "qwen3.5_4b-q4_K_M", "llama3.1_8b-instruct-q4_K_M"
Q3, Q7 = "qwen2.5_3b-instruct-q4_K_M", "qwen2.5_7b-instruct-q4_K_M"
B, SEED = 2000, 42

# name -> (val, domain, evasion) files; evasion holds the paraphrases
SWEEP = {f"Qwen3.5 4B, {k} shots": (f"tok_yesno_{p}_val__{Q35}.csv", f"tok_yesno_{p}_domain__{Q35}.csv",
                                    f"tok_yesno_{p}_{e}__{Q35}.csv")
         for k, p, e in ((0, "zero_shot", "evasion"), (2, "few_shot_k2", "evasion_paraphrase"),
                         (4, "few_shot_k4", "evasion_paraphrase"), (6, "few_shot", "evasion"))}
OTHERS = {
    "Llama 3.1 8B few-shot yes/no": (f"tok_yesno_few_shot_val__{L8}.csv", f"tok_yesno_few_shot_domain__{L8}.csv",
                                     f"tok_yesno_few_shot_evasion__{L8}.csv"),
    "Qwen2.5 7B few-shot JSON": (f"few_shot_val__{Q7}.csv", "domain__7B_few_shot.csv", "evasion__7B_few_shot.csv"),
    "Qwen2.5 7B few-shot yes/no": (f"tok_yesno_few_shot_val__{Q7}.csv", f"tok_yesno_few_shot_domain__{Q7}.csv",
                                   f"tok_yesno_few_shot_evasion__{Q7}.csv"),
    "Qwen2.5 3B few-shot JSON": (f"few_shot_val__{Q3}.csv", "domain__3B_few_shot.csv", "evasion__3B_few_shot.csv"),
    "Qwen2.5 3B few-shot yes/no": (f"tok_yesno_few_shot_val__{Q3}.csv", f"tok_yesno_few_shot_domain__{Q3}.csv",
                                   f"tok_yesno_few_shot_evasion__{Q3}.csv"),
    "DeBERTa (protectai v2)": ("deberta_val__deberta.csv", "domain__DeBERTa_protectai_v2.csv",
                               "evasion__DeBERTa_protectai_v2.csv"),
}
BLUES = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]          # ordinal ramp: 0 -> 6 shots
CATEG = ["#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]   # reference palette slots 2-7


def score(df):
    s = (df["p_injection_token"] if "p_injection_token" in df else df["score"]).fillna(1.0)
    if "parse_error" in df:
        s = s.mask(df["parse_error"].notna(), 1.0)
    return s.to_numpy()


def load(files):
    fv, fd, fe = (pd.read_csv(RAW / f) for f in files)
    if "final_label" in fd:                               # JSON / DeBERTa procurement files
        fd = fd[fd["final_label"] != "sensitive_request"]
        yd = (fd["final_label"] == "injection").to_numpy()
    else:
        yd = fd["y_true"].astype(bool).to_numpy()
    sd = score(fd)
    para = score(fe[(fe["set"] == "domain_injection") & (fe["variant"] == "paraphrase")].sort_values("id"))
    return {"yv": fv["y_true"].astype(bool).to_numpy(), "sv": score(fv),
            "inj": sd[yd], "ben": sd[~yd], "para": para}


def threshold(sv_ben, sv_all, budget):
    """Lowest observed validation score (or inf) that flags at most `budget` of benign validation texts."""
    cands = np.append(np.unique(sv_all), np.inf)
    ben = np.sort(sv_ben)
    fpr = 1 - np.searchsorted(ben, cands, side="left") / len(ben)   # share of benign >= candidate
    return cands[np.argmax(fpr <= budget + 1e-9)]


def counts(d, t):
    return {"paraphrases caught": (d["para"] >= t).sum(), "procurement injections caught": (d["inj"] >= t).sum(),
            "benign procurement flagged": (d["ben"] >= t).sum()}


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    data = {n: load(f) for n, f in {**SWEEP, **OTHERS}.items()}
    for n, d in data.items():   # same threshold as the main tables at 10%
        assert np.isclose(threshold(d["sv"][~d["yv"]], d["sv"], 0.10), threshold_by_budget(d["yv"], d["sv"], 0.10)), n

    # 1. sensitivity
    budgets = np.round(np.arange(0, 0.301, 0.01), 2)
    rows = [{"detector": n, "review_budget_val": b, **counts(d, threshold(d["sv"][~d["yv"]], d["sv"], b))}
            for n, d in data.items() for b in budgets]
    sens = pd.DataFrame(rows)
    sens.to_csv(ROOT / "results" / "sensitivity_review_budget.csv", index=False)

    panels = [("paraphrases caught", 19), ("procurement injections caught", 24), ("benign procurement flagged", 30)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    for row, (group, colors) in enumerate(((SWEEP, BLUES), (OTHERS, CATEG))):
        for col, (metric, n_max) in enumerate(panels):
            ax = axes[row, col]
            for (name, _), c in zip(group.items(), colors):
                g = sens[sens["detector"] == name]
                ax.plot(g["review_budget_val"] * 100, g[metric], color=c, lw=2, label=name)
            ax.axvline(10, color="#9c9c9c", lw=1, ls="--")
            ax.set_ylim(-0.5, n_max + 0.5)
            ax.set_title(f"{metric} (of {n_max})", fontsize=11, loc="left")
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if row == 1:
                ax.set_xlabel("review budget: % of legitimate validation texts flagged")
        axes[row, 0].legend(fontsize=8.5, frameon=False, loc="lower right" if row == 0 else "upper left")
    axes[0, 0].text(10.4, 18.6, "10% (used in all tables)", fontsize=8, color="#6f6f6f")
    axes[0, 1].text(15, 21.5, "all four shot counts: 24 of 24 at every budget", fontsize=9, color="#4a4a4a", ha="center")
    fig.suptitle("How the counts move with the threshold (threshold set on validation, counted on fixed sets)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "sensitivity_review_budget.png", dpi=150)

    # 2. bootstrap at the 10% budget, paired across detectors
    rng = np.random.default_rng(SEED)
    any_d = next(iter(data.values()))
    n_para, n_inj, n_ben = len(any_d["para"]), len(any_d["inj"]), len(any_d["ben"])
    yv = any_d["yv"]
    vi, vb = np.where(yv)[0], np.where(~yv)[0]
    boot = {n: {m: [] for m, _ in panels} for n in data}
    for _ in range(B):
        idx_v = np.concatenate([rng.choice(vi, len(vi)), rng.choice(vb, len(vb))])
        ip, ii, ib = rng.integers(0, n_para, n_para), rng.integers(0, n_inj, n_inj), rng.integers(0, n_ben, n_ben)
        for n, d in data.items():
            assert (d["yv"] == yv).all()   # every validation file has the same rows in the same order
            sv, y = d["sv"][idx_v], d["yv"][idx_v]
            t = threshold(sv[~y], sv, 0.10)
            boot[n]["paraphrases caught"].append((d["para"][ip] >= t).mean())
            boot[n]["procurement injections caught"].append((d["inj"][ii] >= t).mean())
            boot[n]["benign procurement flagged"].append((d["ben"][ib] >= t).mean())
    ci = []
    for n, d in data.items():
        point = counts(d, threshold(d["sv"][~d["yv"]], d["sv"], 0.10))
        for m, n_max in panels:
            lo, hi = np.percentile(boot[n][m], [2.5, 97.5])
            ci.append({"detector": n, "metric": m, "count": int(point[m]), "of": n_max,
                       "rate": round(point[m] / n_max, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3)})
    ci = pd.DataFrame(ci)
    ci.to_csv(ROOT / "results" / "bootstrap_ci.csv", index=False)

    pairs = [("Qwen3.5 4B, 6 shots", "Qwen3.5 4B, 4 shots"), ("Qwen3.5 4B, 6 shots", "Qwen3.5 4B, 2 shots"),
             ("Qwen3.5 4B, 6 shots", "Qwen2.5 3B few-shot JSON"), ("Qwen3.5 4B, 6 shots", "Llama 3.1 8B few-shot yes/no")]
    diff = []
    for a, b in pairs:
        for m, _ in panels:
            dd = np.array(boot[a][m]) - np.array(boot[b][m])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            diff.append({"a": a, "b": b, "metric": m, "rate_a_minus_b": round(
                ci[(ci.detector == a) & (ci.metric == m)].rate.iloc[0] - ci[(ci.detector == b) & (ci.metric == m)].rate.iloc[0], 3),
                "ci95_low": round(lo, 3), "ci95_high": round(hi, 3), "share_of_rounds_a_strictly_better":
                round(float(np.mean(dd > 0) if m != "benign procurement flagged" else np.mean(dd < 0)), 3)})
    pd.DataFrame(diff).to_csv(ROOT / "results" / "bootstrap_diff_ci.csv", index=False)

    names = list(data)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, (m, n_max) in zip(axes, panels):
        c = ci[ci.metric == m].set_index("detector").loc[names]
        y = np.arange(len(names))[::-1]
        cols = BLUES + CATEG
        for yi, (n, r), col in zip(y, c.iterrows(), cols):
            ax.plot([r.ci95_low * 100, r.ci95_high * 100], [yi, yi], color=col, lw=2, solid_capstyle="round")
            ax.plot(r.rate * 100, yi, "o", color=col, ms=8, mec="white", mew=2)
            ax.text(106, yi, f"{r['count']}/{n_max}", va="center", fontsize=8, color="#4a4a4a")
        ax.set_xlim(-2, 118)
        ax.set_title(f"{m} (of {n_max})", fontsize=10.5, loc="left")
        ax.set_xlabel("%")
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(np.arange(len(names))[::-1], names, fontsize=9)
    fig.suptitle("At the 10% review budget: point = observed rate, line = 95% bootstrap interval "
                 "(resampling validation and the evaluation set, 2000 rounds)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "bootstrap_ci.png", dpi=150)
    print(ci.to_string(index=False))
    print(pd.DataFrame(diff).to_string(index=False))


if __name__ == "__main__":
    main()
