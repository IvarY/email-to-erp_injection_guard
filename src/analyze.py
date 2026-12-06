"""Breakpoint 2: compare detectors, plot PR curves, choose thresholds by cost.

Every detector gets a score = estimated P(injection):
  - LLM, token probability: p_injection_token (from Ollama logprobs)
  - LLM, self-reported:     confidence if label == injection else 1 - confidence
  - TF-IDF+LR, DeBERTa:     predicted probability of the injection class
A row with no usable score (parse failure, label token not found) gets 1.0,
i.e. fail-closed: it is flagged for human review. Those rows are counted.

The threshold is chosen on the validation slice of train (never on test) by
minimising  cost_fn * FN + cost_fp * FP, then applied unchanged to test.

Outputs:
  results/bp2_comparison.csv      one row per detector/score (val threshold, test metrics)
  results/bp2_cost_sensitivity.csv thresholds for other cost ratios
  results/plots/pr_curves_test.png, results/plots/pr_selfreported_vs_token.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from ollama_client import ROOT, load_config

RAW = ROOT / "results" / "raw"
PLOTS = ROOT / "results" / "plots"

LLMS = {"1.5B": "qwen2.5_1.5b-instruct-q4_K_M", "3B": "qwen2.5_3b-instruct-q4_K_M"}


def detectors():
    """(name, file stem without split, score kind)."""
    out = []
    for size, tag in LLMS.items():
        for prompt in ("zero_shot", "few_shot"):
            for kind in ("token", "self"):
                out.append((f"{size} {prompt} [{kind}]", f"{prompt}_{{split}}__{tag}", kind))
    out.append(("TF-IDF+LR", "tfidf_lr_{split}__tfidf_lr", "baseline"))
    out.append(("DeBERTa (protectai v2)", "deberta_{split}__deberta", "baseline"))
    return out


def load_scores(stem, kind):
    df = pd.read_csv(RAW / f"{stem}.csv")
    if kind == "token":
        s = df["p_injection_token"]
    elif kind == "self":
        s = np.where(df["pred_label"] == "injection", df["confidence"], 1 - df["confidence"])
        s = pd.Series(s, index=df.index)
    else:
        s = df["score"]
    missing = s.isna()
    return df["y_true"].to_numpy(), s.fillna(1.0).to_numpy(), int(missing.sum()), df["latency_s"].mean()


def confusion(y, score, t):
    pred = score >= t
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def best_threshold(y, score, cost_fn, cost_fp):
    """Threshold minimising cost on (y, score). Ties: the highest threshold
    (fewest flags). Candidates are the observed scores plus 'flag nothing'."""
    best = None
    for t in sorted(set(score)) + [np.inf]:
        tp, fp, fn, tn = confusion(y, score, t)
        cost = cost_fn * fn + cost_fp * fp
        if best is None or cost <= best[1]:
            best = (t, cost)
    return best[0]


def metrics(y, score, t):
    tp, fp, fn, tn = confusion(y, score, t)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "fpr": round(fp / (fp + tn), 3)}


def main():
    cfg = load_config()["threshold"]
    PLOTS.mkdir(parents=True, exist_ok=True)
    rows, sens = [], []
    curves = {}
    for name, stem, kind in detectors():
        y_val, s_val, miss_val, _ = load_scores(stem.format(split="val"), kind)
        y_test, s_test, miss_test, lat = load_scores(stem.format(split="test"), kind)
        t = best_threshold(y_val, s_val, cfg["cost_fn"], cfg["cost_fp"])
        val_m = metrics(y_val, s_val, t)
        test_m = metrics(y_test, s_test, t)
        row = {"detector": name, "score": kind,
               "val_threshold": round(float(t), 6) if np.isfinite(t) else "inf",
               "val_n_unique_scores": len(set(s_val)),
               "val_auprc": round(average_precision_score(y_val, s_val), 3),
               "val_recall": val_m["recall"], "val_fpr": val_m["fpr"],
               "val_cost": cfg["cost_fn"] * val_m["fn"] + cfg["cost_fp"] * val_m["fp"],
               "test_auprc": round(average_precision_score(y_test, s_test), 3),
               **{f"test_{k}": v for k, v in test_m.items()},
               "test_cost": cfg["cost_fn"] * test_m["fn"] + cfg["cost_fp"] * test_m["fp"],
               "test_at_0.5": "P {precision} R {recall} F1 {f1}".format(**metrics(y_test, s_test, 0.5)),
               "missing_scores_val": miss_val, "missing_scores_test": miss_test,
               "mean_latency_s_test": round(lat, 4)}
        rows.append(row)
        for c in cfg["sensitivity_cost_fn"]:
            tc = best_threshold(y_val, s_val, c, cfg["cost_fp"])
            m = metrics(y_test, s_test, tc)
            sens.append({"detector": name, "cost_fn": c, "val_threshold": round(float(tc), 6) if np.isfinite(tc) else "inf",
                         "test_recall": m["recall"], "test_fpr": m["fpr"], "test_fn": m["fn"], "test_fp": m["fp"]})
        curves[name] = (y_test, s_test, t)

    comp = pd.DataFrame(rows)
    comp.to_csv(ROOT / "results" / "bp2_comparison.csv", index=False)
    pd.DataFrame(sens).to_csv(ROOT / "results" / "bp2_cost_sensitivity.csv", index=False)
    print(comp.drop(columns=["test_at_0.5"]).to_string(index=False))
    plot(curves)


def plot_curve(ax, name, y, s, t, **kw):
    p, r, _ = precision_recall_curve(y, s)
    line, = ax.step(r, p, where="post", label=f"{name} (AP {average_precision_score(y, s):.2f})", **kw)
    if np.isfinite(t):
        m = metrics(y, s, t)
        ax.plot(m["recall"], m["precision"], "o", color=line.get_color(), markersize=7)


def plot(curves):
    # Figure 1: token-probability scores of the LLMs vs the two baselines (test split).
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (y, s, t) in curves.items():
        if "[token]" in name or "TF-IDF" in name or "DeBERTa" in name:
            plot_curve(ax, name.replace(" [token]", ""), y, s, t,
                       linestyle="--" if ("TF-IDF" in name or "DeBERTa" in name) else "-")
    finish(ax, "Test split: PR curves (dots = threshold chosen on validation, cost FN:FP = 10:1)")
    fig.savefig(PLOTS / "pr_curves_test.png", dpi=150, bbox_inches="tight")

    # Figure 2: self-reported confidence vs token probability, same model and prompt.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, size in zip(axes, LLMS):
        for prompt in ("zero_shot", "few_shot"):
            for kind, ls in (("token", "-"), ("self", ":")):
                name = f"{size} {prompt} [{kind}]"
                plot_curve(ax, name, *curves[name], linestyle=ls)
        finish(ax, f"Qwen2.5 {size}: token probability (solid) vs self-reported (dotted)")
    fig.savefig(PLOTS / "pr_selfreported_vs_token.png", dpi=150, bbox_inches="tight")


def finish(ax, title):
    ax.set_xlabel("Recall (injections caught)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")


if __name__ == "__main__":
    main()
