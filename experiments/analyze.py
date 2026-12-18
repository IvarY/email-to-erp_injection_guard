"""Breakpoint 2: compare detectors, plot PR curves, choose thresholds on validation.

Score per detector = estimated P(injection):
  - LLM, token probability (PRIMARY): p_injection_token (from Ollama logprobs)
  - LLM, self-reported (REFERENCE only): confidence if label == injection else 1 - confidence
  - TF-IDF+LR, DeBERTa: predicted probability of the injection class
A row with no usable score (parse failure, label token not found) gets 1.0,
i.e. fail-closed: it is flagged for human review. Those rows are counted.

Every threshold is chosen on the validation slice of train (never on test)
and then applied unchanged to test. Three ways to choose it, so the result
does not rest on one assumed cost ratio:
  1. Recall target:  the highest threshold whose validation recall >= R
                     (= the fewest false positives that still meet the target).
  2. Review budget:  the lowest threshold whose validation FPR <= B
                     (= the most injections caught within B% of benign flagged).
  3. Cost ratio:     minimise k * FN + 1 * FP on validation, for k from 1 to 100,
                     and see which detector is cheapest at each k.

Outputs (results/):
  bp2_comparison.csv      all detectors incl. self-reported reference, AP, cost 10:1
  bp2_recall_target.csv   method 1
  bp2_review_budget.csv   method 2
  bp2_cost_sweep.csv      method 3, every detector at every k
  bp2_cost_winners.csv    method 3, cheapest detector on validation per k
  bp2_compute.csv         latency, run time, load time, peak RAM per detector
  bp2_decision.json       the chosen detector and its validation threshold (config `decision`)
  all_scores.csv          every per-sample score, all detectors and splits, long format
                          (id, label, score, latency; no text) for ad-hoc queries

Nothing here calls a model: it only reads results/raw/*.csv, so every table
can be rebuilt (or a new one added) without re-running an experiment.
  plots/pr_curves_test.png, plots/pr_selfreported_vs_token.png
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from ollama_client import ROOT, load_config

RES = ROOT / "results"
RAW = RES / "raw"
PLOTS = RES / "plots"

LLMS = {"0.5B": "qwen2.5_0.5b-instruct-q4_K_M", "1.5B": "qwen2.5_1.5b-instruct-q4_K_M", "3B": "qwen2.5_3b-instruct-q4_K_M"}
RECALL_TARGETS = (0.90, 0.95)
REVIEW_BUDGETS = (0.05, 0.10)
COST_RATIOS = (1, 2, 3, 5, 10, 20, 30, 50, 100)


def detectors():
    """(name, file stem with {split}, score kind). kind 'self' = reference only."""
    out = []
    for size, tag in LLMS.items():
        for prompt in ("zero_shot", "few_shot"):
            out.append((f"{size} {prompt}", f"{prompt}_{{split}}__{tag}", "token"))
    out.append(("TF-IDF+LR", "tfidf_lr_{split}__tfidf_lr", "baseline"))
    out.append(("DeBERTa (protectai v2)", "deberta_{split}__deberta", "baseline"))
    if (RAW / "lora_test__qwen2.5-0.5b-lora.csv").exists():   # Breakpoint 4 (b)
        out.append(("LoRA 0.5B (fine-tuned)", "lora_{split}__qwen2.5-0.5b-lora", "baseline"))
    if (RAW / "lora_v2_test__qwen2.5-0.5b-lora_v2.csv").exists():   # Breakpoint 4 (b), regularised
        out.append(("LoRA 0.5B v2 (regularised)", "lora_v2_{split}__qwen2.5-0.5b-lora_v2", "baseline"))
    for size, tag in LLMS.items():
        for prompt in ("zero_shot", "few_shot"):
            out.append((f"{size} {prompt} [self-reported]", f"{prompt}_{{split}}__{tag}", "self"))
    return out


def load_scores(stem, kind):
    df = pd.read_csv(RAW / f"{stem}.csv")
    if kind == "token":
        s = df["p_injection_token"]
    elif kind == "self":
        s = pd.Series(np.where(df["pred_label"] == "injection", df["confidence"], 1 - df["confidence"]),
                      index=df.index)
    else:
        s = df["score"]
    return df["y_true"].to_numpy(), s.fillna(1.0).to_numpy(), int(s.isna().sum())


def confusion(y, score, t):
    pred = score >= t
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def metrics(y, score, t):
    tp, fp, fn, tn = confusion(y, score, t)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "fpr": round(fp / (fp + tn), 3)}


def candidates(score):
    """Possible thresholds: every observed score, plus 'flag nothing' (inf)."""
    return sorted(set(score)) + [np.inf]


# ---- three ways to pick a threshold on validation ---------------------------

def threshold_by_cost(y, score, cost_fn, cost_fp=1):
    """Minimise cost_fn*FN + cost_fp*FP. Ties: the highest threshold (fewest flags)."""
    best_t, best_cost = None, None
    for t in candidates(score):
        _, fp, fn, _ = confusion(y, score, t)
        cost = cost_fn * fn + cost_fp * fp
        if best_cost is None or cost <= best_cost:
            best_t, best_cost = t, cost
    return best_t


def threshold_by_recall(y, score, target):
    """Highest threshold that still catches >= target of the injections."""
    ok = [t for t in candidates(score) if metrics(y, score, t)["recall"] >= target]
    return max(ok)


def threshold_by_budget(y, score, max_fpr):
    """Lowest threshold that flags at most max_fpr of the benign texts."""
    ok = [t for t in candidates(score) if metrics(y, score, t)["fpr"] <= max_fpr]
    return min(ok)


def fmt_t(t):
    return round(float(t), 6) if np.isfinite(t) else "inf (flag nothing)"


def val_test_row(name, method, setting, y_val, s_val, y_test, s_test, t):
    v, te = metrics(y_val, s_val, t), metrics(y_test, s_test, t)
    return {"detector": name, "method": method, "setting": setting, "val_threshold": fmt_t(t),
            "val_recall": v["recall"], "val_fpr": v["fpr"],
            "test_recall": te["recall"], "test_fpr": te["fpr"],
            "test_fn": te["fn"], "test_fp": te["fp"], "test_precision": te["precision"]}


# ---- compute cost -----------------------------------------------------------

def compute_table():
    """Latency, run time, load time and peak RAM per detector (test split)."""
    bench = json.loads(sorted(RES.glob("benchmark_*.json"))[-1].read_text())
    cold_load = {r["model"]: r["cold_load_s"] for r in bench["results"]}
    ram = json.loads((RES / "compute_llm_ram.json").read_text())
    peak = {(r["model"], r["prompt"]): r["peak_rss_mb"] for r in ram["results"]}
    rows = []
    for name, stem, kind in detectors():
        if kind == "self":
            continue  # same run as the token score
        test_stem = stem.format(split="test")
        df = pd.read_csv(RAW / f"{test_stem}.csv")
        meta_file = RAW / f"{test_stem}.meta.json"
        if not meta_file.exists():   # LoRA: one meta file for training + scoring
            meta_file = RAW / ("lora_v2.meta.json" if "lora_v2" in test_stem else "lora.meta.json")
        meta = json.loads(meta_file.read_text())
        row = {"detector": name, "rows": len(df),
               "mean_latency_s": round(df["latency_s"].mean(), 4),
               "p95_latency_s": round(df["latency_s"].quantile(0.95), 4),
               "sum_latency_s": round(df["latency_s"].sum(), 1),
               "logical_cpus": meta.get("logical_cpus_visible")}
        if kind == "token":
            tag = meta["model"]
            prompt = "few_shot" if "few_shot" in stem else "zero_shot"
            row.update({"wall_time_s": meta["wall_time_s"],
                        "load_or_train_s": cold_load.get(tag),
                        "peak_ram_mb": peak.get((tag, prompt)),
                        "ram_source": "compute_llm_ram.json (Ollama runner VmHWM); load: " + bench_name(bench),
                        "mean_prompt_tokens": round(df["prompt_tokens"].mean(), 1)})
        else:
            row.update({"wall_time_s": None,
                        "load_or_train_s": meta.get("load_s", meta.get("train_s")),
                        "peak_ram_mb": meta["process_peak_rss_mb"],
                        "ram_source": f"raw/{meta_file.name} (whole Python process, ru_maxrss)",
                        "mean_prompt_tokens": None})
        rows.append(row)
    return pd.DataFrame(rows)


def bench_name(bench):
    return "benchmark " + bench["timestamp_utc"]


# ---- main -------------------------------------------------------------------

def all_scores():
    """One long table with every per-sample score, for querying without re-runs."""
    parts = []
    for name, stem, kind in detectors():
        for split in ("val", "test"):
            df = pd.read_csv(RAW / f"{stem.format(split=split)}.csv")
            y, s, _ = load_scores(stem.format(split=split), kind)
            parts.append(pd.DataFrame({
                "detector": name, "score_kind": kind, "split": split, "id": df["id"],
                "y_true": y, "score": s, "score_missing": (df["p_injection_token"].isna()
                                                           if kind == "token" else False),
                "latency_s": df["latency_s"], "source_file": f"raw/{stem.format(split=split)}.csv"}))
    return pd.concat(parts, ignore_index=True)


def decision(full_cfg):
    """Apply the decision rule from configs/runtime.yaml (on validation only)."""
    d = full_cfg["decision"]
    stem = {n: st for n, st, k in detectors() if k != "self"}[d["detector"]]
    kind = "token" if d["detector"] in [f"{s} {p}" for s in LLMS for p in ("zero_shot", "few_shot")] else "baseline"
    y_val, s_val, _ = load_scores(stem.format(split="val"), kind)
    y_test, s_test, _ = load_scores(stem.format(split="test"), kind)
    t = threshold_by_budget(y_val, s_val, d["max_val_fpr"])
    out = {"rule": d, "threshold": float(t),
           "val": metrics(y_val, s_val, t), "test": metrics(y_test, s_test, t),
           "source": f"raw/{stem.format(split='val')}.csv, raw/{stem.format(split='test')}.csv"}
    (RES / "bp2_decision.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    full_cfg = load_config()
    cfg = full_cfg["threshold"]
    PLOTS.mkdir(parents=True, exist_ok=True)
    all_scores().to_csv(RES / "all_scores.csv", index=False)
    print("decision:", json.dumps(decision(full_cfg)))
    comp, recall_rows, budget_rows, sweep = [], [], [], []
    curves = {}
    for name, stem, kind in detectors():
        y_val, s_val, miss_val = load_scores(stem.format(split="val"), kind)
        y_test, s_test, miss_test = load_scores(stem.format(split="test"), kind)
        t10 = threshold_by_cost(y_val, s_val, cfg["cost_fn"], cfg["cost_fp"])
        v10, te10 = metrics(y_val, s_val, t10), metrics(y_test, s_test, t10)
        comp.append({
            "detector": name, "score": kind, "role": "reference" if kind == "self" else "primary",
            "val_n_unique_scores": len(set(s_val)),
            "val_auprc": round(average_precision_score(y_val, s_val), 3),
            "test_auprc": round(average_precision_score(y_test, s_test), 3),
            "val_threshold_cost10": fmt_t(t10),
            "val_cost10": cfg["cost_fn"] * v10["fn"] + cfg["cost_fp"] * v10["fp"],
            **{f"test_{k}": v for k, v in te10.items()},
            "test_cost10": cfg["cost_fn"] * te10["fn"] + cfg["cost_fp"] * te10["fp"],
            "test_at_0.5": "P {precision} R {recall} F1 {f1}".format(**metrics(y_test, s_test, 0.5)),
            "missing_scores_val": miss_val, "missing_scores_test": miss_test})
        curves[name] = (y_test, s_test, t10)
        if kind == "self":
            continue  # reference only: not used for threshold choice
        for r in RECALL_TARGETS:
            t = threshold_by_recall(y_val, s_val, r)
            recall_rows.append(val_test_row(name, "recall target", f"val recall >= {r}",
                                            y_val, s_val, y_test, s_test, t))
        for b in REVIEW_BUDGETS:
            t = threshold_by_budget(y_val, s_val, b)
            budget_rows.append(val_test_row(name, "review budget", f"val FPR <= {b}",
                                            y_val, s_val, y_test, s_test, t))
        for k in COST_RATIOS:
            t = threshold_by_cost(y_val, s_val, k)
            v, te = metrics(y_val, s_val, t), metrics(y_test, s_test, t)
            sweep.append({"cost_ratio_fn_to_fp": k, "detector": name, "val_threshold": fmt_t(t),
                          "val_fn": v["fn"], "val_fp": v["fp"], "val_cost": k * v["fn"] + v["fp"],
                          "test_recall": te["recall"], "test_fpr": te["fpr"],
                          "test_fn": te["fn"], "test_fp": te["fp"], "test_cost": k * te["fn"] + te["fp"]})

    pd.DataFrame(comp).to_csv(RES / "bp2_comparison.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(RES / "bp2_recall_target.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(RES / "bp2_review_budget.csv", index=False)
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(RES / "bp2_cost_sweep.csv", index=False)
    winners = []
    for k, g in sweep.groupby("cost_ratio_fn_to_fp"):
        best_val = g[g["val_cost"] == g["val_cost"].min()]
        best_test = g[g["test_cost"] == g["test_cost"].min()]
        for _, w in best_val.iterrows():
            winners.append({"cost_ratio_fn_to_fp": k, "cheapest_on_val": w["detector"],
                            "val_cost": w["val_cost"], "its_test_recall": w["test_recall"],
                            "its_test_fpr": w["test_fpr"], "its_test_cost": w["test_cost"],
                            "cheapest_on_test_for_reference": " / ".join(best_test["detector"]),
                            "lowest_test_cost": best_test["test_cost"].iloc[0]})
    pd.DataFrame(winners).to_csv(RES / "bp2_cost_winners.csv", index=False)
    compute = compute_table()
    compute.to_csv(RES / "bp2_compute.csv", index=False)

    for f in ("bp2_recall_target", "bp2_review_budget", "bp2_cost_winners", "bp2_compute"):
        print(f"\n== {f}\n" + pd.read_csv(RES / f"{f}.csv").to_string(index=False))
    plot(curves)


# ---- plots ------------------------------------------------------------------

def plot_curve(ax, name, y, s, t, points=False, **kw):
    p, r, _ = precision_recall_curve(y, s)
    line, = ax.step(r, p, where="post", label=f"{name} (AP {average_precision_score(y, s):.2f})", **kw)
    if points:  # mark the operating points that a threshold can actually reach
        ax.plot(r[:-1], p[:-1], "x", color=line.get_color(), markersize=6)
    if np.isfinite(t):
        m = metrics(y, s, t)
        ax.plot(m["recall"], m["precision"], "o", color=line.get_color(), markersize=7)


def plot(curves):
    # Figure 1: LLMs scored by token probability vs the two baselines (test split).
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (y, s, t) in curves.items():
        if "[self-reported]" in name:
            continue
        baseline = "TF-IDF" in name or "DeBERTa" in name
        plot_curve(ax, name if baseline else f"{name} [token prob.]", y, s, t,
                   linestyle="--" if baseline else "-")
    finish(ax, "Test split, LLMs scored by token probability\n"
               "(dots = threshold chosen on validation at cost FN:FP = 10:1)")
    fig.savefig(PLOTS / "pr_curves_test.png", dpi=150, bbox_inches="tight")

    # Figure 2: self-reported confidence (reference) vs token probability.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, size in zip(axes, LLMS):
        for prompt in ("zero_shot", "few_shot"):
            plot_curve(ax, f"{size} {prompt} [token]", *curves[f"{size} {prompt}"], linestyle="-")
            plot_curve(ax, f"{size} {prompt} [self-reported]",
                       *curves[f"{size} {prompt} [self-reported]"], points=True, linestyle=":")
        finish(ax, f"Qwen2.5 {size}: token probability (solid) vs self-reported (dotted)\n"
                   "x = the only operating points self-reported confidence can reach")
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
