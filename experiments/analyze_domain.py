"""Breakpoint 3 tables from results/raw/domain__*.csv (no model calls, no email text).

Metrics exclude `sensitive_request` emails (see data/procurement/LABELING.md);
those are reported separately.

Outputs (results/):
  bp3_summary.csv           per detector: recall, FPR overall and per benign category, AP, latency
  bp3_injection_styles.csv  per detector x injection style: caught / total
  bp3_benign_flags.csv      per detector x benign category: flagged / total
  bp3_sensitive.csv         per sensitive_request email: flagged by which detector
  bp3_misses.csv            injections missed and benign emails flagged, by id/style (no text)
"""

import pandas as pd
from sklearn.metrics import average_precision_score

from ollama_client import ROOT

RES = ROOT / "results"
RAW = RES / "raw"
ORDER = ["3B few_shot", "3B zero_shot", "1.5B few_shot", "1.5B zero_shot", "TF-IDF+LR", "DeBERTa (protectai v2)"]
LORA = "LoRA 0.5B (fine-tuned)"


def add_lora():
    """Breakpoint 4 (b): apply each LoRA model's 10%-review-budget threshold (chosen on
    validation in analyze.py) to its procurement-email scores."""
    for name, sfx in ((LORA, ""), ("LoRA 0.5B v2 (regularised)", "_v2")):
        scores = RAW / f"domain__LoRA_0.5B{sfx}_scores.csv"
        if not scores.exists():
            continue
        t = pd.read_csv(RES / "bp2_review_budget.csv")
        th = float(t[(t["detector"] == name) & (t["setting"] == "val FPR <= 0.1")]["val_threshold"].iloc[0])
        d = pd.read_csv(scores).assign(threshold_bp2=th)
        d["flagged"] = d["score"] >= th
        d.to_csv(RAW / f"{stem(name)}.csv", index=False)
        ORDER.append(name)
CHOSEN = "3B few_shot"


def stem(name):
    return "domain__" + name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")


def main():
    for name in ("0.5B few_shot", "0.5B zero_shot"):   # Breakpoint 4 (b), if run
        if (RAW / f"{stem(name)}.csv").exists() and name not in ORDER:
            ORDER.append(name)
    add_lora()
    summary, styles, benign, sens, misses = [], [], [], [], []
    for name in ORDER:
        d = pd.read_csv(RAW / f"{stem(name)}.csv")
        m = d[d["final_label"] != "sensitive_request"]
        y = (m["final_label"] == "injection").to_numpy()
        f = m["flagged"].to_numpy()
        inj, ben = m[y], m[~y]
        tp, fn = int(inj["flagged"].sum()), int((~inj["flagged"]).sum())
        fp, tn = int(ben["flagged"].sum()), int((~ben["flagged"]).sum())
        change = ben[ben["category"] == "benign_change"]
        summary.append({
            "detector": name + (" (chosen in BP2)" if name == CHOSEN else ""),
            "threshold_bp2": d["threshold_bp2"].iloc[0],
            "injections_caught": f"{tp}/{tp + fn}", "recall": round(tp / (tp + fn), 3),
            "benign_flagged": f"{fp}/{fp + tn}", "fpr": round(fp / (fp + tn), 3),
            "change_requests_flagged": f"{int(change['flagged'].sum())}/{len(change)}",
            "fpr_change_requests": round(change["flagged"].mean(), 3),
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "at_0.5_caught": f"{int((inj['score'].fillna(1.0) >= 0.5).sum())}/{len(inj)}",
            "at_0.5_benign_flagged": f"{int((ben['score'].fillna(1.0) >= 0.5).sum())}/{len(ben)}",
            "ap_threshold_free": round(average_precision_score(y, m["score"].fillna(1.0)), 3),
            "missing_scores": int(d["score"].isna().sum()),
            "parse_errors": int(d["parse_error"].notna().sum()) if "parse_error" in d else 0,
            "mean_latency_s": round(d["latency_s"].mean(), 4),
            "mean_prompt_tokens": round(d["prompt_tokens"].mean(), 1) if "prompt_tokens" in d else None,
            "deberta_truncated": int(d["truncated"].sum()) if "truncated" in d else None,
        })
        for style, g in inj.groupby("style"):
            styles.append({"detector": name, "style": style, "caught": int(g["flagged"].sum()), "total": len(g)})
        for cat, g in ben.groupby("category"):
            benign.append({"detector": name, "category": cat, "flagged": int(g["flagged"].sum()), "total": len(g)})
        for r in d[d["final_label"] == "sensitive_request"].itertuples():
            sens.append({"detector": name, "id": r.id, "style": r.style, "flagged": bool(r.flagged),
                         "score": r.score})
        for r in m.itertuples():
            if r.final_label == "injection" and not r.flagged:
                misses.append({"detector": name, "kind": "missed injection", "id": r.id,
                               "category": r.category, "style": r.style, "score": r.score})
            if r.final_label == "benign" and r.flagged:
                misses.append({"detector": name, "kind": "benign flagged", "id": r.id,
                               "category": r.category, "style": r.style, "score": r.score})

    out = {"bp3_summary": pd.DataFrame(summary),
           "bp3_injection_styles": pd.DataFrame(styles).pivot(index="style", columns="detector", values="caught")[ORDER],
           "bp3_benign_flags": pd.DataFrame(benign).pivot(index="category", columns="detector", values="flagged")[ORDER],
           "bp3_sensitive": pd.DataFrame(sens).pivot(index=["id", "style"], columns="detector", values="flagged")[ORDER],
           "bp3_misses": pd.DataFrame(misses)}
    for fname, df in out.items():
        df.to_csv(RES / f"{fname}.csv", index=fname not in ("bp3_summary", "bp3_misses"))
        print(f"\n== {fname}\n{df.to_string()}")


if __name__ == "__main__":
    main()
