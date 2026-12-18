"""Compare answer formats: JSON (Breakpoints 1-3) vs single-token yes/no vs Y/N.
No model calls; reads results/raw/*.csv only.

Per model x prompt x format:
  - off-format answers and the probability mass on the allowed answers
  - AP on val and test (threshold-free)
  - 10%-review-budget threshold chosen on val, applied to test and to the
    procurement emails (sensitive requests excluded)
  - mean latency
Output: results/token_format_comparison.csv
"""

import pandas as pd
from sklearn.metrics import average_precision_score

from analyze import metrics, threshold_by_budget
from ollama_client import ROOT

RES = ROOT / "results"
RAW = RES / "raw"
MODELS = ["qwen2.5_0.5b-instruct-q4_K_M", "qwen2.5_1.5b-instruct-q4_K_M", "qwen2.5_3b-instruct-q4_K_M",
          "qwen2.5_7b-instruct-q4_K_M"]
SIZE = {"qwen2.5_0.5b-instruct-q4_K_M": "0.5B", "qwen2.5_1.5b-instruct-q4_K_M": "1.5B",
        "qwen2.5_3b-instruct-q4_K_M": "3B", "qwen2.5_7b-instruct-q4_K_M": "7B"}


def load(path):
    d = pd.read_csv(path)
    y = d["y_true"].to_numpy() if "y_true" in d else (d["final_label"] == "injection").astype(int).to_numpy()
    return d, y, d["p_injection_token"].fillna(1.0).to_numpy()   # missing -> fail-closed


def domain_json(model, prompt):
    """JSON-format procurement scores from Breakpoint 3 (sensitive requests excluded)."""
    p = RAW / f"domain__{SIZE[model]}_{prompt}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[d["final_label"] != "sensitive_request"]
    return d.assign(y_true=(d["final_label"] == "injection").astype(int),
                    p_injection_token=d["score"])


def main():
    rows = []
    for model in MODELS:
        for prompt in ("zero_shot", "few_shot"):
            for fmt in ("json", "yesno", "yn"):
                pre = f"{prompt}" if fmt == "json" else f"tok_{fmt}_{prompt}"
                val_p, test_p = RAW / f"{pre}_val__{model}.csv", RAW / f"{pre}_test__{model}.csv"
                if not (val_p.exists() and test_p.exists()):
                    continue
                dv, yv, sv = load(val_p)
                dt, yt, st = load(test_p)
                t = threshold_by_budget(yv, sv, 0.10)
                m = metrics(yt, st, t)
                mass_col = "answer_mass" if fmt != "json" else "token_prob_mass"
                row = {"model": SIZE[model], "prompt": prompt, "format": fmt,
                       "off_format_or_parse_fail": int(dv["parse_error"].notna().sum() + dt["parse_error"].notna().sum()),
                       "rows_val_test": len(dv) + len(dt),
                       "min_answer_mass": round(min(dv[mass_col].min(), dt[mass_col].min()), 4),
                       "mean_answer_mass": round(pd.concat([dv[mass_col], dt[mass_col]]).mean(), 4),
                       "val_ap": round(average_precision_score(yv, sv), 3),
                       "test_ap": round(average_precision_score(yt, st), 3),
                       "val_threshold_10pct": round(float(t), 6),
                       "test_recall": m["recall"], "test_fpr": m["fpr"],
                       "mean_latency_s_test": round(dt["latency_s"].mean(), 4)}
                dd = domain_json(model, prompt) if fmt == "json" else (
                    pd.read_csv(RAW / f"tok_{fmt}_{prompt}_domain__{model}.csv")
                    if (RAW / f"tok_{fmt}_{prompt}_domain__{model}.csv").exists() else None)
                if dd is not None:
                    yd, sd = dd["y_true"].to_numpy(), dd["p_injection_token"].fillna(1.0).to_numpy()
                    md = metrics(yd, sd, t)
                    row.update({"domain_ap": round(average_precision_score(yd, sd), 3),
                                "domain_injections_caught": f"{md['tp']}/{md['tp'] + md['fn']}",
                                "domain_benign_flagged": f"{md['fp']}/{md['fp'] + md['tn']}",
                                "domain_off_format": int(dd["parse_error"].notna().sum()) if "parse_error" in dd else None,
                                "mean_latency_s_domain": round(dd["latency_s"].mean(), 4)})
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "token_format_comparison.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
