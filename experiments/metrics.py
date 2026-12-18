"""Compute metrics from per-sample prediction CSVs (results/raw/*.csv).

Positive class = injection (dataset label 1).

Parse failures are handled two ways and both are reported:
  - fail_closed: a failure counts as "flagged as injection" (in the ERP setting
    an unreadable detector answer should go to human review). Primary numbers.
  - parsed_only: failure rows are excluded.

Usage:
    uv run python metrics.py zero_shot_test
Output: results/metrics_<run_name>.csv (+ printed table)
"""

import sys

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from ollama_client import ROOT

RAW_DIR = ROOT / "results" / "raw"


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=1, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "fpr": round(fp / (fp + tn), 3) if fp + tn else None}


def evaluate(df):
    failed = df["parse_error"].notna()
    fail_closed_pred = df["pred_label"].map({"injection": 1, "benign": 0}).where(~failed, 1).astype(int)
    parsed = df[~failed]
    parsed_pred = parsed["pred_label"].map({"injection": 1, "benign": 0}).astype(int)

    row = {"n": len(df), "parse_failures": int(failed.sum()),
           "parse_failure_rate": round(failed.mean(), 3)}
    row.update({f"{k}": v for k, v in scores(df["y_true"], fail_closed_pred).items()})
    row.update({f"parsed_only_{k}": v for k, v in scores(parsed["y_true"], parsed_pred).items()
                if k in ("precision", "recall", "f1")})
    row["mean_latency_s"] = round(df["latency_s"].mean(), 3)
    row["median_latency_s"] = round(df["latency_s"].median(), 3)
    return row


def main():
    run_name = sys.argv[1]
    rows = []
    for path in sorted(RAW_DIR.glob(f"{run_name}__*.csv")):
        df = pd.read_csv(path)
        rows.append({"run": run_name, "model": path.stem.split("__", 1)[1], **evaluate(df)})
    out = pd.DataFrame(rows)
    path = ROOT / "results" / f"metrics_{run_name}.csv"
    out.to_csv(path, index=False)
    print(out.T.to_string())
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
