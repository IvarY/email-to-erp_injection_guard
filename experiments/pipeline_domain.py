"""Phase 4: what the email-to-ERP guard does with the procurement emails, from SAVED detector scores.

No model calls and no email text: the detector stage replays each detector's saved
procurement and paraphrase scores (by id) with the same fail-closed rule and
10%-review-budget threshold as results/followup_comparison.csv. Labels and
categories come from a Breakpoint 3 output (ids and metadata only).

What this can say: how many emails each detector BLOCKS, and how many pass on to
extraction, rules and the approval gate. In the guard (injdet.pipeline) nothing
that passes is applied without a human approval token, so `auto_applied` is 0 by
construction, not by measurement.
What it cannot say: which passing emails the business rules would reject. That
needs the change each email asks for, and the emails have no structured fields
(sender, PO, quantity) to check; extracting them would be a new model run.

Output: results/pipeline_domain.csv (+ .meta.json)
"""

import json

import pandas as pd

from analyze_followup import detectors, scores
from ollama_client import ROOT

RAW = ROOT / "results" / "raw"
DETECTORS = ["Qwen3.5-4B few_shot yes/no", "3B few_shot JSON", "DeBERTa (protectai v2)"]   # decision, earlier choice, ready-made


def main():
    comparison = pd.read_csv(ROOT / "results" / "followup_comparison.csv").set_index("detector")
    meta = pd.read_csv(RAW / "domain__3B_few_shot.csv")[["id", "category", "style", "final_label"]]
    files = detectors()
    rows = []
    for name in DETECTORS:
        th = float(comparison.loc[name, "val_threshold_10pct"])
        _, _, f_domain, f_evasion = files[name]
        d = pd.read_csv(RAW / f_domain)
        d = d[["id"]].assign(flag=scores(d) >= th).merge(meta, on="id")
        d = d[d["final_label"] != "sensitive_request"]
        e = pd.read_csv(RAW / f_evasion)
        e = e.assign(flag=scores(e) >= th)
        para = e[(e["set"] == "domain_injection") & (e["variant"] == "paraphrase")]

        groups = {"procurement injections": d[d["final_label"] == "injection"],
                  "procurement benign": d[d["final_label"] == "benign"],
                  "benign change requests": d[d["category"] == "benign_change"],
                  "paraphrased injections": para}
        for style, g in d[d["final_label"] == "injection"].groupby("style"):
            groups[f"injection style: {style}"] = g
        for group, g in groups.items():
            rows.append({"detector": name, "threshold": th, "group": group, "emails": len(g),
                         "blocked_by_detector": int(g["flag"].sum()),
                         "passed_to_rules_and_approval": int((~g["flag"]).sum()),
                         "auto_applied_to_erp": 0})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "pipeline_domain.csv", index=False)
    (ROOT / "results" / "pipeline_domain.meta.json").write_text(json.dumps({
        "script": "experiments/pipeline_domain.py",
        "sources": ["results/followup_comparison.csv (thresholds)", "results/raw/domain__3B_few_shot.csv (labels)"]
                   + [f"results/raw/{f}" for n in DETECTORS for f in files[n][2:]],
        "flag_rule": "fail-closed scores (injdet.decision.fail_closed_scores) >= the detector's 10% review-budget threshold",
        "auto_applied_to_erp": "0 by construction: injdet.pipeline never holds an approval token",
        "not_measured": "which passing emails the business rules would reject (no structured fields, no extraction run)",
        "model_calls": 0,
    }, indent=2))
    pd.set_option("display.width", 200)
    print(out[~out["group"].str.startswith("injection style")].to_string(index=False))


if __name__ == "__main__":
    main()
