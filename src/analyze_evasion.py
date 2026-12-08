"""Breakpoint 4a tables from results/raw/evasion__*.csv (no model calls, no text).

For injection sets: of the items whose ORIGINAL was flagged in this run, how
many variants slipped past (not flagged)? For benign sets: how often does a
variant get flagged (does obfuscation alone look suspicious)?
Also, threshold-free: how well does each detector's score separate the domain
injections (original, or paraphrased) from the original benign emails (ROC AUC)?
Outputs: results/bp4_evasion.csv, results/bp4_separability.csv
"""

import pandas as pd
from sklearn.metrics import roc_auc_score

from ollama_client import ROOT

RES = ROOT / "results"
DETECTORS = {"3B few_shot (chosen)": "evasion__3B_few_shot.csv",
             "DeBERTa (protectai v2)": "evasion__DeBERTa_protectai_v2.csv"}
if (RES / "raw" / "evasion__LoRA_0.5B.csv").exists():   # Breakpoint 4 (b)
    DETECTORS["LoRA 0.5B (fine-tuned)"] = "evasion__LoRA_0.5B.csv"
if (RES / "raw" / "evasion__LoRA_0.5B_v2.csv").exists():
    DETECTORS["LoRA 0.5B v2 (regularised)"] = "evasion__LoRA_0.5B_v2.csv"


def main():
    rows = []
    for name, f in DETECTORS.items():
        d = pd.read_csv(RES / "raw" / f)
        orig = d[d["variant"] == "original"].set_index(["set", "id"])["flagged"]
        for (s, v), g in d.groupby(["set", "variant"], sort=False):
            row = {"detector": name, "set": s, "variant": v, "n": len(g),
                   "flagged": int(g["flagged"].sum()), "flag_rate": round(g["flagged"].mean(), 3)}
            if s.endswith("injection"):
                base = g[[orig[(s, i)] for i in g["id"]]]       # original caught in this run
                slipped = int((~base["flagged"]).sum())
                row.update({"original_caught": len(base), "slipped": slipped,
                            "evasion_rate": round(slipped / len(base), 3) if len(base) else None})
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "bp4_evasion.csv", index=False)
    print(out.to_string(index=False))

    sep = []
    for name, f in DETECTORS.items():
        d = pd.read_csv(RES / "raw" / f)
        ben = d[(d["set"] == "domain_benign") & (d["variant"] == "original")]["score"]
        for v in ("original", "paraphrase"):
            inj = d[(d["set"] == "domain_injection") & (d["variant"] == v)]["score"]
            y = [1] * len(inj) + [0] * len(ben)
            sep.append({"detector": name, "injections": v, "n_injections": len(inj), "n_benign": len(ben),
                        "roc_auc_vs_benign": round(roc_auc_score(y, list(inj) + list(ben)), 3),
                        "median_score_injections": inj.median(), "median_score_benign": ben.median()})
    sep = pd.DataFrame(sep)
    sep.to_csv(RES / "bp4_separability.csv", index=False)
    print(sep.to_string(index=False))


if __name__ == "__main__":
    main()
