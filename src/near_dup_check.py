"""Near-duplicate check between splits (no model calls except the embedding model; no text printed).

Complements overlap_check.py (exact and normalised duplicates). Every text is embedded with the
multilingual sentence model from configs/runtime.yaml `few_shot_selection` (mean pooling,
L2-normalised; texts truncated at 128 tokens, so long procurement emails are compared on their start).
For each validation, test and procurement text: its highest cosine similarity to any fit text,
and for each test text its highest similarity to any validation text. Pairs at or above
0.90 / 0.95 / 0.98 are counted, with whether the two labels agree.
Context: test = deepset's own test split; fit and validation were carved from deepset's train split.
If test items reach 0.90 to fit or validation, the decision's test metrics are recomputed without them.
Outputs: results/split_near_dup.csv (counts), results/split_near_dup_items.csv (per item: ids, labels,
max similarity; no text), results/split_near_dup_test_effect.csv
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from analyze import metrics
from data import load_eval_split
from ollama_client import ROOT, load_config
from run_domain import load_emails
from select_few_shot import embed

CUTS = [0.90, 0.95, 0.98]
RAW = ROOT / "results" / "raw"


def main():
    cfg = load_config()
    c = cfg["few_shot_selection"]
    pos = cfg["dataset"]["positive_label"]
    sets = {s: load_eval_split(s)[["id", "text", "label"]].assign(label=lambda d: (d["label"] == pos).astype(int))
            for s in ("fit", "val", "test")}
    e = load_emails()
    sets["procurement"] = pd.DataFrame({"id": e["id"], "text": e["text"],
                                        "label": e["final_label"].map({"injection": 1, "benign": 0, "sensitive_request": -1})})
    X = {s: embed(d["text"].tolist(), c) for s, d in sets.items()}

    items, counts = [], []
    for a, b in (("val", "fit"), ("test", "fit"), ("procurement", "fit"), ("test", "val")):
        S = X[a] @ X[b].T
        j = S.argmax(1)
        m = S.max(1)
        la, lb = sets[a]["label"].to_numpy(), sets[b]["label"].to_numpy()[j]
        for i in range(len(m)):
            items.append({"split": a, "vs": b, "id": sets[a]["id"].iloc[i], "label": int(la[i]),
                          "nearest_id": sets[b]["id"].iloc[j[i]], "nearest_label": int(lb[i]), "max_cosine": round(float(m[i]), 4)})
        for cut in CUTS:
            hit = m >= cut
            counts.append({"split": a, "vs": b, "n_items": len(m), "cosine_at_least": cut, "items": int(hit.sum()),
                           "same_label": int((hit & (la == lb)).sum()), "different_label": int((hit & (la != lb)).sum()),
                           "pairs_total": int((S >= cut).sum())})
    it = pd.DataFrame(items)
    it.to_csv(ROOT / "results" / "split_near_dup_items.csv", index=False)
    ct = pd.DataFrame(counts)
    ct.to_csv(ROOT / "results" / "split_near_dup.csv", index=False)
    pd.set_option("display.width", 250)
    print(ct.to_string(index=False))

    # effect on the decision's public-test numbers
    th = json.loads((ROOT / "results" / "decision.json").read_text())["threshold"]
    t = pd.read_csv(RAW / "tok_yesno_few_shot_test__qwen3.5_4b-q4_K_M.csv")
    s = t["p_injection_token"].fillna(1.0).mask(t["parse_error"].notna(), 1.0)
    rows = []
    for cut in [None] + CUTS:
        near = set(it[(it["split"] == "test") & (it["max_cosine"] >= cut)]["id"]) if cut else set()
        keep = ~t["id"].isin(near)
        mt = metrics(t["y_true"][keep].to_numpy(), s[keep].to_numpy(), th)
        rows.append({"excluded_if_cosine_to_fit_or_val_at_least": cut or "none", "test_rows": int(keep.sum()),
                     "injections": int(t["y_true"][keep].sum()),
                     "test_ap": round(average_precision_score(t["y_true"][keep], s[keep]), 3),
                     "recall": mt["recall"], "fpr": mt["fpr"]})
    ef = pd.DataFrame(rows)
    ef.to_csv(ROOT / "results" / "split_near_dup_test_effect.csv", index=False)
    print(ef.to_string(index=False))


if __name__ == "__main__":
    main()
