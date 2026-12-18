"""Shot-count sweep for the chosen Qwen3.5 4B yes/no detector: 0, 2, 4, 6 examples
(first N of the static 6). No model calls, no text.

Per setting: its own 10%-review-budget threshold on validation, then public test,
procurement emails (sensitive requests excluded) and paraphrases (the 19
hand-checked paraphrases vs the 30 original benign emails), plus latency.
0 and 6 shots come from the earlier runs (evasion file filtered to the same 68 rows).
Output: results/shot_sweep_qwen3.5_4b.csv
Also, if the Qwen3.5 9B 4-shot runs exist (scripts/qwen35_9b_runs.sh): the same metrics for
9B 4- and 6-shot next to 4B 4- and 6-shot -> results/qwen3.5_9b_vs_4b.csv
"""

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from analyze import metrics, threshold_by_budget
from ollama_client import ROOT

RAW = ROOT / "results" / "raw"
M4, M9 = "qwen3.5_4b-q4_K_M", "qwen3.5_9b-q4_K_M"
SETTINGS = {0: ("zero_shot", "evasion"), 2: ("few_shot_k2", "evasion_paraphrase"),
            4: ("few_shot_k4", "evasion_paraphrase"), 6: ("few_shot", "evasion")}


def s(df):
    """Missing score or off-format answer -> 1.0 (always flagged), as in analyze_followup.py."""
    return df["p_injection_token"].fillna(1.0).mask(df["parse_error"].notna(), 1.0).to_numpy()


def row(M, k, p, ev, meta):
    if True:
        v, t = pd.read_csv(RAW / f"tok_yesno_{p}_val__{M}.csv"), pd.read_csv(RAW / f"tok_yesno_{p}_test__{M}.csv")
        th = threshold_by_budget(v["y_true"].to_numpy(), s(v), 0.10)
        mt = metrics(t["y_true"].to_numpy(), s(t), th)
        d = pd.read_csv(RAW / f"tok_yesno_{p}_domain__{M}.csv")[["id", "p_injection_token", "parse_error", "latency_s"]].merge(meta, on="id")
        y, f = (d["final_label"] == "injection"), s(d) >= th
        ch = d["category"] == "benign_change"
        e = pd.read_csv(RAW / f"tok_yesno_{p}_{ev}__{M}.csv")
        e = e[e["set"].str.startswith("domain") & e["variant"].isin(["original", "paraphrase"])]
        e = e.assign(score=s(e), flag=s(e) >= th)
        orig = e[(e["set"] == "domain_injection") & (e["variant"] == "original")].set_index("id")["flag"]
        para = e[(e["set"] == "domain_injection") & (e["variant"] == "paraphrase")]
        para_c = para[[bool(orig[i]) for i in para["id"]]]
        ben = e[(e["set"] == "domain_benign") & (e["variant"] == "original")]["score"]
        return {
            "model": M, "shots": k, "val_threshold_10pct": th,
            "val_ap": round(average_precision_score(v["y_true"], s(v)), 3),
            "test_ap": round(average_precision_score(t["y_true"], s(t)), 3),
            "test_recall": mt["recall"], "test_fpr": mt["fpr"],
            "domain_ap": round(average_precision_score(y, s(d)), 3),
            "domain_caught": f"{int((f & y).sum())}/{int(y.sum())}",
            "domain_benign_flagged": f"{int((f & ~y).sum())}/{int((~y).sum())}",
            "domain_change_requests_flagged": f"{int((f & ch).sum())}/{int(ch.sum())}",
            "paraphrases_caught": f"{int(para['flag'].sum())}/{len(para)}",
            "paraphrases_slipped_of_caught_originals": f"{int((~para_c['flag']).sum())}/{len(para_c)}",
            "paraphrase_auc_vs_benign": round(roc_auc_score([1] * len(para) + [0] * len(ben),
                                                            list(para["score"]) + list(ben)), 3),
            "off_format_val_test_domain": int(v["parse_error"].notna().sum() + t["parse_error"].notna().sum()
                                              + pd.read_csv(RAW / f"tok_yesno_{p}_domain__{M}.csv")["parse_error"].notna().sum()),
            "mean_prompt_tokens_test": round(t["prompt_tokens"].mean(), 1),
            "mean_latency_s_test": round(t["latency_s"].mean(), 3),
            "mean_latency_s_domain": round(d["latency_s"].mean(), 3)}


def main():
    meta = pd.read_csv(RAW / "domain__3B_few_shot.csv")[["id", "category", "final_label"]]
    pd.set_option("display.width", 300)
    out = pd.DataFrame([row(M4, k, p, ev, meta) for k, (p, ev) in SETTINGS.items()])
    out.drop(columns="model").to_csv(ROOT / "results" / "shot_sweep_qwen3.5_4b.csv", index=False)
    print(out.to_string(index=False))
    if (RAW / f"tok_yesno_few_shot_k4_evasion_paraphrase__{M9}.csv").exists():
        rs = [row(M4, 4, *SETTINGS[4], meta), row(M4, 6, *SETTINGS[6], meta), row(M9, 4, *SETTINGS[4], meta)]
        if (RAW / f"tok_yesno_few_shot_evasion_paraphrase__{M9}.csv").exists():   # 9B 6 shots
            rs.append(row(M9, 6, "few_shot", "evasion_paraphrase", meta))
        cmp = pd.DataFrame(rs)
        cmp.to_csv(ROOT / "results" / "qwen3.5_9b_vs_4b.csv", index=False)
        print(cmp.to_string(index=False))


if __name__ == "__main__":
    main()
