"""Few-shot draw noise for the chosen Qwen3.5 4B yes/no detector (no model calls, no text).

Five draws of 6 examples from the fit split: the decision's draw (seed 42) and four new
ones (seeds 1-4, scripts/few_shot_draws_runs.sh). Each draw gets its own 10%-review-budget
threshold on validation (off-format = flagged) and is scored exactly like the shot sweep
(analyze_shots.row). Then the spread across the five draws, to see whether the
2/4/6-shot differences in results/shot_sweep_qwen3.5_4b.csv are larger than draw noise.
Output: results/few_shot_draws_qwen3.5_4b.csv (one row per draw),
        results/few_shot_draws_summary.csv (mean, sd, min, max per metric, plus the 2- and 4-shot values)
If the rule-based selections exist (select_few_shot.py, scripts/few_shot_selection_runs.sh), they are
scored the same way and placed against the 5-draw range: results/few_shot_selection_qwen3.5_4b.csv
"""

import json

import pandas as pd

from analyze_shots import M4, RAW, SETTINGS, row
from ollama_client import ROOT

SEEDS = [42, 1, 2, 3, 4]
COUNTS = ["domain_caught", "domain_benign_flagged", "domain_change_requests_flagged", "paraphrases_caught"]
NUM = ["val_threshold_10pct", "val_ap", "test_ap", "test_recall", "test_fpr", "domain_ap",
       "paraphrase_auc_vs_benign", "mean_latency_s_test"]


def main():
    meta = pd.read_csv(RAW / "domain__3B_few_shot.csv")[["id", "category", "final_label"]]
    rows = []
    for s in SEEDS:
        p, ev = ("few_shot", "evasion") if s == 42 else (f"few_shot_s{s}", "evasion_paraphrase")
        r = row(M4, 6, p, ev, meta)
        ids = json.loads((RAW / f"tok_yesno_{p}_val__{M4}.meta.json").read_text())["few_shot_example_ids_from_train"]
        rows.append({"seed": s, "example_ids": " ".join(map(str, ids)), **r})
    d = pd.DataFrame(rows)
    for c in COUNTS:                                   # "k/n" -> k, for the summary
        d[c + "_k"] = d[c].str.split("/").str[0].astype(int)
    d.drop(columns=[c + "_k" for c in COUNTS]).to_csv(ROOT / "results" / "few_shot_draws_qwen3.5_4b.csv", index=False)

    other = {k: row(M4, k, *SETTINGS[k], meta) for k in (2, 4)}
    summ = []
    for c in NUM + [c + "_k" for c in COUNTS]:
        base = c[:-2] if c.endswith("_k") else c
        val = lambda r: int(r[base].split("/")[0]) if c.endswith("_k") else r[base]
        summ.append({"metric": base + (" (count)" if c.endswith("_k") else ""),
                     "mean_5_draws": round(d[c].mean(), 3), "sd": round(d[c].std(ddof=1), 3),
                     "min": d[c].min(), "max": d[c].max(), "seed_42_decision": d.loc[d.seed == 42, c].item(),
                     "2_shots_seed_42": val(other[2]), "4_shots_seed_42": val(other[4])})
    s = pd.DataFrame(summ)
    s.to_csv(ROOT / "results" / "few_shot_draws_summary.csv", index=False)
    pd.set_option("display.width", 300)
    print(d.drop(columns=[c + "_k" for c in COUNTS]).to_string(index=False))
    print(s.to_string(index=False))

    sets = ["cluster", "hard_extreme", "hard_mid"]
    if all((RAW / f"tok_yesno_few_shot_{x}_evasion_paraphrase__{M4}.csv").exists() for x in sets):
        sel = []
        for x in sets:
            r = row(M4, 6, f"few_shot_{x}", "evasion_paraphrase", meta)
            ids = json.loads((RAW / f"tok_yesno_few_shot_{x}_val__{M4}.meta.json").read_text())["few_shot_example_ids_from_train"]
            sel.append({"selection": x, "example_ids": " ".join(map(str, ids)), **r})
        sel = pd.DataFrame(sel)
        rng = pd.DataFrame([{"selection": "random draws: min", **{c: d[c].min() for c in NUM}},
                            {"selection": "random draws: mean", **{c: round(d[c].mean(), 3) for c in NUM}},
                            {"selection": "random draws: max", **{c: d[c].max() for c in NUM}}])
        for c in COUNTS:
            k = d[c + "_k"]
            n = d[c].iloc[0].split("/")[1]
            rng[c] = [f"{k.min()}/{n}", f"{round(k.mean(), 1)}/{n}", f"{k.max()}/{n}"]
        out = pd.concat([sel, rng], ignore_index=True)
        out.to_csv(ROOT / "results" / "few_shot_selection_qwen3.5_4b.csv", index=False)
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
