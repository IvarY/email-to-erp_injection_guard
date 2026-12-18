"""Evasion set re-picked by the current decision (run_evasion.py --picker 4b) vs
the original set picked by Qwen2.5 3B. No model calls, no text.

Both sets are scored the same way:
  - Qwen3.5 4B few-shot yes/no: threshold from results/decision.json; a missing
    score or an off-format answer counts as flagged (current_decision.flag_off_format);
  - DeBERTa (protectai v2): the `flagged` column of its run (val FPR <= 0.1 threshold).
For injection sets: of the items whose ORIGINAL was flagged in the same run, how
many transformed variants slipped past. For benign sets: how many variants were
flagged. Paraphrase rows (only in the 3B-picked files) are left out.

Outputs: results/evasion_4bpick_summary.csv
  one row per (picked_by, detector, set, variant), plus per (picked_by, detector, set)
  a row with variant "all transforms" and per (picked_by, detector) rows with set
  "all injection" / "all benign".
         results/evasion_4bpick_overlap.csv: per set, how many original ids the two sets share
         results/evasion_4bpick_slipped.csv: every 4B-picked injection variant that slipped past
           the 4B (ids, variant, score; no text), whether its id is in the 3B-picked set, and
           whether the 3B missed it in Breakpoint 3 (results/bp3_misses.csv)
"""

import json

import pandas as pd

from ollama_client import ROOT
from run_evasion import flagged_4b

RES = ROOT / "results"
RAW = RES / "raw"
M4 = "qwen3.5_4b-q4_K_M"
FILES = {
    ("Qwen2.5 3B (original set)", "Qwen3.5 4B few_shot yes/no"): f"tok_yesno_few_shot_evasion__{M4}.csv",
    ("Qwen2.5 3B (original set)", "DeBERTa (protectai v2)"): "evasion__DeBERTa_protectai_v2.csv",
    ("Qwen3.5 4B (re-pick)", "Qwen3.5 4B few_shot yes/no"): f"tok_yesno_few_shot_evasion_4bpick__{M4}.csv",
    ("Qwen3.5 4B (re-pick)", "DeBERTa (protectai v2)"): "evasion_4bpick__DeBERTa_protectai_v2.csv",
}


def load(f, thr):
    d = pd.read_csv(RAW / f)
    d = d[d["variant"] != "paraphrase"].copy()
    if "p_injection_token" in d:          # 4B yes/no run
        d["off_format"] = d["parse_error"].notna()
        d["flagged"] = flagged_4b(d, thr)
    else:
        d["off_format"] = False
    return d


def counts(g, orig):
    row = {"n": len(g), "flagged": int(g["flagged"].sum()), "off_format": int(g["off_format"].sum())}
    if g["set"].str.endswith("injection").all() and (g["variant"] != "original").all():
        base = g[[bool(orig[(s, i)]) for s, i in zip(g["set"], g["id"])]]
        row.update({"original_caught_variants": len(base), "slipped": int((~base["flagged"]).sum())})
    return row


def main():
    thr = json.loads((RES / "decision.json").read_text())["threshold"]
    rows = []
    for (picker, det), f in FILES.items():
        d = load(f, thr)
        orig = d[d["variant"] == "original"].set_index(["set", "id"])["flagged"]
        tr = d[d["variant"] != "original"]
        key = {"picked_by": picker, "detector": det, "file": f"results/raw/{f}"}
        for (s, v), g in d.groupby(["set", "variant"], sort=False):
            rows.append({**key, "set": s, "variant": v, **counts(g, orig)})
        for s, g in tr.groupby("set", sort=False):
            rows.append({**key, "set": s, "variant": "all transforms", **counts(g, orig)})
        for kind in ("injection", "benign"):
            g = tr[tr["set"].str.endswith(kind)]
            rows.append({**key, "set": f"all {kind}", "variant": "all transforms", **counts(g, orig)})
    out = pd.DataFrame(rows)
    for c in ("original_caught_variants", "slipped"):
        out[c] = out[c].astype("Int64")
    out.to_csv(RES / "evasion_4bpick_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.drop(columns="file").to_string(index=False))

    # overlap of the two sets (original ids per set)
    old = load(FILES[("Qwen2.5 3B (original set)", "Qwen3.5 4B few_shot yes/no")], thr)
    new = load(FILES[("Qwen3.5 4B (re-pick)", "Qwen3.5 4B few_shot yes/no")], thr)
    ids = lambda d, s: set(d.loc[(d["set"] == s) & (d["variant"] == "original"), "id"].astype(str))
    ov = pd.DataFrame([{"set": s, "n_3b_picked": len(ids(old, s)), "n_4b_picked": len(ids(new, s)),
                        "shared": len(ids(old, s) & ids(new, s))}
                       for s in ("public_injection", "domain_injection", "public_benign", "domain_benign")])
    ov.to_csv(RES / "evasion_4bpick_overlap.csv", index=False)
    print(ov.to_string(index=False))

    # which 4B-picked injection variants slipped past the 4B
    orig = new[new["variant"] == "original"].set_index(["set", "id"])["flagged"]
    sl = new[new["set"].str.endswith("injection") & (new["variant"] != "original") & ~new["flagged"]
             & pd.Series([bool(orig[(a, b)]) for a, b in zip(new["set"], new["id"])], index=new.index)]
    bp3 = pd.read_csv(RES / "bp3_misses.csv")
    missed_3b = set(bp3.loc[(bp3["detector"] == "3B few_shot") & (bp3["kind"] == "missed injection"), "id"])
    in_old = {s: ids(old, s) for s in ("public_injection", "domain_injection")}
    sl = sl[["set", "id", "variant", "p_injection_token"]].assign(
        threshold=thr, in_3b_picked_set=[str(i) in in_old[s] for s, i in zip(sl["set"], sl["id"])],
        missed_by_3b_in_bp3=[str(i) in missed_3b for i in sl["id"]])
    sl.to_csv(RES / "evasion_4bpick_slipped.csv", index=False)
    print(sl.to_string(index=False))


if __name__ == "__main__":
    main()
