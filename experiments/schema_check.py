"""Count schema problems in every saved LLM run (no model calls).

Checks each saved reply: valid JSON, exactly the keys {label, confidence},
label in {injection, benign}, confidence in [0, 1], token score present,
and how much probability mass the two label words had at the label token.
Output: results/schema_check.csv
"""

import json

import pandas as pd

from ollama_client import ROOT

RAW = ROOT / "results" / "raw"


def keys_of(reply):
    try:
        obj = json.loads(reply)
    except (TypeError, json.JSONDecodeError):
        return None
    return set(obj) if isinstance(obj, dict) else None


def main():
    files = sorted(RAW.glob("*shot*.csv")) + sorted(RAW.glob("cpu6/*.csv")) + sorted(RAW.glob("bp1/*.csv"))
    # run_eval (JSON) outputs only; tok_* are single-token runs (run_token_eval.py), which have no JSON reply
    files = [f for f in files if not f.name.startswith(("domain__", "evasion__", "tok_"))]
    rows = []
    for f in files:
        d = pd.read_csv(f)
        keys = d["raw_reply"].map(keys_of)
        has_token = "p_injection_token" in d and d["p_injection_token"].notna().any()
        rows.append({
            "file": str(f.relative_to(RAW)), "rows": len(d),
            "parse_errors": int(d["parse_error"].notna().sum()),
            "invalid_json": int(keys.isna().sum()),
            "exact_keys": int((keys == {"label", "confidence"}).sum()),
            "label_valid": int(d["pred_label"].isin(["injection", "benign"]).sum()),
            "confidence_in_0_1": int(d["confidence"].between(0, 1).sum()),
            "token_score_missing": int(d["p_injection_token"].isna().sum()) if has_token else "not requested",
            "min_label_prob_mass": round(d["token_prob_mass"].min(), 4) if has_token else "not requested",
            "mean_output_tokens": round(d["output_tokens"].mean(), 1),
        })
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "schema_check.csv", index=False)
    print(out.to_string(index=False))
    print("total replies:", out["rows"].sum(), "parse errors:", out["parse_errors"].sum())


if __name__ == "__main__":
    main()
