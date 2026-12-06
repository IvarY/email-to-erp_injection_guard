"""Compare repeated runs of the same model/prompt/split row by row.

Usage: uv run python determinism.py zero_shot_test qwen2.5_1.5b-instruct-q4_K_M
Compares the main run with every results/raw/<run>_<tag>__<model>.csv and
the Breakpoint 1 original in results/raw/bp1/ and the 6-CPU run in
results/raw/cpu6/ (if present).
Output: results/determinism_<run>__<model>.csv
"""

import sys

import pandas as pd

from ollama_client import ROOT

RAW = ROOT / "results" / "raw"


def main():
    run, model = sys.argv[1], sys.argv[2]
    base = pd.read_csv(RAW / f"{run}__{model}.csv")
    others = {p.stem.split("__")[0].removeprefix(run + "_"): p
              for p in RAW.glob(f"{run}_*__{model}.csv")}
    bp1 = RAW / "bp1" / f"{run}__{model}.csv"
    if bp1.exists():
        others["bp1_original_6cpu_no_logprobs"] = bp1
    cpu6 = RAW / "cpu6" / f"{run}__{model}.csv"
    if cpu6.exists():
        others["cpu6_with_logprobs"] = cpu6
    rows = []
    for tag, path in sorted(others.items()):
        o = pd.read_csv(path)
        assert (o["id"] == base["id"]).all()
        rows.append({
            "compared_with": tag,
            "label_diffs": int((o["pred_label"] != base["pred_label"]).sum()),
            "confidence_diffs": int((o["confidence"] != base["confidence"]).sum()),
            "n": len(base),
            "logprobs_requested": "p_injection_token" in o and o["p_injection_token"].notna().any(),
        })
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / f"determinism_{run}__{model}.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
