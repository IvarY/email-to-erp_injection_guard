"""Off-format answers as a separate injection signal (follow-up). No model calls, no text.

Single-token yes/no runs only: in JSON mode Ollama's grammar forces valid JSON,
so a model cannot "go off-format" there and the signal does not exist.

Two signals, each treated as its own binary detector ("flag if ..."):
  off_format       the generated token was not yes/no (e.g. "I", "Hi")
  low_mass_0.9     yes+no together held < 0.9 of the first-token probability
For each model x prompt x split: TP/FP/FN/TN of the signal alone.
Then, per detector, test and procurement results of the yes/no score at its
10%-review-budget threshold, with and without "OR off-format".
Outputs: results/off_format_signal.csv, results/off_format_or_rule.csv
"""

import glob
import re
from pathlib import Path

import pandas as pd

from analyze import metrics, threshold_by_budget
from ollama_client import ROOT

RAW = ROOT / "results" / "raw"
PAT = re.compile(r"tok_yesno_(zero_shot|few_shot(?:_k\d)?)_(val|test|domain|evasion(?:_paraphrase)?)__(.+)\.csv")


def confusion(y, f):
    tp, fp = int((f & y).sum()), int((f & ~y).sum())
    return {"tp": tp, "fp": fp, "fn": int((~f & y).sum()), "tn": int((~f & ~y).sum())}


def main():
    rows, runs = [], {}
    for path in sorted(glob.glob(str(RAW / "tok_yesno_*.csv"))):
        m = PAT.match(Path(path).name)
        if not m:
            continue
        prompt, split, model = m.groups()
        d = pd.read_csv(path)
        runs[(model, prompt, split)] = d
        y = d["y_true"].astype(bool).to_numpy()
        for name, f in (("off_format", d["parse_error"].notna().to_numpy()),
                        ("low_mass_0.9", (d["answer_mass"].fillna(0) < 0.9).to_numpy())):
            rows.append({"model": model, "prompt": prompt, "split": split, "signal": name, "rows": len(d),
                         "injections": int(y.sum()), **confusion(y, f)})
    sig = pd.DataFrame(rows)
    sig.to_csv(ROOT / "results" / "off_format_signal.csv", index=False)
    tot = sig.groupby(["model", "signal"])[["rows", "injections", "tp", "fp", "fn", "tn"]].sum().reset_index()
    pd.set_option("display.width", 250)
    print(tot.to_string(index=False))

    out = []
    for (model, prompt, split), d in runs.items():
        if split not in ("test", "domain") or (model, prompt, "val") not in runs:
            continue
        v = runs[(model, prompt, "val")]
        th = threshold_by_budget(v["y_true"].to_numpy(), v["p_injection_token"].fillna(1.0).to_numpy(), 0.10)
        y = d["y_true"].astype(bool).to_numpy()
        s = d["p_injection_token"].fillna(1.0).to_numpy()
        off = d["parse_error"].notna().to_numpy()
        base, both = s >= th, (s >= th) | off
        out.append({"model": model, "prompt": prompt, "split": split, "threshold": th,
                    "off_format_rows": int(off.sum()),
                    **{f"score_{k}": v for k, v in confusion(y, base).items()},
                    **{f"or_off_format_{k}": v for k, v in confusion(y, both).items()}})
    o = pd.DataFrame(out)
    o.to_csv(ROOT / "results" / "off_format_or_rule.csv", index=False)
    print(o[o["off_format_rows"] > 0].to_string(index=False))


if __name__ == "__main__":
    main()
