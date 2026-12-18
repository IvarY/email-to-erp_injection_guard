"""Check for duplicate texts within and between fit, val and test (no text printed).
'normalized' = lower-cased, whitespace collapsed. Near-duplicates are NOT checked.
Output: results/split_overlap.csv"""
import re

import pandas as pd

from data import load_eval_split
from ollama_client import ROOT


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


S = {k: load_eval_split(k)["text"] for k in ("fit", "val", "test")}
rows = [{"pair": f"{a}-{b}", "exact_overlap": len(set(S[a]) & set(S[b])),
         "normalized_overlap": len(set(map(norm, S[a])) & set(map(norm, S[b])))}
        for a, b in (("fit", "val"), ("fit", "test"), ("val", "test"))]
rows += [{"pair": f"{k} (within)", "exact_overlap": len(v) - v.nunique(),
          "normalized_overlap": len(v) - v.map(norm).nunique()} for k, v in S.items()]
pd.DataFrame(rows).to_csv(ROOT / "results" / "split_overlap.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
