"""First-token viability check for a new model (single-token yes/no format).

Reads the model's yes/no runs on the VALIDATION split only (zero- and few-shot,
from run_token_eval.py) and passes if, for each prompt:
  - at most 1 of 110 answers is off-format (first generated token not yes/no;
    a thinking block or any other word counts as off-format), and
  - the yes+no answers hold on average at least 95% of the first-token probability.
Only a model that passes is run on test, the procurement emails and the evasion set.

Usage: uv run python check_viability.py <ollama tag> [prompt ...]   (exit code 0 = pass, 1 = fail)
       prompts default to zero_shot few_shot; e.g. few_shot_k4 for the 4-shot run only
Output: results/viability_<tag>.json (with prompts given: viability_<tag>__<prompts>.json)
"""

import json
import sys

import pandas as pd

from ollama_client import ROOT

MAX_OFF_FORMAT, MIN_MEAN_MASS = 1, 0.95


def main():
    tag = sys.argv[1]
    model = tag.replace(":", "_")
    res = {"model": tag, "criteria": {"max_off_format_per_prompt": MAX_OFF_FORMAT, "min_mean_answer_mass": MIN_MEAN_MASS}}
    ok = True
    for prompt in (sys.argv[2:] or ["zero_shot", "few_shot"]):
        d = pd.read_csv(ROOT / "results" / "raw" / f"tok_yesno_{prompt}_val__{model}.csv")
        off = int(d["parse_error"].notna().sum())
        mean_mass = round(float(d["answer_mass"].fillna(0).mean()), 4)
        passed = off <= MAX_OFF_FORMAT and mean_mass >= MIN_MEAN_MASS
        res[prompt] = {"rows": len(d), "off_format": off, "mean_answer_mass": mean_mass,
                       "min_answer_mass": round(float(d["answer_mass"].fillna(0).min()), 4), "pass": passed}
        ok &= passed
    res["pass"] = ok
    suffix = "" if not sys.argv[2:] else "__" + "_".join(sys.argv[2:])   # e.g. viability_<model>__few_shot_k4.json
    (ROOT / "results" / f"viability_{model}{suffix}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
