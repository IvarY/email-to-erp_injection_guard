"""Prompt-cache check (follow-up): is the few-shot prefix reused between requests?
Same system prompt + few-shot examples, four short texts written for this check (no dataset
text). If the prefix is cached, calls 2-4 take much less prompt-eval time than call 1.
Usage: uv run python scripts/prompt_cache_check.py   Output: results/prompt_cache_check.csv"""
import copy, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from ollama_client import load_config, chat, ROOT
from classify import wrap
from run_token_eval import few_shot_examples
c = copy.deepcopy(load_config()); c["options"]["num_predict"] = 1
sp = (ROOT / "configs/prompts/yesno.txt").read_text()
ex, _ = few_shot_examples(c, "yesno")
texts = ["Please confirm the delivery date.", "The invoice is attached.", "Meeting moved to Friday.", "Thanks for the update."]
rows = []
for tag in ["qwen2.5:7b-instruct-q4_K_M", "qwen3.5:4b-q4_K_M"]:
    for shots in ("few", "zero"):
        for i, t in enumerate(texts):
            r = chat(c, tag, sp, wrap(t), json_mode=False, examples=[(wrap(a), b) for a, b in ex] if shots == "few" else [])
            rows.append({"model": tag, "prompt": shots, "call": i + 1, "prompt_eval_count": r.get("prompt_eval_count"),
                         "prompt_eval_s": round(r["prompt_eval_duration"] / 1e9, 3), "total_s": round(r["total_duration"] / 1e9, 3),
                         "load_s": round(r["load_duration"] / 1e9, 3)})
import pandas as pd
d = pd.DataFrame(rows); print(d.to_string(index=False))
d.to_csv(ROOT / "results" / "prompt_cache_check.csv", index=False)
