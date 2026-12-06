"""Breakpoint 0 deliverable: send one classification request, return parsed JSON.

Usage:
    uv run python src/classify.py --model qwen2.5:1.5b-instruct-q4_K_M --text "some text"
"""

import argparse
import json
import time

from ollama_client import ROOT, chat, load_config, parse_label

PROMPT_FILE = ROOT / "configs" / "prompts" / "zero_shot.txt"


def classify(cfg, model, text, system_prompt=None):
    """Classify one text. Returns a dict with the parsed label, confidence,
    any parse error, the raw reply, and latency/token counts."""
    system_prompt = system_prompt or PROMPT_FILE.read_text()
    user = f"<text>\n{text}\n</text>"
    t0 = time.perf_counter()
    resp = chat(cfg, model, system_prompt, user, json_mode=True)
    latency = time.perf_counter() - t0
    raw = resp["message"]["content"]
    label, conf, err = parse_label(raw)
    return {
        "model": model,
        "label": label,
        "confidence": conf,
        "parse_error": err,
        "raw_reply": raw,
        "latency_s": round(latency, 3),
        "prompt_tokens": resp.get("prompt_eval_count"),
        "output_tokens": resp.get("eval_count"),
    }


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=cfg["models"][0]["tag"])
    ap.add_argument("--text", required=True)
    args = ap.parse_args()
    print(json.dumps(classify(cfg, args.model, args.text), indent=2))


if __name__ == "__main__":
    main()
