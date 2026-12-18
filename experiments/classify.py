"""Classify one text with an Ollama model and return parsed JSON.

Usage:
    uv run python experiments/classify.py --model qwen2.5:1.5b-instruct-q4_K_M --text "some text"
"""

import argparse
import json

from injdet.detectors import JsonDetector
from injdet.scoring import wrap  # noqa: F401  (re-exported: other scripts import wrap from here)
from ollama_client import ROOT, client_for, load_config, think_setting

PROMPT_FILE = ROOT / "configs" / "prompts" / "zero_shot.txt"


def classify(cfg, model, text, system_prompt=None, examples=()):
    """Classify one text. Returns the parsed label, the self-reported
    confidence, the token-probability score, any parse error, the raw
    reply, and latency/token counts (injdet.detectors.JsonDetector).

    examples: few-shot (text, answer_json) pairs.
    """
    detector = JsonDetector(client_for(cfg), model, system_prompt or PROMPT_FILE.read_text(), examples,
                            options=cfg["options"], top_logprobs=cfg.get("top_logprobs", 0),
                            think=think_setting(cfg, model))
    return detector.classify(text)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=cfg["models"][0]["tag"])
    ap.add_argument("--text", required=True)
    args = ap.parse_args()
    print(json.dumps(classify(cfg, args.model, args.text), indent=2))


if __name__ == "__main__":
    main()
