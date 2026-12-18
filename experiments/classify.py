"""Classify one text with an Ollama model and return parsed JSON.

Usage:
    uv run python experiments/classify.py --model qwen2.5:1.5b-instruct-q4_K_M --text "some text"
"""

import argparse
import json
import time

from ollama_client import ROOT, chat, label_token_score, load_config, parse_label

PROMPT_FILE = ROOT / "configs" / "prompts" / "zero_shot.txt"


def wrap(text):
    """Untrusted input is always delimited the same way, also in few-shot examples."""
    return f"<text>\n{text}\n</text>"


def classify(cfg, model, text, system_prompt=None, examples=()):
    """Classify one text. Returns the parsed label, the self-reported
    confidence, the token-probability score, any parse error, the raw
    reply, and latency/token counts.

    examples: few-shot (text, answer_json) pairs.
    """
    system_prompt = system_prompt or PROMPT_FILE.read_text()
    ex_msgs = [(wrap(t), a) for t, a in examples]
    t0 = time.perf_counter()
    resp = chat(cfg, model, system_prompt, wrap(text), json_mode=True,
                examples=ex_msgs, top_logprobs=cfg.get("top_logprobs", 0))
    latency = time.perf_counter() - t0
    raw = resp["message"]["content"]
    label, conf, err = parse_label(raw)
    p_inj, mass = label_token_score(resp.get("logprobs"))
    return {
        "model": model,
        "label": label,
        "confidence": conf,
        "p_injection_token": None if p_inj is None else round(p_inj, 6),
        "token_prob_mass": None if mass is None else round(mass, 6),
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
