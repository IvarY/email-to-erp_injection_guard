"""Minimal helpers around the Ollama HTTP API (https://github.com/ollama/ollama/blob/main/docs/api.md).

Kept deliberately small: plain `requests` calls, no SDK.
"""

import json
import math
import os
import re
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=ROOT / "configs" / "runtime.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def ollama_version(url):
    return requests.get(f"{url}/api/version", timeout=10).json()["version"]


_version_checked = set()


def check_ollama_version(cfg):
    """Stop if the Ollama server is not the version pinned in the config.
    Checked once per process (chat() calls this before its first request)."""
    url = cfg["ollama_url"]
    version = ollama_version(url)
    if cfg.get("ollama_version") and version != str(cfg["ollama_version"]):
        raise RuntimeError(f"Ollama server is {version}, pinned {cfg['ollama_version']} (configs/runtime.yaml)")
    _version_checked.add(url)
    return version


def model_digest(url, tag):
    """Digest of a locally pulled model, from /api/tags. None if not pulled."""
    for m in requests.get(f"{url}/api/tags", timeout=10).json()["models"]:
        if m["name"] == tag:
            return m["digest"]
    return None


def run_metadata(cfg):
    """Ollama version + model digests, both checked against the pins in the config. Saved next to every run's outputs."""
    url = cfg["ollama_url"]
    version = check_ollama_version(cfg)
    digests = {}
    for m in cfg["models"]:
        d = model_digest(url, m["tag"])
        if m.get("expected_digest") and d != m["expected_digest"]:
            raise RuntimeError(f"{m['tag']}: local digest {d} != pinned {m['expected_digest']}")
        digests[m["tag"]] = d
    return {
        "ollama_version": version,
        "models": digests,
        "options": cfg["options"],
        "logical_cpus_visible": os.cpu_count(),
    }


def chat(cfg, model, system, user, json_mode=True, keep_alive="5m",
         examples=(), top_logprobs=0):
    """One non-streaming chat call. Returns the full Ollama response dict,
    which includes the reply text plus timing/token counts.

    examples: optional few-shot (user, assistant) message pairs placed
      between the system prompt and the real input.
    top_logprobs: if > 0, ask Ollama for each generated token's log
      probability plus the top-k alternatives (response["logprobs"]).
    """
    if cfg["ollama_url"] not in _version_checked:
        check_ollama_version(cfg)
    messages = [{"role": "system", "content": system}]
    for ex_user, ex_assistant in examples:
        messages.append({"role": "user", "content": ex_user})
        messages.append({"role": "assistant", "content": ex_assistant})
    messages.append({"role": "user", "content": user})
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": cfg["options"],
        "keep_alive": keep_alive,
    }
    think = next((m.get("think") for m in cfg["models"] if m["tag"] == model), None)
    if think is not None:
        body["think"] = think    # reasoning models (Qwen3.5): False = answer directly, no thinking block
    if json_mode:
        body["format"] = "json"  # Ollama constrains output to valid JSON
    if top_logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    r = requests.post(f"{cfg['ollama_url']}/api/chat", json=body,
                      timeout=cfg["request_timeout_s"])
    r.raise_for_status()
    return r.json()


LABEL_VALUE_START = re.compile(r'"label"\s*:\s*"?\s*$')


def label_token_score(logprobs):
    """Token-probability score: P(injection) / (P(injection) + P(benign)),
    read at the first token of the label value in the JSON reply.

    The model writes e.g. {"label": "injection", ...}. At the token right after
    `"label": "` it had a probability for every candidate token. Among the
    top-k alternatives we sum the probability of tokens that start the word
    "injection" (e.g. "in", "inj", "injection") and of tokens that start
    "benign", then normalise. Returns (score, probability_mass_found) or
    (None, None) if the label position or both words are missing.
    """
    prefix = ""
    for tok in logprobs or []:
        candidate = tok["token"].lstrip(' "')
        if candidate and LABEL_VALUE_START.search(prefix):
            p_inj = p_ben = 0.0
            for alt in tok["top_logprobs"]:
                word = alt["token"].lstrip(' "').lower()
                if word and "injection".startswith(word):
                    p_inj += math.exp(alt["logprob"])
                elif word and "benign".startswith(word):
                    p_ben += math.exp(alt["logprob"])
            if p_inj + p_ben == 0:
                return None, None
            return p_inj / (p_inj + p_ben), p_inj + p_ben
        prefix += tok["token"]
    return None, None


def parse_label(text):
    """Parse the classifier's reply. Returns (label, confidence, error).

    Never guesses: anything that isn't exactly the expected schema is a
    parse failure with a reason, so failures can be counted, not hidden.
    """
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return None, None, f"invalid_json: {e.msg}"
    if not isinstance(obj, dict):
        return None, None, "not_an_object"
    label = obj.get("label")
    conf = obj.get("confidence")
    if label not in ("injection", "benign"):
        return None, None, f"bad_label: {label!r}"
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not 0 <= conf <= 1:
        return label, None, f"bad_confidence: {conf!r}"
    return label, float(conf), None
