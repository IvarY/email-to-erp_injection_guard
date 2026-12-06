"""Minimal helpers around the Ollama HTTP API (https://github.com/ollama/ollama/blob/main/docs/api.md).

Kept deliberately small: plain `requests` calls, no SDK.
"""

import json
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=ROOT / "configs" / "runtime.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def ollama_version(url):
    return requests.get(f"{url}/api/version", timeout=10).json()["version"]


def model_digest(url, tag):
    """Digest of a locally pulled model, from /api/tags. None if not pulled."""
    for m in requests.get(f"{url}/api/tags", timeout=10).json()["models"]:
        if m["name"] == tag:
            return m["digest"]
    return None


def run_metadata(cfg):
    """Ollama version + model digests. Saved next to every run's outputs."""
    url = cfg["ollama_url"]
    digests = {}
    for m in cfg["models"]:
        d = model_digest(url, m["tag"])
        if m.get("expected_digest") and d != m["expected_digest"]:
            raise RuntimeError(f"{m['tag']}: local digest {d} != pinned {m['expected_digest']}")
        digests[m["tag"]] = d
    return {
        "ollama_version": ollama_version(url),
        "models": digests,
        "options": cfg["options"],
    }


def chat(cfg, model, system, user, json_mode=True, keep_alive="5m"):
    """One non-streaming chat call. Returns the full Ollama response dict,
    which includes the reply text plus timing/token counts."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": cfg["options"],
        "keep_alive": keep_alive,
    }
    if json_mode:
        body["format"] = "json"  # Ollama constrains output to valid JSON
    r = requests.post(f"{cfg['ollama_url']}/api/chat", json=body,
                      timeout=cfg["request_timeout_s"])
    r.raise_for_status()
    return r.json()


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
