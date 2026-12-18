"""Thin adapter: the experiment scripts' dict-based API on top of the injdet package.

The experiments were written against plain dicts from configs/runtime.yaml
(cfg["options"], ...). The logic now lives in injdet (client, scoring); this
module only keeps the old function names so the scripts keep working unchanged.
The config is validated (injdet.config) every time it is loaded.
"""

import os
from typing import Any

from injdet.client import OllamaClient
from injdet.config import ModelPin, load_config_dict
from injdet.paths import CONFIG_PATH, ROOT
from injdet.scoring import json_label_token_score as label_token_score  # noqa: F401  (re-exported)
from injdet.scoring import parse_json_label as parse_label  # noqa: F401  (re-exported)

__all__ = ["ROOT", "chat", "check_ollama_version", "label_token_score", "load_config", "model_digest",
           "ollama_version", "parse_label", "run_metadata"]

_clients: dict[str, OllamaClient] = {}   # one client per server URL: the version is checked once per process


def load_config(path=CONFIG_PATH):
    return load_config_dict(path)


def client_for(cfg) -> OllamaClient:
    url = cfg["ollama_url"]
    if url not in _clients:
        _clients[url] = OllamaClient(url, cfg["request_timeout_s"],
                                     None if cfg.get("ollama_version") is None else str(cfg["ollama_version"]))
    client = _clients[url]
    client.timeout_s = cfg["request_timeout_s"]
    return client


def ollama_version(url):
    return OllamaClient(url).version()


def check_ollama_version(cfg):
    """Stop if the Ollama server is not the version pinned in the config."""
    return client_for(cfg).check_version()


def model_digest(url, tag):
    """Digest of a locally pulled model, from /api/tags. None if not pulled."""
    return OllamaClient(url).model_digest(tag)


def run_metadata(cfg):
    """Ollama version + model digests, both checked against the pins in the config. Saved next to every run's outputs."""
    client = client_for(cfg)
    return {
        "ollama_version": client.check_version(),
        "models": client.verify_models([ModelPin(**m) for m in cfg["models"]]),
        "options": cfg["options"],
        "logical_cpus_visible": os.cpu_count(),
    }


def think_setting(cfg, model) -> Any:
    return next((m.get("think") for m in cfg["models"] if m["tag"] == model), None)


def chat(cfg, model, system, user, json_mode=True, keep_alive="5m", examples=(), top_logprobs=0):
    """One non-streaming chat call (injdet.client.OllamaClient.chat with the settings from cfg)."""
    return client_for(cfg).chat(model, system, user, options=cfg["options"], json_mode=json_mode,
                             keep_alive=keep_alive, examples=examples, top_logprobs=top_logprobs,
                             think=think_setting(cfg, model))
