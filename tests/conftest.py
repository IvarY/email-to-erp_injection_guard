"""Shared fixtures. Nothing here calls a model or the network; dataset and email text is never read."""

import copy
import math
from typing import Any

import pytest

from injdet.config import read_yaml

DIGEST = "a" * 64


@pytest.fixture
def cfg_dict() -> dict[str, Any]:
    """A small valid runtime config (same shape as configs/runtime.yaml)."""
    return copy.deepcopy(
        {
            "ollama_url": "http://ollama.test:11434",
            "ollama_version": "0.40.21",
            "models": [{"tag": "qwen3.5:4b-q4_K_M", "expected_digest": DIGEST, "think": False}],
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 128},
            "request_timeout_s": 5,
            "top_logprobs": 10,
            "dataset": {"name": "example/dataset", "revision": "abc", "positive_label": 1},
            "few_shot": {"n_per_class": 3, "max_chars": 300, "seed": 42, "example_confidence": 0.9},
            "current_decision": {
                "detector": "Qwen3.5-4B few_shot yes/no",
                "model": "qwen3.5:4b-q4_K_M",
                "prompt": "configs/prompts/yesno.txt",
                "method": "review budget",
                "max_val_fpr": 0.10,
                "flag_off_format": True,
            },
        }
    )


@pytest.fixture
def repo_cfg_dict() -> dict[str, Any]:
    return read_yaml()


def token(tok: str, alternatives: dict[str, float]) -> dict[str, Any]:
    """One entry of Ollama's `logprobs` list: the generated token and its top alternatives (probabilities)."""
    return {
        "token": tok,
        "logprob": math.log(alternatives.get(tok, 1e-9)),
        "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in alternatives.items()],
    }
