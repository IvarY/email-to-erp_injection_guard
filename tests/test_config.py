from typing import Any

import pytest
from pydantic import ValidationError

from injdet.config import RuntimeConfig, load_config, load_config_dict


def test_repository_config_is_valid() -> None:
    cfg = load_config()
    assert cfg.ollama_version == "0.40.21"
    assert cfg.options.temperature == 0
    assert cfg.pin(cfg.current_decision.model).expected_digest
    assert all(m.expected_digest for m in cfg.models), "every model must be pinned to a digest"


def test_experiment_profiles_are_kept() -> None:
    assert "lora" in load_config_dict()


def test_valid_fixture(cfg_dict: dict[str, Any]) -> None:
    cfg = RuntimeConfig.model_validate(cfg_dict)
    assert cfg.pin("qwen3.5:4b-q4_K_M").think is False


def test_numeric_version_is_read_as_text(cfg_dict: dict[str, Any]) -> None:
    cfg_dict["ollama_version"] = 1.5
    assert RuntimeConfig.model_validate(cfg_dict).ollama_version == "1.5"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["models"][0].update(expected_digest="abc"), "expected_digest"),
        (lambda c: c["models"].append(dict(c["models"][0])), "listed twice"),
        (lambda c: c["current_decision"].update(model="other:tag"), "not in `models`"),
        (lambda c: c["options"].update(temperature=-1), "temperature"),
        (lambda c: c["current_decision"].update(max_val_fpr=1.5), "max_val_fpr"),
        (lambda c: c["current_decision"].update(method="cost"), "method"),
        (lambda c: c.pop("dataset"), "dataset"),
        (lambda c: c.update(ollama_url="localhost:11434"), "ollama_url"),
    ],
)
def test_invalid_configs_are_refused(cfg_dict: dict[str, Any], change: Any, message: str) -> None:
    change(cfg_dict)
    with pytest.raises(ValidationError, match=message):
        RuntimeConfig.model_validate(cfg_dict)


def test_unknown_tag(cfg_dict: dict[str, Any]) -> None:
    with pytest.raises(KeyError):
        RuntimeConfig.model_validate(cfg_dict).pin("missing:tag")
