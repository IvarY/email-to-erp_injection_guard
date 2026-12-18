"""Typed, validated view of configs/runtime.yaml.

Only the parts the package itself uses are typed. The experiment profiles
(probe, lora, ...) are kept as extra fields and are not checked here.
A broken config fails at load time with a readable message, before any model call.
"""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from injdet.paths import CONFIG_PATH


class ModelPin(BaseModel):
    """One Ollama model tag, pinned to the digest it had when the experiments ran."""

    tag: str = Field(pattern=r"^[\w.\-]+:[\w.\-]+$")
    expected_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    think: bool | None = None  # Ollama `think` field for reasoning models; None = not sent


class DecodingOptions(BaseModel):
    """Ollama `options`. Extra keys are passed through to Ollama unchanged."""

    model_config = ConfigDict(extra="allow")

    temperature: float = Field(ge=0)
    seed: int
    num_ctx: int = Field(gt=0)
    num_predict: int = Field(gt=0)


class DatasetConfig(BaseModel):
    name: str
    revision: str
    positive_label: int


class FewShotConfig(BaseModel):
    n_per_class: int = Field(gt=0)
    max_chars: int = Field(gt=0)
    seed: int
    example_confidence: float = Field(ge=0, le=1)


class DecisionConfig(BaseModel):
    """The chosen detector (`current_decision` in the YAML)."""

    model_config = ConfigDict(extra="allow")

    detector: str
    model: str
    prompt: str
    method: Literal["review budget"]
    max_val_fpr: float = Field(gt=0, lt=1)
    flag_off_format: bool = True


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="allow")  # experiment profiles stay untyped

    ollama_url: str = Field(pattern=r"^https?://")
    ollama_version: str | None = None
    models: list[ModelPin] = Field(min_length=1)
    options: DecodingOptions
    request_timeout_s: float = Field(gt=0)
    top_logprobs: int = Field(default=0, ge=0, le=20)
    dataset: DatasetConfig
    few_shot: FewShotConfig
    current_decision: DecisionConfig

    @field_validator("ollama_version", mode="before")
    @classmethod
    def _version_as_text(cls, v: object) -> object:
        return None if v is None else str(v)

    @field_validator("models")
    @classmethod
    def _unique_tags(cls, models: list[ModelPin]) -> list[ModelPin]:
        tags = [m.tag for m in models]
        dupes = sorted({t for t in tags if tags.count(t) > 1})
        if dupes:
            raise ValueError(f"model tags listed twice: {dupes}")
        return models

    @model_validator(mode="after")
    def _decision_model_is_pinned(self) -> "RuntimeConfig":
        if self.current_decision.model not in {m.tag for m in self.models}:
            raise ValueError(f"current_decision.model {self.current_decision.model!r} is not in `models`")
        return self

    def pin(self, tag: str) -> ModelPin:
        for m in self.models:
            if m.tag == tag:
                return m
        raise KeyError(f"{tag} is not pinned in the config")


def read_yaml(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def load_config(path: Path = CONFIG_PATH) -> RuntimeConfig:
    """Read and validate the runtime config.

    OLLAMA_HOST (e.g. "host.docker.internal:11434" in a container) overrides `ollama_url`.
    """
    data = read_yaml(path)
    host = os.environ.get("OLLAMA_HOST")
    if host:
        data["ollama_url"] = host if host.startswith(("http://", "https://")) else f"http://{host}"
    return RuntimeConfig.model_validate(data)


def load_config_dict(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Validate the config, then return it as the plain dict the experiment scripts use."""
    data = read_yaml(path)
    RuntimeConfig.model_validate(data)
    return data
