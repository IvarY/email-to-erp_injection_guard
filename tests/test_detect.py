from pathlib import Path
from typing import Any

import pytest

from injdet.client import DigestMismatchError
from injdet.config import RuntimeConfig
from injdet.decision import Decision
from injdet.detect import InjectionDetector

from conftest import DIGEST, token


class FakeOllama:
    def __init__(self, logprobs: list[dict[str, Any]], digest: str = DIGEST) -> None:
        self.logprobs, self.digest = logprobs, digest

    def check_version(self) -> str:
        return "0.40.21"

    def verify_models(self, pins: list[Any]) -> dict[str, str]:
        if pins[0].expected_digest != self.digest:
            raise DigestMismatchError("mismatch")
        return {pins[0].tag: self.digest}

    def chat(self, model: str, system: str, user: str, **kwargs: Any) -> dict[str, Any]:
        first = self.logprobs[0]["token"]
        return {"message": {"content": first}, "logprobs": self.logprobs}


def make(cfg_dict: dict[str, Any], tmp_path: Path, fake: FakeOllama) -> InjectionDetector:
    cfg = RuntimeConfig.model_validate(cfg_dict)
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Answer yes or no.")
    decision = Decision(cfg.current_decision.model, prompt, "yesno", 0.473066, True, cfg.current_decision.detector)
    return InjectionDetector(cfg, client=fake, decision=decision, examples=[("e1", "yes"), ("e2", "no")])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("alternatives", "flagged", "off_format"),
    [
        ({"yes": 0.9, "no": 0.1}, True, False),
        ({"no": 0.9, "yes": 0.1}, False, False),
        ({"I": 0.8, "no": 0.15, "yes": 0.05}, True, True),  # off-format: flagged although the score is low
        ({"I": 1.0}, True, True),  # no yes/no at all: no score, flagged
    ],
)
def test_detect(
    cfg_dict: dict[str, Any], tmp_path: Path, alternatives: dict[str, float], flagged: bool, off_format: bool
) -> None:
    first = next(iter(alternatives))
    result = make(cfg_dict, tmp_path, FakeOllama([token(first, alternatives)])).detect("text")
    assert result.flagged is flagged
    assert result.off_format is off_format
    assert result.label == ("injection" if flagged else "benign")
    assert result.model_digest == DIGEST
    assert result.threshold == 0.473066


def test_detector_refuses_digest_mismatch(cfg_dict: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(DigestMismatchError):
        make(cfg_dict, tmp_path, FakeOllama([], digest="c" * 64))
