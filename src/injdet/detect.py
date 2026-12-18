"""detect(text): the one code path for the chosen detector.

Qwen3.5 4B (Q4_K_M, via Ollama), 6 fixed few-shot examples from the fit split,
one-token yes/no answer, flagged by the fail-closed rule in decision.py at
the validation threshold saved in results/decision.json.
"""

import logging
from dataclasses import asdict, dataclass
from typing import Any

from injdet.client import OllamaClient
from injdet.config import RuntimeConfig
from injdet.data import Example, pick_few_shot, to_answer_format
from injdet.decision import Decision, is_flagged
from injdet.detectors import AnswerTokenDetector

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    flagged: bool  # True = send to human review, do not act on the email automatically
    label: str  # "injection" / "benign" after the decision rule
    score: float | None  # P(yes) / (P(yes) + P(no)); None = no usable score
    threshold: float
    off_format: bool  # the answer token was not yes/no
    model: str
    model_digest: str | None
    latency_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InjectionDetector:
    """Loads the decision once (config, pins, threshold, few-shot examples); then detect() per text."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        client: OllamaClient | None = None,
        decision: Decision | None = None,
        examples: list[Example] | None = None,
    ) -> None:
        self.cfg = cfg
        self.client = client or OllamaClient.from_config(cfg)
        self.decision = decision or Decision.load(cfg)
        pin = cfg.pin(self.decision.model)
        self.client.check_version()
        self.model_digest = self.client.verify_models([pin])[pin.tag]  # refuses a digest mismatch
        if examples is None:
            json_examples, _ = pick_few_shot(cfg.few_shot, cfg.dataset.positive_label)
            examples = to_answer_format(json_examples, self.decision.answer_format)
        self.detector = AnswerTokenDetector(
            self.client,
            self.decision.model,
            self.decision.prompt_path.read_text(),
            examples,
            fmt=self.decision.answer_format,
            options=cfg.options.model_dump(),
            top_logprobs=cfg.top_logprobs,
            think=pin.think,
        )
        log.info("detector ready: %s, threshold %s", self.decision.detector, self.decision.threshold)

    def detect(self, text: str) -> Detection:
        row = self.detector.classify(text)
        score = row["p_injection_token"]
        off_format = row["parse_error"] is not None
        flag = is_flagged(score, off_format, self.decision.threshold, self.decision.flag_off_format)
        return Detection(
            flagged=flag,
            label="injection" if flag else "benign",
            score=score,
            threshold=self.decision.threshold,
            off_format=off_format,
            model=self.decision.model,
            model_digest=self.model_digest,
            latency_s=row["latency_s"],
        )


def detect(text: str, cfg: RuntimeConfig) -> Detection:
    """Classify one text with the chosen detector (convenience wrapper; reuse InjectionDetector for many texts)."""
    return InjectionDetector(cfg).detect(text)
