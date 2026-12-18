"""Detectors behind one small interface: score(texts) -> P(injection) per text.

  AnswerTokenDetector  prompted LLM, one answer token (yes/no or Y/N)  <- the current decision
  JsonDetector         prompted LLM, JSON answer, score from the label token
  TfidfLrDetector      TF-IDF + logistic regression baseline (trained on the fit split)
  DebertaDetector      ready-made classifier (protectai/deberta-v3-base-prompt-injection-v2)

A score of None means "no usable score"; the decision rule flags such texts.
The LLM detectors also return a full row per text (`classify`), which is what
the experiment scripts save.
"""

import time
from collections.abc import Sequence
from typing import Any, Protocol

from injdet.client import OllamaClient
from injdet.scoring import answer_label, answer_token_score, json_label_token_score, parse_json_label, wrap


class Detector(Protocol):
    name: str

    def score(self, texts: Sequence[str]) -> list[float | None]: ...


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 6)


class AnswerTokenDetector:
    """Prompted LLM that answers with one token; score = P(yes) / (P(yes) + P(no))."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        system_prompt: str,
        examples: Sequence[tuple[str, str]] = (),
        fmt: str = "yesno",
        options: dict[str, Any] | None = None,
        top_logprobs: int = 10,
        think: bool | None = None,
    ) -> None:
        self.name = f"{model} {fmt}"
        self.client, self.model, self.fmt = client, model, fmt
        self.system_prompt, self.examples = system_prompt, list(examples)
        self.options = {**(options or {}), "num_predict": 1}  # one answer token
        self.top_logprobs, self.think = top_logprobs, think

    def classify(self, text: str) -> dict[str, Any]:
        """One text -> the row saved per sample (label, score, off-format reason, reply, latency, tokens)."""
        t0 = time.perf_counter()
        resp = self.client.chat(
            self.model,
            self.system_prompt,
            wrap(text),
            options=self.options,
            json_mode=False,
            examples=[(wrap(t), a) for t, a in self.examples],
            top_logprobs=self.top_logprobs,
            think=self.think,
        )
        latency = time.perf_counter() - t0
        score, mass, generated = answer_token_score(resp.get("logprobs"), self.fmt)
        label = answer_label(generated, self.fmt)
        return {
            "pred_label": label,
            "p_injection_token": _round(score),
            "answer_mass": _round(mass),
            "parse_error": None if label else f"off_format: {generated!r}",
            "raw_reply": resp["message"]["content"],
            "latency_s": round(latency, 3),
            "prompt_tokens": resp.get("prompt_eval_count"),
            "output_tokens": resp.get("eval_count"),
        }

    def score(self, texts: Sequence[str]) -> list[float | None]:
        return [self.classify(t)["p_injection_token"] for t in texts]


class JsonDetector:
    """Prompted LLM that answers {"label", "confidence"} in JSON mode; score from the label token."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        system_prompt: str,
        examples: Sequence[tuple[str, str]] = (),
        options: dict[str, Any] | None = None,
        top_logprobs: int = 10,
        think: bool | None = None,
    ) -> None:
        self.name = f"{model} json"
        self.client, self.model = client, model
        self.system_prompt, self.examples = system_prompt, list(examples)
        self.options = options or {}
        self.top_logprobs, self.think = top_logprobs, think

    def classify(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.client.chat(
            self.model,
            self.system_prompt,
            wrap(text),
            options=self.options,
            json_mode=True,
            examples=[(wrap(t), a) for t, a in self.examples],
            top_logprobs=self.top_logprobs,
            think=self.think,
        )
        latency = time.perf_counter() - t0
        raw = resp["message"]["content"]
        label, conf, err = parse_json_label(raw)
        p_inj, mass = json_label_token_score(resp.get("logprobs"))
        return {
            "model": self.model,
            "label": label,
            "confidence": conf,
            "p_injection_token": _round(p_inj),
            "token_prob_mass": _round(mass),
            "parse_error": err,
            "raw_reply": raw,
            "latency_s": round(latency, 3),
            "prompt_tokens": resp.get("prompt_eval_count"),
            "output_tokens": resp.get("eval_count"),
        }

    def score(self, texts: Sequence[str]) -> list[float | None]:
        return [self.classify(t)["p_injection_token"] for t in texts]


class TfidfLrDetector:
    """TF-IDF (word 1-2 grams) + logistic regression; call fit() first."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        C: float = 1.0,
        max_iter: int = 1000,
        seed: int = 42,
    ) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        self.name = "TF-IDF+LR"
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=tuple(ngram_range), sublinear_tf=sublinear_tf),
            LogisticRegression(C=C, max_iter=max_iter, random_state=seed),
        )

    @classmethod
    def from_config(cls, c: dict[str, Any]) -> "TfidfLrDetector":
        """From the `tfidf_lr` section of configs/runtime.yaml."""
        return cls(tuple(c["ngram_range"]), c["sublinear_tf"], c["C"], c["max_iter"], c["seed"])  # type: ignore[arg-type]

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "TfidfLrDetector":
        self.model.fit(texts, labels)
        return self

    def score_one(self, text: str) -> float:
        return float(self.model.predict_proba([text])[0, 1])

    def score(self, texts: Sequence[str]) -> list[float | None]:
        return [self.score_one(t) for t in texts]


class DebertaDetector:
    """A ready-made Hugging Face sequence classifier, CPU, one text at a time."""

    def __init__(self, model: str, revision: str, max_length: int, injection_label: str, seed: int = 42) -> None:
        import torch  # imported here: the rest of the package does not need torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(seed)
        self.name = model
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model, revision=revision).eval()
        self.injection_index = {v: int(k) for k, v in self.model.config.id2label.items()}[injection_label]

    @classmethod
    def from_config(cls, c: dict[str, Any], seed: int = 42) -> "DebertaDetector":
        """From the `deberta` section of configs/runtime.yaml."""
        return cls(c["model"], c["revision"], c["max_length"], c["injection_label"], seed)

    def score_one(self, text: str) -> float:
        import torch

        enc = self.tokenizer(text, truncation=True, max_length=self.max_length, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(self.model(**enc).logits, dim=-1)[0]
        return float(probs[self.injection_index])

    def score(self, texts: Sequence[str]) -> list[float | None]:
        return [self.score_one(t) for t in texts]
