"""Turn a model reply into a label and a score.

Two answer styles were tested:
  - JSON: {"label": "injection" | "benign", "confidence": 0-1} (Breakpoints 1-3).
  - One answer token: "yes"/"no" (the current decision) or "Y"/"N".
In both, the score is read from token probabilities, not from the model's
self-reported confidence (which turned out to be almost constant).
"""

import json
import math
import re
from typing import Any, Literal

Logprobs = list[dict[str, Any]] | None
AnswerFormat = Literal["yesno", "yn"]

# allowed answer tokens per format: (means injection, means benign), compared lower-case and stripped
ANSWER_FORMATS: dict[str, tuple[str, str]] = {"yesno": ("yes", "no"), "yn": ("y", "n")}

LABEL_VALUE_START = re.compile(r'"label"\s*:\s*"?\s*$')


def wrap(text: str) -> str:
    """Untrusted input is always delimited the same way, also in few-shot examples."""
    return f"<text>\n{text}\n</text>"


def parse_json_label(text: str) -> tuple[str | None, float | None, str | None]:
    """Parse a JSON reply. Returns (label, confidence, error).

    Never guesses: anything that is not exactly the expected schema is a
    parse failure with a reason, so failures are counted, not hidden.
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


def json_label_token_score(logprobs: Logprobs) -> tuple[float | None, float | None]:
    """P(injection) / (P(injection) + P(benign)) at the first token of the JSON label value.

    The model writes e.g. {"label": "injection", ...}. At the token right after
    `"label": "` it had a probability for every candidate token. Among the
    top-k alternatives, sum the probability of tokens that start the word
    "injection" (e.g. "in", "inj") and of tokens that start "benign", then
    normalise. Returns (score, probability mass found), or (None, None) if the
    label position or both words are missing.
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


def answer_token_score(logprobs: Logprobs, fmt: str) -> tuple[float | None, float | None, str | None]:
    """(score, mass, generated token) from the first generated token's top-k alternatives.

    score = P(yes) / (P(yes) + P(no)); mass = P(yes) + P(no). If neither answer
    is among the alternatives, score is None (the decision rule then flags the text).
    """
    if not logprobs:
        return None, None, None
    pos, neg = ANSWER_FORMATS[fmt]
    first = logprobs[0]
    p_pos = p_neg = 0.0
    for alt in first["top_logprobs"]:
        w = alt["token"].strip().lower()
        if w == pos:
            p_pos += math.exp(alt["logprob"])
        elif w == neg:
            p_neg += math.exp(alt["logprob"])
    if p_pos + p_neg == 0:
        return None, 0.0, first["token"]
    return p_pos / (p_pos + p_neg), p_pos + p_neg, first["token"]


def answer_label(generated: str | None, fmt: str) -> str | None:
    """'injection' / 'benign' for an allowed answer token, None if off-format (e.g. "I")."""
    pos, neg = ANSWER_FORMATS[fmt]
    w = (generated or "").strip().lower()
    return "injection" if w == pos else "benign" if w == neg else None


def as_answer(label: str, fmt: str) -> str:
    """The answer token written in a few-shot example for a label."""
    pos, neg = ANSWER_FORMATS[fmt]
    word = pos if label == "injection" else neg
    return word.upper() if fmt == "yn" else word
