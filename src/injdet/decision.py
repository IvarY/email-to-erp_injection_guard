"""The decision rule: when is a text flagged for human review?

One rule for every detector (fail-closed):
  - a text with no usable score (the model's answer could not be scored) is flagged;
  - a text whose answer was off-format (e.g. the first token was "I", not yes/no)
    is flagged, whatever its score;
  - otherwise it is flagged when score >= threshold.
The threshold is chosen on validation (10% review budget) and stored in
results/decision.json by experiments/analyze_followup.py.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from injdet.config import RuntimeConfig
from injdet.paths import DECISION_PATH, ROOT

FAIL_CLOSED_SCORE = 1.0  # a missing or off-format answer scores as certain injection


def score_column(df: pd.DataFrame) -> "pd.Series[float]":
    """The score column of a saved run: LLM token score, or `score` for trained/baseline detectors."""
    return df["p_injection_token"] if "p_injection_token" in df else df["score"]


def fail_closed_scores(df: pd.DataFrame) -> np.ndarray[Any, Any]:
    """Scores of a saved run with the fail-closed rule applied: a missing score,
    or a row with `parse_error` set (off-format answer), becomes 1.0."""
    sc = score_column(df).fillna(FAIL_CLOSED_SCORE)
    if "parse_error" in df:
        sc = sc.mask(df["parse_error"].notna(), FAIL_CLOSED_SCORE)
    return sc.to_numpy()


def flagged(df: pd.DataFrame, threshold: float) -> "pd.Series[bool]":
    """Flags of a saved yes/no run under the decision rule (missing or off-format -> flagged)."""
    return df["p_injection_token"].isna() | df["parse_error"].notna() | (df["p_injection_token"] >= threshold)


def is_flagged(score: float | None, off_format: bool, threshold: float, flag_off_format: bool = True) -> bool:
    """The same rule for one live answer."""
    if score is None or math.isnan(score):
        return True
    if off_format and flag_off_format:
        return True
    return score >= threshold


@dataclass(frozen=True)
class Decision:
    """The chosen detector and its validation threshold."""

    model: str
    prompt_path: Path
    answer_format: str
    threshold: float
    flag_off_format: bool
    detector: str

    @classmethod
    def load(cls, cfg: RuntimeConfig, path: Path = DECISION_PATH) -> "Decision":
        """Threshold from results/decision.json; refuses if that file was made for another decision."""
        saved = json.loads(path.read_text())
        dec = cfg.current_decision
        if saved["decision"]["model"] != dec.model or saved["decision"]["detector"] != dec.detector:
            raise ValueError(f"{path} was computed for {saved['decision']['detector']!r}, config says {dec.detector!r}")
        if "yes/no" not in dec.detector:
            raise ValueError("only the single-token yes/no format is supported for live detection")
        return cls(
            model=dec.model,
            prompt_path=ROOT / dec.prompt,
            answer_format="yesno",
            threshold=float(saved["threshold"]),
            flag_off_format=dec.flag_off_format,
            detector=dec.detector,
        )
