import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from injdet.config import RuntimeConfig
from injdet.decision import Decision, fail_closed_scores, flagged, is_flagged


def run_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "y_true": [1, 0, 1, 0],
            "p_injection_token": [0.9, 0.1, None, 0.2],
            "parse_error": [None, None, None, "off_format: 'I'"],
        }
    )


def test_fail_closed_scores_missing_and_off_format_become_one() -> None:
    assert fail_closed_scores(run_frame()).tolist() == [0.9, 0.1, 1.0, 1.0]


def test_fail_closed_scores_baseline_runs_use_score_column() -> None:
    df = pd.DataFrame({"score": [0.3, np.nan]})
    assert fail_closed_scores(df).tolist() == [0.3, 1.0]


def test_flagged_matches_fail_closed_scores() -> None:
    df = run_frame()
    for th in (0.05, 0.5, 0.95):
        assert flagged(df, th).tolist() == (fail_closed_scores(df) >= th).tolist()


@pytest.mark.parametrize(
    ("score", "off_format", "expected"),
    [(0.9, False, True), (0.1, False, False), (None, False, True), (math.nan, False, True), (0.1, True, True)],
)
def test_is_flagged(score: float | None, off_format: bool, expected: bool) -> None:
    assert is_flagged(score, off_format, threshold=0.473066) is expected


def test_off_format_rule_can_be_switched_off() -> None:
    assert is_flagged(0.1, True, threshold=0.5, flag_off_format=False) is False


def write_decision(path: Path, cfg: RuntimeConfig, **override: Any) -> Path:
    decision = {**cfg.current_decision.model_dump(), **override}
    path.write_text(json.dumps({"decision": decision, "threshold": 0.473066}))
    return path


def test_decision_load(tmp_path: Path, cfg_dict: dict[str, Any]) -> None:
    cfg = RuntimeConfig.model_validate(cfg_dict)
    dec = Decision.load(cfg, write_decision(tmp_path / "decision.json", cfg))
    assert dec.threshold == 0.473066
    assert dec.model == "qwen3.5:4b-q4_K_M"
    assert dec.answer_format == "yesno"


def test_decision_load_refuses_a_file_made_for_another_detector(tmp_path: Path, cfg_dict: dict[str, Any]) -> None:
    cfg = RuntimeConfig.model_validate(cfg_dict)
    path = write_decision(tmp_path / "decision.json", cfg, detector="3B few_shot")
    with pytest.raises(ValueError, match="was computed for"):
        Decision.load(cfg, path)


def test_saved_decision_matches_repository_config() -> None:
    from injdet.config import load_config

    dec = Decision.load(load_config())
    assert 0 < dec.threshold < 1
