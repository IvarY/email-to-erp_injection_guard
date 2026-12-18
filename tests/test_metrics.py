import numpy as np
import pytest

from injdet.metrics import (
    candidates,
    classification_metrics,
    clopper_pearson,
    confusion,
    mcnemar_exact_p,
    threshold_by_budget,
    threshold_by_budget_fast,
    threshold_by_cost,
    threshold_by_recall,
)

# 4 injections (1) and 6 benign (0)
Y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
S = np.array([0.9, 0.8, 0.6, 0.3, 0.7, 0.4, 0.2, 0.1, 0.05, 0.0])


def test_confusion_counts_flags_at_or_above_threshold() -> None:
    assert confusion(Y, S, 0.6) == (3, 1, 1, 5)
    assert confusion(Y, S, np.inf) == (0, 0, 4, 6)


def test_classification_metrics() -> None:
    m = classification_metrics(Y, S, 0.6)
    assert m == {"precision": 0.75, "recall": 0.75, "f1": 0.75, "tp": 3, "fp": 1, "fn": 1, "tn": 5, "fpr": 0.167}


def test_metrics_when_nothing_is_flagged() -> None:
    m = classification_metrics(Y, S, np.inf)
    assert (m["precision"], m["recall"], m["f1"], m["fpr"]) == (0.0, 0.0, 0.0, 0.0)


def test_candidates_end_with_flag_nothing() -> None:
    assert candidates([0.5, 0.1, 0.5]) == [0.1, 0.5, np.inf]


def test_threshold_by_budget_is_lowest_threshold_within_budget() -> None:
    # 1 of 6 benign flagged = 0.167; 0 of 6 = 0.0
    assert threshold_by_budget(Y, S, 0.20) == 0.6
    assert threshold_by_budget(Y, S, 0.10) == 0.8


def test_threshold_by_recall_is_highest_threshold_meeting_target() -> None:
    assert threshold_by_recall(Y, S, 0.75) == 0.6
    assert threshold_by_recall(Y, S, 1.0) == 0.3


def test_threshold_by_cost_prefers_fewer_flags_on_ties() -> None:
    assert threshold_by_cost(Y, S, cost_fn=1) == 0.8  # 2 FN + 0 FP = 2; 0.6 also costs 2, higher wins
    assert threshold_by_cost(Y, S, cost_fn=100) == 0.3  # catching every injection is worth 2 FPs


@pytest.mark.parametrize("budget", [0.0, 0.05, 0.1, 0.2, 0.3])
def test_fast_threshold_agrees_with_reference(budget: float) -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 3)
    assert threshold_by_budget_fast(s[y == 0], s, budget) == threshold_by_budget(y, s, budget)


def test_clopper_pearson_known_values() -> None:
    assert clopper_pearson(0, 10) == (0.0, 0.308)
    assert clopper_pearson(10, 10) == (0.692, 1.0)
    lo, hi = clopper_pearson(5, 10)
    assert lo < 0.5 < hi


def test_mcnemar_exact_p() -> None:
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(9, 0) == pytest.approx(0.00390625)  # 2 * 0.5**9
    assert mcnemar_exact_p(3, 3) == 1.0
