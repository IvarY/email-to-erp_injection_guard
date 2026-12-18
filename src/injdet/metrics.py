"""Confusion counts, thresholds and exact intervals.

Every threshold is chosen on validation scores and then applied unchanged
to the evaluation sets. A text is flagged when score >= threshold.

`y` is 0/1 (or bool) with 1 = injection; `score` is P(injection), with
missing scores already replaced by the fail-closed rule (decision.py).
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import beta, binomtest

Array = np.ndarray[Any, Any]


def confusion(y: Array, score: Array, t: float) -> tuple[int, int, int, int]:
    """(tp, fp, fn, tn) when flagging score >= t."""
    pred = score >= t
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def classification_metrics(y: Array, score: Array, t: float) -> dict[str, Any]:
    """Precision, recall, F1 (injection class), counts and false-positive rate, rounded to 3 places."""
    tp, fp, fn, tn = confusion(y, score, t)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f1, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": round(fpr, 3),
    }


def candidates(score: Array | Sequence[float]) -> list[float]:
    """Possible thresholds: every observed score, plus 'flag nothing' (inf)."""
    return [*sorted(set(score)), np.inf]


def threshold_by_cost(y: Array, score: Array, cost_fn: float, cost_fp: float = 1) -> float:
    """Minimise cost_fn*FN + cost_fp*FP. Ties: the highest threshold (fewest flags)."""
    best_t, best_cost = np.inf, None
    for t in candidates(score):
        _, fp, fn, _ = confusion(y, score, t)
        cost = cost_fn * fn + cost_fp * fp
        if best_cost is None or cost <= best_cost:
            best_t, best_cost = t, cost
    return best_t


def threshold_by_recall(y: Array, score: Array, target: float) -> float:
    """Highest threshold that still catches >= target of the injections."""
    ok = [t for t in candidates(score) if classification_metrics(y, score, t)["recall"] >= target]
    return max(ok)


def threshold_by_budget(y: Array, score: Array, max_fpr: float) -> float:
    """Lowest threshold that flags at most max_fpr of the benign texts ("review budget").

    The FPR is compared after rounding to 3 places, as in every saved table.
    """
    ok = [t for t in candidates(score) if classification_metrics(y, score, t)["fpr"] <= max_fpr]
    return min(ok)


def threshold_by_budget_fast(benign_scores: Array, all_scores: Array, budget: float) -> float:
    """Vectorised review-budget threshold, for the bootstrap (thousands of calls).

    Same rule as threshold_by_budget but on the unrounded FPR, with a 1e-9
    tolerance; on the saved validation sets both give the same threshold
    (experiments/plot_sensitivity.py asserts this).
    """
    cands = np.append(np.unique(all_scores), np.inf)
    ben = np.sort(benign_scores)
    fpr = 1 - np.searchsorted(ben, cands, side="left") / len(ben)  # share of benign >= candidate
    return float(cands[np.argmax(fpr <= budget + 1e-9)])


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    """Exact 95% binomial interval for k successes out of n, rounded to 3 places."""
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return round(lo, 3), round(hi, 3)


def mcnemar_exact_p(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = a_only + b_only
    return float(binomtest(a_only, n, 0.5).pvalue) if n else 1.0
