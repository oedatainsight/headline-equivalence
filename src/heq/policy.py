"""Editorial decision policy: maps score_equivalent to a review recommendation.

The model learns only two classes. The three-way decision below is a POLICY layered on top,
with thresholds frozen from DEV data. 'uncertain' is an honest abstention, not a learned class.
"""
import numpy as np

LOW, UNCERTAIN, MEANING = "low_change_risk", "uncertain", "meaning_change_risk"


def decide(score: float, t_low: float, t_high: float) -> str:
    if score >= t_high:
        return LOW
    if score <= t_low:
        return MEANING
    return UNCERTAIN


def choose_thresholds(scores, y, target: float = 0.95):
    """Pick the widest automatic zones that still hit `target` purity on dev.

    t_high: lowest cut where pairs scored >= t_high are truly equivalent >= target of the time.
    t_low : highest cut where pairs scored <= t_low are truly different  >= target of the time.
    """
    scores, y = np.asarray(scores), np.asarray(y)
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    t_high = next((t for t in grid if (scores >= t).sum() > 0 and y[scores >= t].mean() >= target), 0.99)
    t_low = next((t for t in grid[::-1] if (scores <= t).sum() > 0 and (1 - y[scores <= t]).mean() >= target), 0.01)
    if t_low >= t_high:                      # zones would overlap: fall back to a plain 0.5 cut
        t_low = t_high = 0.5
    return float(t_low), float(t_high)
