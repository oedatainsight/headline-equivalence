import numpy as np
from heq.policy import LOW, MEANING, UNCERTAIN, choose_thresholds, decide


def test_decide_bands():
    assert decide(0.99, 0.2, 0.8) == LOW
    assert decide(0.10, 0.2, 0.8) == MEANING
    assert decide(0.50, 0.2, 0.8) == UNCERTAIN


def test_thresholds_ordered_and_pure():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    s = np.clip(y * 0.6 + rng.normal(0.2, 0.15, 2000), 0, 1)
    lo, hi = choose_thresholds(s, y, target=0.95)
    assert lo <= hi
    if lo < hi:
        assert y[s >= hi].mean() >= 0.95
        assert (1 - y[s <= lo]).mean() >= 0.95
