import numpy as np

from churn.evaluate import select_threshold, threshold_high, threshold_metrics


def _scores(seed: int, separation: float, n: int = 2000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.27).astype(int)
    z = rng.normal(0, 1, n) + separation * y
    return y, 1 / (1 + np.exp(-z))


def test_feasible_case_is_constrained():
    y, p = _scores(0, 2.5)
    res = select_threshold(y, p, 0.70, 0.50)
    assert res["rule"] == "constrained_f1"
    m = threshold_metrics(y, p, res["threshold"])
    assert m["recall"] >= 0.70 and m["precision"] >= 0.50
    assert res["t_lo"] <= res["threshold"] <= res["t_hi"]
    assert m["f1"] == res["f1"]


def test_infeasible_case_falls_back_to_max_f1():
    y, p = _scores(1, 0.2)
    res = select_threshold(y, p, 0.70, 0.50)
    assert res["rule"] == "max_f1"
    assert res["t_lo"] is None and res["t_hi"] is None


def test_threshold_high_not_below_threshold():
    _, p = _scores(2, 1.0)
    assert threshold_high(p, 0.2) >= 0.2
    assert threshold_high(p, 0.99) == 0.99
