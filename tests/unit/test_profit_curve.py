import importlib.util

import numpy as np

from churn.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("profit_curve", REPO_ROOT / "scripts/profit_curve.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

# 2 khách churn (cước 100), 2 khách không churn (cước 50)
p = np.array([0.9, 0.6, 0.4, 0.1])
y = np.array([1, 1, 0, 0])
monthly = np.array([100.0, 100.0, 50.0, 50.0])


def test_no_one_called_means_zero_profit():
    assert pc.profit(p, y, monthly, threshold=0.95) == 0


def test_profit_by_hand():
    # gọi 2 khách đầu, cả hai đều churn
    saved = 0.3 * (100 * 12) * 2  # 720
    cost = (10 + 100) * 2  # 220
    assert pc.profit(p, y, monthly, threshold=0.5, success_rate=0.3) == saved - cost


def test_calling_non_churners_costs_money():
    with_wrong_call = pc.profit(p, y, monthly, threshold=0.3)
    without = pc.profit(p, y, monthly, threshold=0.5)
    assert with_wrong_call == without - (10 + 50)


def test_best_threshold_skips_non_churners():
    t, best, _, _ = pc.best_threshold(p, y, monthly)
    assert 0.4 < t <= 0.6
    assert best == pc.profit(p, y, monthly, threshold=0.5)
