import numpy as np
import pandas as pd
import pytest

from churn import evaluate as ev


@pytest.fixture()
def scored():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.27).astype(int)
    z = rng.normal(0, 1, 1000) + 2 * y
    return y, z


def test_platt_positive_slope_and_rank_preserving(scored):
    y, z = scored
    a, b = ev.fit_platt(z, y)
    assert a > 0
    p = ev.apply_platt(z, a, b)
    assert ((p > 0) & (p < 1)).all()
    assert ev.ranking_metrics(y, z) == ev.ranking_metrics(y, p)


def test_lift_at_10_hand_computed():
    # n = 20 -> k = 2; 4 positives -> prevalence 0.2; top-2 has 1 positive -> lift 0.5 / 0.2
    y = np.array([1, 0] + [1, 1, 1] + [0] * 15)
    score = np.linspace(1, 0, 20)
    assert ev.lift_at_10(y, score) == pytest.approx(2.5)
    assert ev.recall_at_10(y, score) == pytest.approx(0.25)


def test_brier_metrics(scored):
    y, _ = scored
    prior = np.full(len(y), y.mean())
    assert ev.brier_metrics(y, prior)["brier_skill"] == pytest.approx(0.0, abs=1e-12)
    perfect = ev.brier_metrics(y, y.astype(float))
    assert perfect["brier"] == 0.0 and perfect["brier_skill"] == 1.0


def test_check_gate():
    cfg = {"gate": {"min_val_ap": 0.55}}
    ev.check_gate({"ap": 0.55}, cfg)
    with pytest.raises(ev.GateError):
        ev.check_gate({"ap": 0.5499}, cfg)


def test_bootstrap_deterministic(scored):
    y, z = scored
    a = ev.bootstrap_ci(y, z, ev._ap, n_boot=200, seed=1)
    b = ev.bootstrap_ci(y, z, ev._ap, n_boot=200, seed=1)
    assert a == b
    point, lo, hi = a
    assert lo <= point <= hi


def test_paired_delta_identical_scores_is_zero(scored):
    y, z = scored
    assert ev.paired_bootstrap_delta(y, z, z, ev._ap, n_boot=100) == (0.0, 0.0, 0.0)


def _fair_case(gap: float, n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    gender = np.where(rng.random(n) < 0.5, "Female", "Male")
    senior = np.where(rng.random(n) < 0.2, "1", "0")
    base = np.where(y == 1, 0.7, 0.2)
    hit = rng.random(n) < base + np.where(gender == "Female", gap, 0.0)
    p = np.where(hit, 0.9, 0.1)
    return y, p, pd.DataFrame({"gender": gender, "SeniorCitizen": senior})


def test_fairness_columns_counts_and_verdicts():
    y, p, groups = _fair_case(gap=0.25)
    table = ev.fairness_gaps(y, p, groups, t=0.5, n_boot=200)
    expected_cols = {"attribute", "metric", "gap", "lo", "hi", "n_a", "n_b", "n_pos_a", "n_pos_b"}
    assert expected_cols | {"verdict"} <= set(table.columns)
    g = table[table.attribute == "gender"]
    assert int(g.n_a.iloc[0] + g.n_b.iloc[0]) == len(y)
    assert g.set_index("metric").loc["tpr", "verdict"] == "flag"
    assert g.set_index("metric").loc["selection_rate", "verdict"] == "report only"
    # SeniorCitizen has no injected gap.
    s = table[(table.attribute == "SeniorCitizen") & (table.metric == "tpr")]
    assert s.verdict.iloc[0] in {"inconclusive", "no gap"}


def test_fairness_no_gap_verdict():
    y, p, groups = _fair_case(gap=0.04, n=40000, seed=3)
    table = ev.fairness_gaps(y, p, groups, t=0.5, n_boot=200)
    row = table[(table.attribute == "gender") & (table.metric == "tpr")].iloc[0]
    assert row.verdict == "no gap"
    small = ev.fairness_gaps(y[:200], p[:200], groups.iloc[:200], t=0.5, n_boot=200)
    row = small[(small.attribute == "gender") & (small.metric == "fpr")].iloc[0]
    assert row.verdict == "inconclusive"
    md = ev.fairness_markdown(table, "t", "n")
    assert "| gender | tpr |" in md
