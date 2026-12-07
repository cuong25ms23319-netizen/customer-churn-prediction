import pytest

from churn import campaign


def test_call_cost_is_call_plus_one_month():
    assert campaign.call_cost(70.0) == campaign.CONTACT_COST + 70.0


def test_expected_saved():
    # 50% churn risk, 30% of callers stay, 12 months of $100
    assert campaign.expected_saved(0.5, 100.0) == pytest.approx(0.5 * 0.30 * 12 * 100)
    assert campaign.expected_saved(0.0, 100.0) == 0.0
