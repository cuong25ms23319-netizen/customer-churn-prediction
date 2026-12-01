import pytest

from churn import rules
from churn.bundle import risk_level

PARAMS = {"monthly_charges_p75": 90.0}
BASE = {"Contract": "One year", "MonthlyCharges": 50.0, "tenure": 24, "TechSupport": "Yes"}


@pytest.mark.parametrize(
    "level,overrides,expected",
    [
        ("low", {"Contract": "Month-to-month", "tenure": 1}, rules.ROUTINE),
        ("high", {"Contract": "Month-to-month", "MonthlyCharges": 120.0}, rules.LONGER_CONTRACT),
        ("high", {"MonthlyCharges": 90.0}, rules.BETTER_PLAN),
        ("high", {"tenure": 6}, rules.ONBOARDING),
        ("medium", {"tenure": 3, "TechSupport": "No"}, rules.ONBOARDING),
        ("medium", {"TechSupport": "No"}, rules.TECH_SUPPORT),
        ("medium", {"Contract": "Month-to-month"}, rules.DEFAULT),
        ("high", {}, rules.DEFAULT),
    ],
)
def test_rules_first_match(level, overrides, expected):
    assert rules.suggest_action(BASE | overrides, level, PARAMS) == expected


def test_frozen_strings():
    assert rules.ROUTINE == "Routine care: no retention action needed"
    assert rules.LONGER_CONTRACT == "Discuss a longer-term contract"
    assert rules.BETTER_PLAN == "Review for a better-fitting service plan"
    assert rules.ONBOARDING == "Check onboarding experience"
    assert rules.TECH_SUPPORT == "Offer tech support services"
    assert rules.DEFAULT == "Review account with the customer"


def test_rules_ignore_audit_columns():
    row = BASE | {"gender": "Female", "SeniorCitizen": "1"}
    assert rules.suggest_action(row, "medium", PARAMS) == rules.DEFAULT


def test_risk_level_boundaries():
    meta = {"threshold": 0.3, "threshold_high": 0.6}
    assert risk_level(0.2999, meta) == "low"
    assert risk_level(0.3, meta) == "medium"
    assert risk_level(0.5999, meta) == "medium"
    assert risk_level(0.6, meta) == "high"
