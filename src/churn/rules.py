"""Retention suggestions.

Preferred: pick the action from the customer's main SHAP reason (`action_from_reasons`).
Fallback: the fixed rules in `suggest_action` (first match wins), used when the model has no fast
explainer (MLP) or no actionable reason pushes the risk up.
"""

from __future__ import annotations

ROUTINE = "Routine care: no retention action needed"
LONGER_CONTRACT = "Discuss a longer-term contract"
BETTER_PLAN = "Review for a better-fitting service plan"
ONBOARDING = "Check onboarding experience"
TECH_SUPPORT = "Offer tech support services"
DEFAULT = "Review account with the customer"
AUTO_PAY = "Suggest automatic payment"

# Features the company can act on, and what to offer. Anything else (e.g. Partner, Dependents)
# is not a reason we can change, so it is skipped.
REASON_ACTIONS = {
    "Contract": LONGER_CONTRACT,
    "tenure": ONBOARDING,
    "TechSupport": TECH_SUPPORT,
    "OnlineSecurity": TECH_SUPPORT,
    "MonthlyCharges": BETTER_PLAN,
    "InternetService": BETTER_PLAN,
    "PaymentMethod": AUTO_PAY,
}


def action_from_reasons(reasons) -> tuple[str, str] | None:
    """(action, feature) for the strongest actionable reason that raises the risk, or None.

    `reasons` is (feature, shap) pairs sorted by |shap|, so the first positive match is the
    largest one.
    """
    for feature, value in reasons:
        if value > 0 and feature in REASON_ACTIONS:
            return REASON_ACTIONS[feature], feature
    return None


def suggest_action(row: dict, level: str, rule_params: dict) -> str:
    """Never reads gender or SeniorCitizen."""
    if level == "low":
        return ROUTINE
    if level == "high" and row["Contract"] == "Month-to-month":
        return LONGER_CONTRACT
    if level == "high" and float(row["MonthlyCharges"]) >= rule_params["monthly_charges_p75"]:
        return BETTER_PLAN
    if int(row["tenure"]) <= 6:
        return ONBOARDING
    if row["TechSupport"] == "No":
        return TECH_SUPPORT
    return DEFAULT
