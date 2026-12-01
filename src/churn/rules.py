"""Retention suggestion rules (frozen strings, first match wins)."""

from __future__ import annotations

ROUTINE = "Routine care: no retention action needed"
LONGER_CONTRACT = "Discuss a longer-term contract"
BETTER_PLAN = "Review for a better-fitting service plan"
ONBOARDING = "Check onboarding experience"
TECH_SUPPORT = "Offer tech support services"
DEFAULT = "Review account with the customer"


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
