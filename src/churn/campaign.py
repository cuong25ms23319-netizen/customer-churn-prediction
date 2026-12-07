"""Retention campaign assumptions, shared by the profit report and the executive dashboard.

Every customer above the threshold (medium or high risk) is called and offered a discount:
- a call costs CONTACT_COST, plus an offer worth OFFER_MONTHS of the customer's bill;
- a customer who would have left stays with probability SUCCESS_RATE;
- a customer kept is worth MONTHS_KEPT months of MonthlyCharges.

The numbers are examples: replace them with the company's own.
"""

CONTACT_COST = 10.0  # dollars per call
OFFER_MONTHS = 1  # discount: one month's bill
SUCCESS_RATE = 0.30  # share of would-be churners who stay after the call
MONTHS_KEPT = 12  # months of revenue a kept customer is worth


def call_cost(monthly_charges):
    """Cost of calling one customer: the call plus the offer."""
    return CONTACT_COST + OFFER_MONTHS * monthly_charges


def expected_saved(churn_score, monthly_charges, success_rate=SUCCESS_RATE):
    """Revenue we expect to keep by calling one customer, given the model's churn probability."""
    return churn_score * success_rate * MONTHS_KEPT * monthly_charges
