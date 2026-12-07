"""Customer list for the care-team page (/ui).

Reads a customer CSV (same columns as the Telco file), scores every customer once per model
version and keeps the result in memory. The list is a read-only view: it does not count towards
the business metrics; only a click (which calls /predict) does.

gender, SeniorCitizen and Churn are never returned.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from churn.bundle import Bundle, predict_proba, risk_level
from churn.data import load_raw
from churn.features import RAW_COLUMNS

LIST_COLUMNS = ["Contract", "tenure", "MonthlyCharges", "InternetService"]


def load_customers(path: Path) -> pd.DataFrame:
    """customerID + the 17 model fields, with numbers as numbers."""
    df = load_raw(path)[["customerID", *RAW_COLUMNS]].copy()
    df["tenure"] = pd.to_numeric(df["tenure"]).astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"]).astype(float)
    total = df["TotalCharges"].where(df["TotalCharges"] != "", "0")  # blank = new customer
    df["TotalCharges"] = pd.to_numeric(total).astype(float)
    return df.set_index("customerID", drop=False)


def score_customers(bundle: Bundle, customers: pd.DataFrame) -> list[dict]:
    """One row per customer for the list, highest risk first."""
    scores = predict_proba(bundle, customers[RAW_COLUMNS])
    rows = []
    for (customer_id, row), score in zip(customers.iterrows(), scores, strict=True):
        rows.append(
            {
                "customerID": customer_id,
                "churn_score": round(float(score), 4),
                "risk_level": risk_level(float(score), bundle.metadata),
                **{col: row[col] for col in LIST_COLUMNS},
            }
        )
    rows.sort(key=lambda r: r["churn_score"], reverse=True)
    return rows


def customer_fields(customers: pd.DataFrame, customer_id: str) -> dict | None:
    """The 17 fields of one customer, ready to send to /predict and /explain."""
    if customer_id not in customers.index:
        return None
    row = customers.loc[customer_id, RAW_COLUMNS]
    return {
        col: (row[col].item() if hasattr(row[col], "item") else row[col]) for col in RAW_COLUMNS
    }
