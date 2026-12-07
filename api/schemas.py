"""Request and response models of the API. Tests pin the field names."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_EXAMPLE = json.loads((Path(__file__).resolve().parents[1] / "examples/customer.json").read_text())

YesNo = Literal["No", "Yes"]
InternetDependent = Literal["No", "No internet service", "Yes"]


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": _EXAMPLE})

    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=72)
    PhoneService: YesNo
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetDependent
    OnlineBackup: InternetDependent
    DeviceProtection: InternetDependent
    TechSupport: InternetDependent
    StreamingTV: InternetDependent
    StreamingMovies: InternetDependent
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: float = Field(gt=0, le=150, allow_inf_nan=False)
    TotalCharges: float = Field(ge=0, allow_inf_nan=False)


class PredictResponse(BaseModel):
    churn_score: float
    risk_level: Literal["low", "medium", "high"]
    threshold: float
    model_version: str
    suggested_action: str
    main_reason: str | None = None  # feature behind the action, from SHAP
    second_action: str | None = None  # next suggestion, from the next SHAP reason
    second_reason: str | None = None


class Contribution(BaseModel):
    feature: str
    value: str | int | float
    shap: float


class ExplainResponse(BaseModel):
    model_version: str
    churn_score: float
    unit: str
    base_value: float
    logit: float
    residual: float
    note: str
    contributions: list[Contribution]


class ReadyResponse(BaseModel):
    status: str
    model_version: str | None
    error: str | None = None
