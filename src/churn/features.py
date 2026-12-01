"""Feature engineering shared by training and serving."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_VERSION = 1

NUMERIC_RAW = ["tenure", "MonthlyCharges", "TotalCharges"]
ENGINEERED = ["total_services", "support_services", "charge_ratio"]
CATEGORICAL = [
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
# The 17 API / request fields, in dataset order.
RAW_COLUMNS = [
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]
MODEL_COLUMNS = NUMERIC_RAW + ENGINEERED + CATEGORICAL
SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
SUPPORT_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
_NO_SERVICE = {"No", "No internet service", "No phone service"}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with total_services, support_services and charge_ratio."""
    out = df.copy()
    services = out[SERVICE_COLS].astype(object)
    out["total_services"] = (~services.isin(_NO_SERVICE)).sum(axis=1).astype(float)
    out["support_services"] = (out[SUPPORT_COLS].astype(object) == "Yes").sum(axis=1).astype(float)
    tenure = pd.to_numeric(out["tenure"]).astype(float)
    monthly = pd.to_numeric(out["MonthlyCharges"]).astype(float)
    total = pd.to_numeric(out["TotalCharges"]).astype(float)
    valid = (tenure > 0) & (total > 0)
    avg = total / np.maximum(tenure, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(valid, monthly / avg.where(valid, 1.0), 1.0)
    ratio = np.where(np.isfinite(ratio), ratio, 1.0)
    out["charge_ratio"] = np.clip(ratio, 0.5, 2.0)
    return out


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = add_features(df)[MODEL_COLUMNS].copy()
    for col in NUMERIC_RAW + ENGINEERED:
        frame[col] = pd.to_numeric(frame[col]).astype("float64")
    for col in CATEGORICAL:
        frame[col] = frame[col].astype(object)
    return frame


def build_preprocessor(schema: dict, engineered: bool = True) -> ColumnTransformer:
    num = NUMERIC_RAW + ENGINEERED if engineered else list(NUMERIC_RAW)
    cats = [list(schema["categorical"][c]) for c in CATEGORICAL]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=cats,
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [("num", num_pipe, num), ("cat", cat_pipe, list(CATEGORICAL))],
        sparse_threshold=0.0,
    )


def feature_groups(pre: ColumnTransformer) -> list[str]:
    """Original feature name for every output column (built from the encoder, not strings)."""
    groups: list[str] = []
    for name, trans, cols in pre.transformers_:
        if name == "num":
            groups.extend(cols)
        elif name == "cat":
            enc = trans.named_steps["onehot"]
            for col, cats in zip(cols, enc.categories_, strict=True):
                groups.extend([col] * len(cats))
    return groups


def transform(pre: ColumnTransformer, df: pd.DataFrame) -> np.ndarray:
    """Raw frame -> encoded float32 matrix."""
    return np.asarray(pre.transform(to_model_frame(df)), dtype=np.float32)
