import numpy as np
import pandas as pd
import pytest

from churn.data import clean
from churn.features import (
    CATEGORICAL,
    MODEL_COLUMNS,
    RAW_COLUMNS,
    add_features,
    build_preprocessor,
    feature_groups,
    to_model_frame,
)


def _row(**overrides) -> dict:
    row = {
        "Partner": "No",
        "Dependents": "No",
        "tenure": 10,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 20.0,
        "TotalCharges": 200.0,
    }
    row.update(overrides)
    return row


def test_phone_only_customer_has_one_service():
    out = add_features(pd.DataFrame([_row()]))
    assert out.loc[0, "total_services"] == 1
    assert out.loc[0, "support_services"] == 0


def test_fibre_with_all_addons_counts_nine_services():
    addons = {
        c: "Yes"
        for c in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
    }
    row = _row(InternetService="Fiber optic", MultipleLines="Yes", **addons)
    out = add_features(pd.DataFrame([row]))
    assert out.loc[0, "total_services"] == 9
    assert out.loc[0, "support_services"] == 4


@pytest.mark.parametrize(
    "tenure,monthly,total,expected",
    [
        (0, 50.0, 0.0, 1.0),
        (5, 50.0, 0.0, 1.0),
        (10, 50.0, 500.0, 1.0),
        (10, 100.0, 100.0, 2.0),  # ratio 10 clipped to 2
        (10, 10.0, 1000.0, 0.5),  # ratio 0.1 clipped to 0.5
    ],
)
def test_charge_ratio(tenure, monthly, total, expected):
    row = _row(tenure=tenure, MonthlyCharges=monthly, TotalCharges=total)
    value = add_features(pd.DataFrame([row])).loc[0, "charge_ratio"]
    assert np.isfinite(value)
    assert value == pytest.approx(expected)


def test_add_features_is_pure():
    df = pd.DataFrame([_row()])
    before = df.copy()
    add_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_preprocessor_shapes(schema, synthetic_df):
    df = clean(synthetic_df)
    frame = to_model_frame(df)
    assert list(frame.columns) == MODEL_COLUMNS
    pre = build_preprocessor(schema).fit(frame)
    X = pre.transform(frame).astype(np.float32)
    assert X.shape == (len(df), 45)
    assert X.dtype == np.float32
    groups = feature_groups(pre)
    assert len(groups) == 45
    assert len(set(groups)) == 20
    raw = build_preprocessor(schema, engineered=False).fit(frame)
    assert raw.transform(frame).shape[1] == 42


def test_column_lists_match_schema(schema):
    assert CATEGORICAL == list(schema["categorical"])
    assert len(RAW_COLUMNS) == 17
    assert set(RAW_COLUMNS) <= set(schema["raw_columns"])
    assert not {"gender", "SeniorCitizen", "customerID", "Churn"} & set(RAW_COLUMNS)
