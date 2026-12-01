import typing

import numpy as np
import pandas as pd
import pytest

from api.schemas import CustomerFeatures
from churn.bundle import load_bundle, predict_proba
from churn.features import CATEGORICAL, RAW_COLUMNS


def test_api_score_equals_offline(make_client, models_root, bundle_type, example):
    version = f"test-fixture-{bundle_type}"
    with make_client(version) as c:
        api_score = c.post("/predict", json=example).json()["churn_score"]
    offline = predict_proba(load_bundle(models_root / version), pd.DataFrame([example]))[0]
    assert api_score == pytest.approx(float(offline), abs=1e-6)


def test_contract_parity(schema, models_root, bundle_type):
    meta = load_bundle(models_root / f"test-fixture-{bundle_type}").metadata
    fields = CustomerFeatures.model_fields
    assert list(fields) == RAW_COLUMNS == meta["raw_columns"]
    for col in CATEGORICAL:
        literal = list(typing.get_args(fields[col].annotation))
        assert literal == schema["categorical"][col] == meta["categories"][col], col
    assert np.isclose(meta["calibration"]["a"], meta["calibration"]["a"])
