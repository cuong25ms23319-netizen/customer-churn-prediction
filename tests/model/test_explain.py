import numpy as np
import pandas as pd
import pytest

from churn.bundle import load_bundle, predict_proba
from churn.evaluate import logit
from churn.explain import aggregate, build_explainer, explain_one, global_importance, shap_logit
from churn.features import MODEL_COLUMNS, RAW_COLUMNS


@pytest.fixture()
def loaded(models_root, bundle_type):
    bundle = load_bundle(models_root / f"test-fixture-{bundle_type}")
    return bundle, build_explainer(bundle.model_type, bundle.model, bundle.background)


def _rows(val_df, n=50):
    return [{c: r[c] for c in RAW_COLUMNS} for _, r in val_df.head(n).iterrows()]


def test_additivity(loaded, synthetic_split):
    bundle, explainer = loaded
    _, val_df, _ = synthetic_split
    rows = _rows(val_df, 50 if bundle.model_type != "mlp" else 20)
    residuals = [explain_one(bundle, r, explainer, top_k=20)["residual"] for r in rows]
    if bundle.model_type == "mlp":
        assert np.median(np.abs(residuals)) < 0.1
    else:
        assert np.max(np.abs(residuals)) < 1e-4


def test_payload_shape_and_sorting(loaded, example):
    bundle, explainer = loaded
    out = explain_one(bundle, example, explainer, top_k=20)
    assert len(out["contributions"]) == 20
    assert {c["feature"] for c in out["contributions"]} == set(MODEL_COLUMNS)
    mags = [abs(c["shap"]) for c in out["contributions"]]
    assert mags == sorted(mags, reverse=True)
    assert out["unit"] == "log-odds"
    p = predict_proba(bundle, pd.DataFrame([example]))[0]
    assert out["churn_score"] == pytest.approx(p)
    assert out["logit"] == pytest.approx(float(logit(p)))
    top3 = explain_one(bundle, example, explainer, top_k=3)["contributions"]
    assert [c["feature"] for c in top3] == [c["feature"] for c in out["contributions"][:3]]
    engineered = {c["feature"]: c["value"] for c in out["contributions"]}
    assert engineered["Contract"] == example["Contract"]
    assert isinstance(engineered["charge_ratio"], float)


def test_mlp_explanations_deterministic(models_root, example):
    bundle = load_bundle(models_root / "test-fixture-mlp")
    a = explain_one(bundle, example, build_explainer("mlp", bundle.model, bundle.background))
    b = explain_one(bundle, example, build_explainer("mlp", bundle.model, bundle.background))
    assert a == b


def test_aggregate_has_20_features(loaded, synthetic_split):
    bundle, explainer = loaded
    _, val_df, _ = synthetic_split
    from churn.bundle import encode

    phi, _ = shap_logit(explainer, bundle.model_type, encode(bundle.preprocessor, val_df.head(5)))
    agg = aggregate(phi, bundle.metadata["feature_groups"])
    assert agg.shape == (5, 20)
    np.testing.assert_allclose(agg.sum(axis=1), phi.sum(axis=1), atol=1e-9)


def test_global_importance(models_root, synthetic_split):
    bundle = load_bundle(models_root / "test-fixture-lr")
    _, val_df, _ = synthetic_split
    imp = global_importance(bundle, val_df, n=30)
    assert len(imp) == 20 and (imp >= 0).all()


def test_unknown_model_type():
    with pytest.raises(ValueError):
        build_explainer("dummy", None, np.zeros((1, 45), dtype=np.float32))
