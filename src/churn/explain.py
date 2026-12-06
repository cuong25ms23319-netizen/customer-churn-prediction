"""SHAP explanations on the log-odds scale, aggregated to the 20 model features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from churn.bundle import Bundle, encode, predict_proba
from churn.evaluate import logit
from churn.features import ENGINEERED, MODEL_COLUMNS, add_features

# The plan's default is "gradient" (GradientExplainer, nsamples=200). On the pinned versions its
# Monte-Carlo residual on the MLP fixture was a median 0.13 logit (> the 0.1 test bound), so per the
# plan's fallback rule the MLP uses PermutationExplainer(seed=42), which is exactly additive.
MLP_EXPLAINER = "permutation"
NOTE = "Model contributions on the log-odds scale; not causes."


def build_explainer(model_type: str, model, background: np.ndarray):
    import shap

    if model_type == "lr":
        return shap.LinearExplainer(model, background)
    if model_type == "xgb":
        return shap.TreeExplainer(model)
    if model_type == "mlp":
        from churn.train import predict_logit

        model.eval()
        background = np.asarray(background, dtype=np.float32)
        if MLP_EXPLAINER == "gradient":
            import torch

            explainer = shap.GradientExplainer(model, torch.from_numpy(background))
        else:
            masker = shap.maskers.Independent(background, max_samples=len(background))
            explainer = shap.PermutationExplainer(
                lambda x: predict_logit(model, x), masker, seed=42
            )
        explainer.base_logit = float(predict_logit(model, background).mean())
        return explainer
    raise ValueError(f"no explainer for model_type {model_type!r}")


def shap_logit(explainer, model_type: str, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw-logit SHAP values (n, input_dim) and the base value."""
    X = np.asarray(X, dtype=np.float32)
    if model_type == "mlp" and MLP_EXPLAINER == "gradient":
        import torch

        phi = explainer.shap_values(torch.from_numpy(X), nsamples=200, rseed=42)
        phi = np.asarray(phi, dtype=np.float64)
        if phi.ndim == 3:
            phi = phi[..., 0]
        return phi, explainer.base_logit
    if model_type == "mlp":
        result = explainer(X, silent=True)
        return np.asarray(result.values, dtype=np.float64), explainer.base_logit
    phi = np.asarray(explainer.shap_values(X), dtype=np.float64)
    base = float(np.ravel(explainer.expected_value)[0])
    return phi.reshape(len(X), -1), base


def aggregate(phi: np.ndarray, groups: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(np.asarray(phi), columns=range(len(groups)))
    frame.columns = groups
    out = frame.T.groupby(level=0, sort=False).sum().T
    return out[[c for c in MODEL_COLUMNS if c in out.columns]]


def explain_one(bundle: Bundle, row: dict, explainer=None, top_k: int = 5) -> dict:
    meta = bundle.metadata
    explainer = explainer or build_explainer(bundle.model_type, bundle.model, bundle.background)
    df = pd.DataFrame([row])
    X = encode(bundle.preprocessor, df)
    score = float(predict_proba(bundle, df)[0])
    phi_raw, base_raw = shap_logit(explainer, bundle.model_type, X)
    a, b = meta["calibration"]["a"], meta["calibration"]["b"]
    phi = aggregate(a * phi_raw, meta["feature_groups"]).iloc[0]
    base = a * base_raw + b
    score_logit = float(logit(score))
    values = add_features(df).iloc[0]
    ranked = phi.reindex(phi.abs().sort_values(ascending=False, kind="stable").index)
    contributions = []
    for feature, value in ranked.iloc[:top_k].items():
        raw = values[feature]
        if feature in ENGINEERED or isinstance(raw, np.floating):
            raw = float(raw)
        elif isinstance(raw, np.integer):
            raw = int(raw)
        contributions.append({"feature": feature, "value": raw, "shap": float(value)})
    return {
        "churn_score": score,
        "unit": "log-odds",
        "base_value": float(base),
        "logit": score_logit,
        "residual": float(base + phi.sum() - score_logit),
        "note": NOTE,
        "contributions": contributions,
    }


def global_importance(bundle: Bundle, df_val, n: int = 500, seed: int = 42) -> pd.Series:
    """Mean |SHAP| per model feature on the calibrated log-odds scale."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df_val), min(n, len(df_val)), replace=False)
    X = encode(bundle.preprocessor, df_val.iloc[np.sort(idx)])
    explainer = build_explainer(bundle.model_type, bundle.model, bundle.background)
    phi, _ = shap_logit(explainer, bundle.model_type, X)
    a = bundle.metadata["calibration"]["a"]  # same scale as /explain: calibrated log-odds
    return aggregate(a * phi, bundle.metadata["feature_groups"]).abs().mean()


def reasons(bundle: Bundle, explainer, X: np.ndarray) -> pd.Series:
    """SHAP per model feature for one encoded row (calibrated log-odds), largest |value| first.

    The light version of explain_one for /predict: X is already encoded, nothing is recomputed.
    """
    phi, _ = shap_logit(explainer, bundle.model_type, X)
    a = bundle.metadata["calibration"]["a"]
    sv = aggregate(a * phi, bundle.metadata["feature_groups"]).iloc[0]
    return sv.reindex(sv.abs().sort_values(ascending=False, kind="stable").index)
