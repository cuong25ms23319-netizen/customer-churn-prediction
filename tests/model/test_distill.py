"""E07: MLP-PLR ensemble distilled from teacher soft labels."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from churn import train as T
from churn.bundle import load_bundle, predict_proba
from churn.explain import build_explainer, explain_one

KD = {
    "min_coverage": 0.9,
    "k": 4,
    "d": 4,
    "sigma": 0.5,
    "hidden": [16],
    "dropout": 0.1,
    "lr": 1.0e-3,
    "weight_decay": 1.0e-4,
    "batch_size": 64,
    "max_epochs": 15,
    "patience": 5,
    "seeds": [1, 2],
}


@pytest.fixture()
def kd_cfg(tmp_path, fixture_cfg, synthetic_split):
    """Fixture config plus a kd section; the 'teacher' is a noisy copy of the labels."""
    train_df = synthetic_split[0]
    rng = np.random.default_rng(0)
    logit = (train_df["y"].to_numpy() * 2.0 - 1.0) * 1.5 + rng.normal(0, 0.5, len(train_df))
    ids = train_df["customerID"].astype(str)
    teacher = {"teacher": "fake", "license": "none", "logit": dict(zip(ids, logit, strict=True))}
    path = tmp_path / "teacher.json"
    path.write_text(json.dumps(teacher))
    cfg = copy.deepcopy(fixture_cfg)
    cfg["kd"] = KD | {"teacher_path": str(path)}
    return cfg


def test_soft_targets_and_coverage(kd_cfg, synthetic_split):
    train_df = synthetic_split[0]
    soft, info = T.kd_targets(train_df, kd_cfg)
    assert soft.shape == (len(train_df),) and info["coverage"] == 1.0
    assert ((soft > 0) & (soft < 1)).all()
    # New customers have no teacher score: they keep their 0/1 label.
    extra = train_df.head(10).assign(customerID=[f"new-{i}" for i in range(10)])
    mixed = pd.concat([train_df, extra], ignore_index=True)
    soft2, info2 = T.kd_targets(mixed, kd_cfg)
    assert info2["coverage"] < 1.0
    assert set(np.unique(soft2[-10:])) <= {0.0, 1.0}
    # Too few scored rows -> E07 is refused, and `auto` leaves it out instead of failing.
    with pytest.raises(T.TeacherError, match="rerun"):
        T.kd_targets(extra, kd_cfg)
    assert not T.kd_available(extra, kd_cfg)
    assert not T.kd_available(train_df, kd_cfg | {"kd": KD | {"teacher_path": "missing.json"}})


def test_select_champion_production_override():
    class R:
        def __init__(self, ap):
            self.val_ap = ap

    results = {"E01": R(0.66), "E02": R(0.67), "E07": R(0.65)}
    assert T.select_champion(results, "auto", 0.01, production="E07") == "E07"
    assert T.select_champion(results, "auto", 0.01) == "E01"
    del results["E07"]  # teacher missing: fall back to the validation rule
    assert T.select_champion(results, "auto", 0.01, production="E07") == "E01"


def test_kd_bundle_round_trip(tmp_path, kd_cfg, synthetic_split, schema):
    train_df, val_df, _ = synthetic_split
    out = T.train_and_package(train_df, val_df, kd_cfg, schema, "kd1", tmp_path, model="kd")
    assert out.champion == "E07"
    meta = out.metadata
    assert meta["model_type"] == "mlp" and meta["arch"]["kind"] == "plr_ensemble"
    assert meta["arch"]["members"] == 2 and meta["distillation"]["teacher"] == "fake"
    assert meta["metrics_val"]["ap"] > val_df["y"].mean()
    bundle = load_bundle(out.path, schema)  # contract checks and golden rows
    p = predict_proba(bundle, val_df)
    assert p.shape == (len(val_df),) and ((p > 0) & (p < 1)).all()
    # The ensemble is the mean of its members' logits.
    X = np.asarray(out.preprocessor.transform(T.to_model_frame(val_df)), dtype=np.float32)
    members = np.stack([T.predict_logit(m, X) for m in bundle.model.members])
    np.testing.assert_allclose(T.predict_logit(bundle.model, X), members.mean(0), atol=1e-5)
    # Deterministic: the same seeds give the same model.
    again = T.train_and_package(train_df, val_df, kd_cfg, schema, "kd2", tmp_path, model="kd")
    np.testing.assert_allclose(predict_proba(load_bundle(again.path, schema), val_df), p, atol=1e-6)
    explainer = build_explainer(bundle.model_type, bundle.model, bundle.background)
    result = explain_one(bundle, meta["golden"][0]["input"], explainer)
    assert abs(result["residual"]) < 1e-3


def test_auto_adds_e07_only_with_teacher(tmp_path, kd_cfg, fixture_cfg, synthetic_split, schema):
    train_df, val_df, _ = synthetic_split
    cfg = copy.deepcopy(kd_cfg)
    cfg["selection"] = cfg["selection"] | {"production": "E07"}
    out = T.train_and_package(train_df, val_df, cfg, schema, "a1", tmp_path, model="auto")
    assert "E07" in out.results and out.champion == "E07"
    cfg["kd"] = cfg["kd"] | {"teacher_path": str(tmp_path / "none.json")}
    out = T.train_and_package(train_df, val_df, cfg, schema, "a2", tmp_path, model="auto")
    assert "E07" not in out.results and out.champion != "E07"
