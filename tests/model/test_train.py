import json

import numpy as np
import pytest
import yaml

from churn import train as T
from churn.evaluate import ranking_metrics
from churn.features import build_preprocessor, to_model_frame


@pytest.fixture(scope="module")
def matrices(schema, synthetic_split):
    train_df, val_df, _ = synthetic_split
    pre = build_preprocessor(schema).fit(to_model_frame(train_df))
    X = pre.transform(to_model_frame(train_df)).astype(np.float32)
    Xv = pre.transform(to_model_frame(val_df)).astype(np.float32)
    return X, train_df["y"].to_numpy(), Xv, val_df["y"].to_numpy()


def test_lr_and_xgb_deterministic(matrices, fixture_cfg):
    X, y, Xv, yv = matrices
    a = T.predict_logit(T.train_lr(X, y, fixture_cfg), Xv)
    b = T.predict_logit(T.train_lr(X, y, fixture_cfg), Xv)
    np.testing.assert_array_equal(a, b)
    a = T.predict_logit(T.train_xgb(X, y, Xv, yv, fixture_cfg), Xv)
    b = T.predict_logit(T.train_xgb(X, y, Xv, yv, fixture_cfg), Xv)
    np.testing.assert_array_equal(a, b)


def test_mlp_deterministic(matrices, fixture_cfg):
    X, y, Xv, yv = matrices
    m1, h1 = T.train_mlp(X, y, Xv, yv, fixture_cfg, seed=42, pos_weight=None)
    m2, _ = T.train_mlp(X, y, Xv, yv, fixture_cfg, seed=42, pos_weight=None)
    np.testing.assert_allclose(T.predict_logit(m1, Xv), T.predict_logit(m2, Xv), atol=1e-6)
    assert len(h1["train_loss"]) == len(h1["val_ap"]) > 0


def test_xgb_refit_matches_early_stopped(matrices, fixture_cfg):
    from xgboost import XGBClassifier

    X, y, Xv, yv = matrices
    params = T._xgb_params(fixture_cfg, y)
    early = XGBClassifier(**params).fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    refit = T.train_xgb(X, y, Xv, yv, fixture_cfg)
    assert refit.n_estimators == early.best_iteration + 1
    np.testing.assert_allclose(
        early.predict(Xv, output_margin=True, iteration_range=(0, refit.n_estimators)),
        refit.predict(Xv, output_margin=True),
        atol=1e-6,
    )


def test_experiments_beat_dummy(synthetic_split, fixture_cfg, schema):
    train_df, val_df, _ = synthetic_split
    _, results = T.run_experiments(
        train_df, val_df, fixture_cfg, schema, T.EXP_IDS_BY_MODEL["auto"]
    )
    prevalence = val_df["y"].mean()
    assert abs(results["E00"].val_ap - prevalence) <= 0.03
    assert results["E00"].threshold is None and results["E00"].metrics_val["f1"] is None
    for exp_id in ("E01", "E02", "E03", "E04"):
        assert results[exp_id].val_ap > results["E00"].val_ap, exp_id
        assert results[exp_id].calibration["a"] > 0
    ap = ranking_metrics(val_df["y"], results["E01"].logits)["ap"]
    assert ap == pytest.approx(results["E01"].val_ap)


class _R:
    def __init__(self, ap):
        self.val_ap = ap


def test_select_champion_prefers_simpler_within_margin():
    results = {"E01": _R(0.650), "E02": _R(0.659), "E03": _R(0.670), "E04": _R(0.665)}
    assert T.select_champion(results, "auto", 0.01) == "E03"
    results["E02"] = _R(0.661)
    assert T.select_champion(results, "auto", 0.01) == "E02"
    results["E01"] = _R(0.665)
    assert T.select_champion(results, "auto", 0.01) == "E01"
    assert T.select_champion(results, "mlp", 0.01) == "E03"
    assert T.select_champion({"E03": _R(0.60), "E04": _R(0.62)}, "mlp", 0.01) == "E04"
    assert T.select_champion(results, "xgb") == "E02"


def _write_inputs(tmp_path, schema, synthetic_df, fixture_cfg):
    blank = int((synthetic_df["TotalCharges"].str.strip() == "").sum())
    s = dict(schema)
    s["data"] = dict(schema["data"]) | {
        "expected": {"n_rows": 300, "n_churn": 81, "n_blank_total_charges": blank}
    }
    (tmp_path / "schema.yaml").write_text(yaml.safe_dump(s))
    synthetic_df.to_csv(tmp_path / "telco.csv", index=False)
    cfg = dict(fixture_cfg)
    cfg["data"] = {"csv": str(tmp_path / "telco.csv")}
    cfg["split"] = {"path": str(tmp_path / "split.json"), "id": "split_v1"}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))


def test_main_full_run_no_mlflow(tmp_path, schema, synthetic_df, fixture_cfg, monkeypatch):
    _write_inputs(tmp_path, schema, synthetic_df, fixture_cfg)
    monkeypatch.setenv("CHURN_SCHEMA_PATH", str(tmp_path / "schema.yaml"))
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path / "models"))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    args = ["--config", str(tmp_path / "cfg.yaml"), "--version", "dev1", "--no-mlflow"]
    reports = tmp_path / "reports"
    assert T.main([*args, "--reports-dir", str(reports)]) == 0
    assert (tmp_path / "split.json").exists()
    bundle = tmp_path / "models/dev1"
    assert (bundle / "metadata.json").exists()
    cands = sorted(p.name for p in (bundle / "candidates").iterdir())
    assert cands == ["E00", "E01", "E02", "E03", "E04"]
    for name in ("metrics_val.json", "experiments.csv", "feature_ablation.md", "fairness_val.md"):
        assert (reports / name).exists(), name
    assert (reports / "figures/mlp_learning_curve.png").exists()
    assert (reports / "figures/shap_global.png").exists()
    summary = json.loads((reports / "metrics_val.json").read_text())
    assert summary["split"] == "validation"
    # Existing version -> exit 4; partial run writes no reports.
    assert T.main(args) == 4
    assert (
        T.main(
            [
                *args[:3],
                "dev2",
                "--no-mlflow",
                "--model",
                "lr",
                "--reports-dir",
                str(tmp_path / "r2"),
            ]
        )
        == 0
    )
    assert not (tmp_path / "r2").exists()


def test_main_validation_failure_exits_2(tmp_path, schema, synthetic_df, fixture_cfg, monkeypatch):
    _write_inputs(tmp_path, schema, synthetic_df, fixture_cfg)
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path / "models"))
    args = ["--config", str(tmp_path / "cfg.yaml"), "--version", "dev1", "--no-mlflow"]
    assert T.main(args) == 2  # real-file counts in the default schema do not match


def test_main_with_mlflow(tmp_path, schema, synthetic_df, fixture_cfg, monkeypatch):
    _write_inputs(tmp_path, schema, synthetic_df, fixture_cfg)
    monkeypatch.setenv("CHURN_SCHEMA_PATH", str(tmp_path / "schema.yaml"))
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    args = ["--config", str(tmp_path / "cfg.yaml"), "--version", "dev1", "--model", "lr"]
    assert T.main(args) == 0
    meta = json.loads((tmp_path / "models/dev1/metadata.json").read_text())
    assert meta["mlflow_run_id"]
