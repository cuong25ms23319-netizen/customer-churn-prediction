import json
import shutil

import pytest

from churn import artifacts


def _reports(tmp_path, version):
    rep = tmp_path / "reports"
    (rep / "figures").mkdir(parents=True)
    (rep / "metrics_val.json").write_text(json.dumps({"version": version}))
    (rep / "fairness_val.md").write_text("# fairness\n")
    (rep / "figures/shap_global.png").write_bytes(b"png")
    (rep / "test_metrics.json").write_text(
        json.dumps(
            {
                "champion": "E02",
                "experiments": {"E02": {"metrics": {"ap": {"point": 0.61}, "roc_auc": None}}},
            }
        )
    )
    return rep


def _bundle(models_root, tmp_path, version="v1"):
    dst = tmp_path / version
    shutil.copytree(models_root / "test-fixture-xgb", dst)
    meta = json.loads((dst / "metadata.json").read_text())
    meta["version"] = version
    (dst / "metadata.json").write_text(json.dumps(meta))
    return dst


def test_stage_writes_full_set(models_root, tmp_path, synthetic_split):
    bundle = _bundle(models_root, tmp_path)
    rep = _reports(tmp_path, "v1")
    _, val_df, _ = synthetic_split
    files = artifacts.stage(bundle, tmp_path / "out", reports_dir=rep, val_df=val_df)
    for name in [
        "model_card.md",
        "config/train.yaml",
        "config/lib_versions.json",
        "data/schema.yaml",
        "evaluation/metrics_val.json",
        "evaluation/pr_curve.png",
        "evaluation/calibration.png",
        "evaluation/confusion_matrix.png",
        "evaluation/threshold_sweep.png",
        "explainability/shap_global.png",
        "fairness/fairness_val.md",
        "test_once/test_metrics.json",
    ]:
        assert name in files, name
    card = (tmp_path / "out/model_card.md").read_text()
    assert "# Model card: churn-model v1" in card
    assert "AP 0.610" in card  # test numbers are copied, not recomputed
    assert "ROC-AUC n/a" in card


def test_reports_of_another_version_are_not_attached(models_root, tmp_path):
    bundle = _bundle(models_root, tmp_path, "v5")
    rep = _reports(tmp_path, "v1")
    files = artifacts.stage(bundle, tmp_path / "out", reports_dir=rep)
    assert not any(f.startswith(("fairness/", "test_once/", "evaluation/")) for f in files)
    assert "Test (evaluated once" not in (tmp_path / "out/model_card.md").read_text()


def test_log_to_run_uploads_and_tags(models_root, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    try:
        with mlflow.start_run() as run:
            pass
        staged = tmp_path / "staged"
        artifacts.stage(_bundle(models_root, tmp_path), staged, reports_dir=tmp_path / "none")
        artifacts.log_to_run(run.info.run_id, staged, "abc123")
        client = mlflow.tracking.MlflowClient()
        tags = client.get_run(run.info.run_id).data.tags
        assert tags["data_sha256"] == "abc123"
        assert tags["artifact_set"] == "full"
        names = {f.path for f in client.list_artifacts(run.info.run_id)}
        assert {"model_card.md", "config", "data"} <= names
    finally:
        mlflow.set_tracking_uri(None)
