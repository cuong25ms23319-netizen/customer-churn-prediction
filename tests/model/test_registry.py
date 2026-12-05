import json
import shutil

import pytest

from churn import registry
from churn.bundle import load_bundle


@pytest.fixture()
def mlflow_local(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)  # sqlite store; artifacts land in tmp_path/mlruns
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    yield tmp_path
    mlflow.set_tracking_uri(None)


def _copy(models_root, src, dst_root, name):
    dst = dst_root / name
    shutil.copytree(models_root / src, dst)
    meta = json.loads((dst / "metadata.json").read_text())
    meta["version"] = name
    (dst / "metadata.json").write_text(json.dumps(meta))
    return dst


def test_register_alias_fetch_roundtrip(mlflow_local, models_root):
    src_root = mlflow_local / "src"
    v1 = _copy(models_root, "test-fixture-xgb", src_root, "v1")
    v2 = _copy(models_root, "test-fixture-lr", src_root, "v2")
    mv1 = registry.register(v1)
    mv2 = registry.register(v2)
    assert (str(mv1.version), str(mv2.version)) == ("1", "2")
    assert str(registry.register(v1).version) == "1"  # idempotent per bundle version
    registry.set_alias("champion", mv1.version, "baseline")
    registry.set_alias("challenger", mv2.version, "new")
    assert registry.resolve("champion").tags["bundle_version"] == "v1"
    tags = registry._client().get_model_version(registry.MODEL_NAME, "1").tags
    assert tags["model_type"] == "xgb" and "baseline" in tags["champion_since"]

    serve_root = mlflow_local / "models"
    path = registry.fetch(registry.resolve("challenger"), serve_root)
    assert path == serve_root / "v2"
    assert load_bundle(path).version == "v2"
    assert oct(path.stat().st_mode)[-3:] == "755"
    assert registry.fetch(registry.resolve("challenger"), serve_root) == path  # already there

    rows = registry.describe()
    assert [(r["bundle_version"], r["aliases"]) for r in rows] == [
        ("v1", "champion"),
        ("v2", "challenger"),
    ]
    registry.set_alias("champion", "2", "promote")
    assert str(registry.resolve("champion").version) == "2"


def test_fetch_rejects_a_corrupted_bundle(mlflow_local, models_root):
    bad = _copy(models_root, "test-fixture-lr", mlflow_local / "src", "v7")
    meta = json.loads((bad / "metadata.json").read_text())
    meta["golden"][0]["churn_score"] += 0.5
    (bad / "metadata.json").write_text(json.dumps(meta))
    mv = registry.register(bad)
    with pytest.raises(registry.RegistryError, match="failed bundle checks"):
        registry.fetch(mv, mlflow_local / "models")
    assert not (mlflow_local / "models" / "v7").exists()  # nothing half-written is left


def test_unknown_alias_and_cli(mlflow_local, models_root, monkeypatch, capsys):
    with pytest.raises(registry.RegistryError):
        registry.resolve("champion")
    with pytest.raises(registry.RegistryError):
        registry.set_alias("prod", "1")
    root = mlflow_local / "models"
    _copy(models_root, "test-fixture-mlp", root, "v3")
    monkeypatch.setenv("MODELS_ROOT", str(root))
    assert registry.main(["register", "--version", "v3", "--alias", "champion"]) == 0
    assert registry.main(["list"]) == 0
    assert "| 1 | v3 | mlp |" in capsys.readouterr().out
    assert registry.main(["fetch", "--alias", "champion", "--print-version"]) == 0
    assert capsys.readouterr().out.strip() == "v3"
    assert registry.main(["promote", "--model-version", "1", "--reason", "x"]) == 0
    assert registry.main(["fetch", "--alias", "challenger"]) == 1


def test_register_relogs_a_bundle_changed_since_training(mlflow_local, models_root):
    import mlflow

    bundle = _copy(models_root, "test-fixture-lr", mlflow_local / "src", "v4")
    (bundle / "reference.json").rename(mlflow_local / "ref.json")
    mlflow.set_experiment("churn")
    with mlflow.start_run() as run:  # the training run logged the bundle without reference.json
        mlflow.log_artifacts(str(bundle), artifact_path="bundle")
    (mlflow_local / "ref.json").rename(bundle / "reference.json")  # backfilled afterwards
    mv = registry.register(bundle, run.info.run_id)
    assert mv.run_id != run.info.run_id
    assert mv.tags["training_run_id"] == run.info.run_id
    fetched = registry.fetch(mv, mlflow_local / "models")
    assert (fetched / "reference.json").is_file()
