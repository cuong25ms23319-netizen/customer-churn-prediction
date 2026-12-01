import json

import pytest

from churn import train as T
from churn.evaluate import evaluate_test

METRICS = ("ap", "roc_auc", "brier", "precision", "recall", "f1", "lift_at_10")


@pytest.fixture(scope="module")
def full_bundle(tmp_path_factory, synthetic_split, fixture_cfg, schema):
    train_df, val_df, _ = synthetic_split
    root = tmp_path_factory.mktemp("full")
    return T.build_bundle(
        train_df, val_df, fixture_cfg, schema, "v-test", root, model="auto", keep_candidates=True
    )


def test_all_experiments_with_cis_and_refuses_twice(full_bundle, synthetic_split, tmp_path):
    _, val_df, test_df = synthetic_split
    out = tmp_path / "reports/test_metrics.json"
    result = evaluate_test(full_bundle, val_df, test_df, out, n_boot=50)
    assert set(result["experiments"]) == {"E00", "E01", "E02", "E03", "E04"}
    for exp_id, exp in result["experiments"].items():
        for name in METRICS:
            value = exp["metrics"][name]
            if exp_id == "E00" and name in ("precision", "recall", "f1"):
                assert value is None
                continue
            assert value["lo"] <= value["point"] <= value["hi"], (exp_id, name)
    assert set(result["targets"]) == {"brier", "brier_skill", "lift_at_10"}
    assert (out.parent / "fairness_test.md").exists()

    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        evaluate_test(full_bundle, val_df, test_df, out, n_boot=50)
    assert out.read_bytes() == before
    assert json.loads(before)["git_sha"]


def test_requires_candidates(models_root, synthetic_split, tmp_path):
    _, val_df, test_df = synthetic_split
    with pytest.raises(FileNotFoundError):
        evaluate_test(models_root / "test-fixture-lr", val_df, test_df, tmp_path / "t.json")


def test_cli_runs_once(tmp_path, schema, synthetic_df, fixture_cfg, monkeypatch):
    from churn import evaluate
    from tests.model.test_train import _write_inputs

    _write_inputs(tmp_path, schema, synthetic_df, fixture_cfg)
    monkeypatch.setenv("CHURN_SCHEMA_PATH", str(tmp_path / "schema.yaml"))
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path / "models"))
    cfg = str(tmp_path / "cfg.yaml")
    train_args = ["--config", cfg, "--version", "v1", "--no-mlflow"]
    assert T.main([*train_args, "--reports-dir", str(tmp_path / "reports")]) == 0
    out = str(tmp_path / "reports/test_metrics.json")
    args = ["--version", "v1", "--config", cfg, "--out", out]
    assert evaluate.main(args) == 0
    assert evaluate.main(args) == 1
