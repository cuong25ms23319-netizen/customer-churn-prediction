import pytest

from churn import train as T
from churn.evaluate import GateError


def test_unreachable_gate_writes_nothing(tmp_path, synthetic_split, fixture_cfg, schema):
    train_df, val_df, _ = synthetic_split
    cfg = dict(fixture_cfg) | {"gate": {"min_val_ap": 1.01}}
    with pytest.raises(GateError):
        T.build_bundle(train_df, val_df, cfg, schema, "gated", tmp_path, model="lr")
    assert not (tmp_path / "gated").exists()
    assert list(tmp_path.iterdir()) == []


def test_main_gate_failure_exits_3(tmp_path, schema, synthetic_df, fixture_cfg, monkeypatch):
    from tests.model.test_train import _write_inputs

    fixture_cfg = dict(fixture_cfg) | {"gate": {"min_val_ap": 1.01}}
    _write_inputs(tmp_path, schema, synthetic_df, fixture_cfg)
    monkeypatch.setenv("CHURN_SCHEMA_PATH", str(tmp_path / "schema.yaml"))
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path / "models"))
    args = ["--config", str(tmp_path / "cfg.yaml"), "--version", "g1", "--model", "lr"]
    assert T.main([*args, "--no-mlflow"]) == 3
    assert not (tmp_path / "models/g1").exists()
