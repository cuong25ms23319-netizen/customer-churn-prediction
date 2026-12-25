from datetime import UTC, datetime

import pandas as pd
import pytest
import yaml

from churn import ops_status, retrain
from churn.config import REPO_ROOT
from churn.data import make_split
from churn.synthetic import make_synthetic


def test_goes_to_val_is_deterministic_and_close_to_share():
    ids = [f"C{i:05d}" for i in range(4000)]
    share = sum(retrain.goes_to_val(i, 0.15) for i in ids) / len(ids)
    assert 0.12 < share < 0.18
    assert retrain.goes_to_val("C00001", 0.15) == retrain.goes_to_val("C00001", 0.15)


def test_merge_keeps_test_locked_and_updates_known_customers(synthetic_split):
    train, val, test = synthetic_split
    known = train.iloc[[0]].assign(MonthlyCharges=99.5)
    in_test = test.iloc[[0]]
    fresh = train.iloc[[1, 2, 3]].assign(customerID=["NEW-1", "NEW-2", "NEW-3"])
    new = pd.concat([known, in_test, fresh], ignore_index=True)
    t2, v2, counts = retrain.merge(train, val, set(test["customerID"]), new, 0.5)
    assert counts["dropped_test"] == 1 and counts["updated"] == 1
    assert counts["new_train"] + counts["new_val"] == 3
    assert len(t2) + len(v2) == len(train) + len(val) + 3
    assert not set(test["customerID"]) & (set(t2["customerID"]) | set(v2["customerID"]))
    row = t2[t2["customerID"] == known["customerID"].iloc[0]]
    assert len(row) == 1 and row["MonthlyCharges"].iloc[0] == 99.5


def test_next_version(tmp_path):
    for name in ("v1", "v2", "test-fixture-lr", ".v9-tmp"):
        (tmp_path / name).mkdir()
    assert retrain.next_version(tmp_path) == "v3"
    assert retrain.next_version(tmp_path, ["v5"]) == "v6"


def test_next_run_weekly_slot():
    monday_1am = datetime(2026, 12, 7, 1, 0, tzinfo=UTC)
    assert retrain.next_run(monday_1am, 0, 2) == datetime(2026, 12, 7, 2, 0, tzinfo=UTC)
    monday_3am = datetime(2026, 12, 7, 3, 0, tzinfo=UTC)
    assert retrain.next_run(monday_3am, 0, 2) == datetime(2026, 12, 14, 2, 0, tzinfo=UTC)


@pytest.fixture()
def workspace(tmp_path, monkeypatch, schema):
    """A tiny project: synthetic base CSV + split, fast fixture config, empty incoming folder."""
    base = make_synthetic(schema, n=300, seed=0)
    csv = tmp_path / "base.csv"
    base.to_csv(csv, index=False)
    from churn.data import clean

    split_path = tmp_path / "split.json"
    make_split(clean(base), seed=42, out=split_path)
    cfg = yaml.safe_load((REPO_ROOT / "configs/fixture.yaml").read_text())
    cfg["data"]["csv"] = str(csv)
    cfg["split"]["path"] = str(split_path)
    # the fixture config has no teacher: train the plain baselines here (E07 is tested below)
    cfg["retrain"] = {"incoming_dir": str(tmp_path / "incoming"), "model": "auto"}
    (tmp_path / "incoming").mkdir()
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("OPS_STATUS_DIR", str(tmp_path / "status"))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("CHAMPION_VERSION", raising=False)
    (tmp_path / "models").mkdir()
    return tmp_path, config, cfg


def _drop_incoming(ws, schema, seed=1):
    new = make_synthetic(schema, n=120, seed=seed)
    new["customerID"] = [f"INC-{seed}-{i}" for i in range(len(new))]
    new.to_csv(ws / "incoming" / f"batch{seed}.csv", index=False)


def test_no_new_data_is_a_noop(workspace):
    ws, config, _ = workspace
    assert retrain.run(config, use_registry=False) == 0
    assert ops_status.read_status("retrain")["status"] == ops_status.NOOP
    assert not any((ws / "models").iterdir())


def test_new_data_trains_gated_version_then_noop(workspace, schema):
    ws, config, _ = workspace
    _drop_incoming(ws, schema)
    assert retrain.run(config, use_registry=False) == 0
    body = ops_status.read_status("retrain")
    assert body["status"] == ops_status.OK and body["version"] == "v1"
    assert body["data"]["new_train"] + body["data"]["new_val"] == 120
    assert (ws / "models/v1/reference.json").is_file()
    # same files again: nothing to learn, nothing trained
    assert retrain.run(config, use_registry=False) == 0
    assert ops_status.read_status("retrain")["detail"] == "no new data since last run"
    assert not (ws / "models/v2").exists()


def test_gate_rejects_worse_than_champion(workspace, schema, monkeypatch):
    ws, config, cfg = workspace
    _drop_incoming(ws, schema)
    assert retrain.run(config, use_registry=False) == 0  # v1 becomes the champion
    monkeypatch.setenv("CHAMPION_VERSION", "v1")
    cfg["retrain"]["ap_margin"] = -1.0  # demand +1.0 AP: impossible, must be rejected
    config.write_text(yaml.safe_dump(cfg))
    _drop_incoming(ws, schema, seed=2)
    assert retrain.run(config, use_registry=False) == 3
    body = ops_status.read_status("retrain")
    assert body["status"] == ops_status.FAILED and body["detail"].startswith("gate rejected v2")
    assert not (ws / "models/v2").exists()  # a rejected bundle is deleted


def test_invalid_incoming_file_fails_cleanly(workspace):
    ws, config, _ = workspace
    (ws / "incoming" / "broken.csv").write_text("customerID,foo\nX,1\n")
    assert retrain.run(config, use_registry=False) == 1
    assert ops_status.read_status("retrain")["status"] == ops_status.FAILED


def test_teacher_scores_only_new_customers(tmp_path, synthetic_split, schema):
    import json

    from churn.teacher import extend_teacher

    train, _, _ = synthetic_split
    old = train.iloc[:-20]
    teacher = {"teacher": "fake", "note": "oof", "logit": {i: 0.5 for i in old["customerID"]}}
    seen = {}

    def fake_scorer(context, rows, schema):
        seen["context"], seen["rows"] = set(context["customerID"]), set(rows["customerID"])
        return [-1.0] * len(rows)

    path, numbers = extend_teacher(teacher, train, schema, tmp_path / "t.json", fake_scorer)
    new_ids = set(train["customerID"].iloc[-20:])
    assert seen["rows"] == new_ids and not (seen["context"] & new_ids)  # never its own label
    assert numbers["teacher_scored"] == 20
    logit = json.loads(path.read_text())["logit"]
    assert len(logit) == len(train) and all(logit[i] == -1.0 for i in new_ids)
    # nothing new: no file, nothing scored
    assert extend_teacher({"logit": logit}, train, schema, tmp_path / "u.json", fake_scorer) == (
        None,
        {"teacher_scored": 0},
    )
