import pytest
from prometheus_client import CollectorRegistry, generate_latest

from churn import ops_status


@pytest.fixture()
def status_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("OPS_STATUS_DIR", str(tmp_path))
    return tmp_path


def test_write_and_read(status_dir):
    ops_status.write_status("retrain", ops_status.OK, "v3   registered\nas challenger", {"x": 1})
    body = ops_status.read_status("retrain")
    assert body["status"] == 1 and body["x"] == 1
    assert body["detail"] == "v3 registered as challenger"  # one line for the alert label
    assert ops_status.read_status("deploy") is None
    with pytest.raises(ValueError):
        ops_status.write_status("other", 1, "")
    with pytest.raises(ValueError):
        ops_status.write_status("deploy", 2, "")


def test_collector_exports_both_tasks(status_dir):
    ops_status.write_status("retrain", ops_status.FAILED, "gate rejected v3: AP low")
    ops_status.write_status("deploy", ops_status.NOOP, "up to date")
    reg = CollectorRegistry()
    reg.register(ops_status.StatusCollector(status_dir))
    text = generate_latest(reg).decode()
    assert 'churn_ops_last_status{detail="gate rejected v3: AP low",task="retrain"} -1.0' in text
    assert 'churn_ops_last_status{detail="up to date",task="deploy"} 0.0' in text
    assert "churn_ops_last_run_timestamp_seconds{task=" in text


def test_cli_write(status_dir, capsys):
    assert ops_status.main(["write", "--task", "deploy", "--status", "-1", "--detail", "x"]) == 0
    assert ops_status.read_status("deploy")["status"] == -1
