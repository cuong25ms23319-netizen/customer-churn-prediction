import json
import subprocess
import sys

import yaml

from churn.config import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts/download_data.py"


def _run(env, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env
    )


def test_first_run_records_then_verifies_then_refuses(schema, synthetic_df, tmp_path):
    import os

    src = tmp_path / "src.csv"
    synthetic_df.to_csv(src, index=False)
    blank = int((synthetic_df["TotalCharges"].str.strip() == "").sum())
    schema_copy = dict(schema)
    schema_copy["data"] = dict(schema["data"]) | {
        "expected": {"n_rows": 300, "n_churn": 81, "n_blank_total_charges": blank}
    }
    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(yaml.safe_dump(schema_copy))
    env = os.environ | {"CHURN_SCHEMA_PATH": str(schema_path)}
    out, manifest = tmp_path / "raw/telco.csv", tmp_path / "manifest.json"
    common = ["--out", str(out), "--manifest", str(manifest)]

    first = _run(env, "--local", str(src), *common)
    assert first.returncode == 0, first.stderr
    recorded = json.loads(manifest.read_text())
    assert recorded["n_rows"] == 300 and len(recorded["sha256"]) == 64
    assert out.read_bytes() == src.read_bytes()

    second = _run(env, "--local", str(src), *common)
    assert second.returncode == 0, second.stderr
    assert "verified" in second.stdout
    assert json.loads(manifest.read_text()) == recorded

    modified = tmp_path / "modified.csv"
    modified.write_bytes(src.read_bytes() + b"\n")
    before_csv, before_manifest = out.read_bytes(), manifest.read_bytes()
    third = _run(env, "--local", str(modified), *common)
    assert third.returncode == 2
    assert out.read_bytes() == before_csv
    assert manifest.read_bytes() == before_manifest


def test_validation_failure_exits_3(synthetic_df, tmp_path):
    src = tmp_path / "src.csv"
    synthetic_df.to_csv(src, index=False)  # strict counts differ from the real file
    out, manifest = tmp_path / "raw/telco.csv", tmp_path / "manifest.json"
    res = _run(None, "--local", str(src), "--out", str(out), "--manifest", str(manifest))
    assert res.returncode == 3
    assert "check7" in res.stderr
    assert not out.exists() and not manifest.exists()
