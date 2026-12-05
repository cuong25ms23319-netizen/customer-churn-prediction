"""scripts/deploy_agent.sh against fake docker and curl, in a scratch copy of the project."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from churn.config import REPO_ROOT

FAKE_DOCKER = """#!/usr/bin/env bash
echo "docker $*" >> "$FAKE_LOG"
args="$*"
if [[ "$args" == *"churn.registry fetch"* ]]; then
  [[ -n "$FAKE_MODEL" ]] || exit 1
  echo "Downloading artifacts..."; echo "$FAKE_MODEL"; exit 0
fi
if [[ "$args" == *" up "* ]]; then
  model=$(sed -n 's/^MODEL_VERSION=//p' .env)
  [[ "$model" == "${FAKE_BROKEN:-none}" ]] && exit 1
  echo "$model" > "$FAKE_SERVED"; exit 0
fi
exit 0
"""
FAKE_CURL = """#!/usr/bin/env bash
printf '{"status":"ready","model_version":"%s"}' "$(cat "$FAKE_SERVED")"
"""


@pytest.fixture()
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "scripts").mkdir(parents=True)
    (root / "docs").mkdir()
    shutil.copy(REPO_ROOT / "scripts/deploy_agent.sh", root / "scripts/deploy_agent.sh")
    (root / "docs/RELEASES.md").write_text("| header |\n")
    (root / ".env").write_text(
        "MODEL_VERSION=v1\nIMAGE_REPO=churn-api\nIMAGE_TAG=local\nGF_SECURITY_ADMIN_PASSWORD=x\n"
    )
    for v, ap in (("v1", 0.668), ("v2", 0.661)):
        (root / "models" / v).mkdir(parents=True)
        meta = {"model_type": "xgb", "metrics_val": {"ap": ap}}
        (root / "models" / v / "metadata.json").write_text(json.dumps(meta))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    served = tmp_path / "served.txt"
    served.write_text("v1")
    desired = tmp_path / "production.env"
    desired.write_text("IMAGE_REPO=churn-api\nIMAGE_TAG=local\nMODEL_ALIAS=champion\n")
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "PYTHON": sys.executable,
        "DESIRED_FILE": str(desired),
        "OPS_STATUS_DIR": str(root / "ops/status"),
        "SMOKE_CMD": "true",
        "FAKE_LOG": str(tmp_path / "docker.log"),
        "FAKE_SERVED": str(served),
        "FAKE_MODEL": "v1",
    }
    return root, env, served


def _run(root, env, **extra):
    return subprocess.run(
        ["bash", "scripts/deploy_agent.sh"],
        cwd=root,
        env=env | extra,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _status(root):
    return json.loads((root / "ops/status/deploy.json").read_text())


def _env(root):
    return dict(line.split("=", 1) for line in (root / ".env").read_text().splitlines())


def test_up_to_date_is_a_noop(project):
    root, env, _ = project
    r = _run(root, env)
    assert r.returncode == 0, r.stderr
    assert _status(root)["status"] == 0
    assert "up --" not in (root.parent / "docker.log").read_text()
    assert (root / "docs/RELEASES.md").read_text() == "| header |\n"


def test_alias_change_deploys_and_logs_release(project):
    root, env, served = project
    r = _run(root, env, FAKE_MODEL="v2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert served.read_text().strip() == "v2"
    assert _env(root)["MODEL_VERSION"] == "v2"
    assert _env(root)["GF_SECURITY_ADMIN_PASSWORD"] == "x"  # other keys untouched
    assert _status(root)["status"] == 1
    assert (
        "| v2 | xgb | 0.661 | deploy-agent | auto-deploy champion |"
        in (root / "docs/RELEASES.md").read_text()
    )
    assert not (root / ".env.prev").exists()


def test_failed_deploy_rolls_back(project):
    root, env, served = project
    r = _run(root, env, FAKE_MODEL="v2", FAKE_BROKEN="v2")
    assert r.returncode == 1
    assert served.read_text().strip() == "v1"
    assert _env(root)["MODEL_VERSION"] == "v1"
    body = _status(root)
    assert body["status"] == -1 and "rolled back to local / v1" in body["detail"]
    assert "auto-rollback" in (root / "docs/RELEASES.md").read_text()


def test_failed_smoke_rolls_back(project):
    root, env, served = project
    r = _run(root, env, FAKE_MODEL="v2", SMOKE_CMD="false")
    assert r.returncode == 1
    assert _env(root)["MODEL_VERSION"] == "v1" and served.read_text().strip() == "v1"


def test_new_image_tag_is_pulled(project):
    root, env, _ = project
    desired = root.parent / "production.env"
    desired.write_text(
        "IMAGE_REPO=ghcr.io/acme/churn-api\nIMAGE_TAG=abc123\nMODEL_ALIAS=champion\n"
    )
    r = _run(root, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pull api" in (root.parent / "docker.log").read_text()
    assert _env(root)["IMAGE_TAG"] == "abc123"


def test_unresolvable_alias_changes_nothing(project):
    root, env, _ = project
    r = _run(root, env, FAKE_MODEL="")
    assert r.returncode == 1
    assert _status(root)["status"] == -1 and _env(root)["MODEL_VERSION"] == "v1"


def test_lock_prevents_overlap(project):
    root, env, _ = project
    (root / ".deploy.lock").mkdir()
    r = _run(root, env, FAKE_MODEL="v2")
    assert r.returncode == 0 and "another deploy is running" in r.stdout
    assert _env(root)["MODEL_VERSION"] == "v1"
