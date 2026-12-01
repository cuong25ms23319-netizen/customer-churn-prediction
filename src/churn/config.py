"""Locate and load configuration files. No business logic."""

from __future__ import annotations

import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_schema(path: Path | None = None) -> dict:
    if path is None:
        env = os.environ.get("CHURN_SCHEMA_PATH")
        path = Path(env) if env else REPO_ROOT / "configs/schema.yaml"
    return load_config(path)


def load_config(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def git_sha() -> str:
    env = os.environ.get("GIT_SHA")
    if env:
        return env
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip() or "local"
    except (OSError, subprocess.SubprocessError):
        return "local"


def lib_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scikit-learn", "xgboost", "torch", "shap"):
        dist = name
        try:
            versions[name] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            try:
                versions[name] = metadata.version(f"{dist}-cpu")
            except metadata.PackageNotFoundError:
                versions[name] = ""
    return versions
