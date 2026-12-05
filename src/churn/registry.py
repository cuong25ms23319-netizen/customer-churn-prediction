"""Model registry on MLflow: every bundle is a version of `churn-model`; aliases pick what to serve.

- `champion`: the version production should serve (the deploy agent follows it).
- `challenger`: the latest version that passed training and the quality gate, awaiting review.

A registered version points at the bundle folder logged as run artifacts (`runs:/<id>/bundle`), so
the bundle format is unchanged; the registry adds versioning, aliases and an audit trail (tags).
`fetch` downloads a version into `models/<bundle_version>/` and refuses it unless `load_bundle`
passes every contract check, golden rows included.

CLI (inside the trainer container: `make register`, `make promote`, `make fetch-model`):
  python -m churn.registry register --version v1 [--alias champion]
  python -m churn.registry promote  --model-version 2 --reason "..." [--alias champion]
  python -m churn.registry fetch    --alias champion [--print-version]
  python -m churn.registry list
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

MODEL_NAME = os.environ.get("REGISTRY_MODEL_NAME", "churn-model")
ALIASES = ("champion", "challenger")
TAG_KEYS = ("bundle_version", "model_type", "experiment_id", "val_ap", "git_sha", "split_id")


class RegistryError(Exception):
    pass


def _client():
    from mlflow import MlflowClient

    return MlflowClient()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ensure_model(client) -> None:
    from mlflow.exceptions import MlflowException

    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException:
        client.create_registered_model(
            MODEL_NAME, description="Churn model bundles (see src/churn/registry.py)"
        )


def _tags_from_metadata(meta: dict) -> dict[str, str]:
    return {
        "bundle_version": meta["version"],
        "model_type": meta["model_type"],
        "experiment_id": meta["experiment_id"],
        "val_ap": f"{meta['metrics_val']['ap']:.4f}",
        "git_sha": str(meta.get("git_sha") or ""),
        "split_id": str(meta.get("split_id") or ""),
    }


def find_by_bundle(client, bundle_version: str):
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if mv.tags.get("bundle_version") == bundle_version:
            return mv
    return None


def _run_has_bundle(client, run_id: str, bundle_dir: Path) -> bool:
    """True when the run's logged bundle has exactly the local bundle's files."""
    try:
        logged = {Path(a.path).name for a in client.list_artifacts(run_id, "bundle")}
    except Exception:  # run deleted or artifacts unreachable
        return False
    local = {p.name for p in Path(bundle_dir).iterdir()}
    return logged == local


def register(bundle_dir: Path, run_id: str | None = None, client=None):
    """Register a bundle as a new version (idempotent per bundle_version). Returns the version."""
    import mlflow

    client = client or _client()
    bundle_dir = Path(bundle_dir)
    meta = json.loads((bundle_dir / "metadata.json").read_text())
    _ensure_model(client)
    existing = find_by_bundle(client, meta["version"])
    if existing is not None:
        return existing
    tags = _tags_from_metadata(meta) | {"registered_at": _now()}
    if run_id is not None and not _run_has_bundle(client, run_id, bundle_dir):
        # logged before a file was added (e.g. reference.json backfilled): keep the training run
        # as provenance, register the bundle as it is now
        tags["training_run_id"] = run_id
        run_id = None
    if run_id is None:  # bundle trained without MLflow: log it under a registration run
        mlflow.set_experiment("churn")
        with mlflow.start_run(run_name=f"register-{meta['version']}") as run:
            mlflow.log_artifacts(str(bundle_dir), artifact_path="bundle")
            run_id = run.info.run_id
    mv = client.create_model_version(
        MODEL_NAME,
        source=f"runs:/{run_id}/bundle",
        run_id=run_id,
        tags=tags,
        description=f"{meta['experiment_id']} {meta['model_type']} bundle {meta['version']}",
    )
    return mv


def set_alias(alias: str, version: str, reason: str = "", client=None) -> None:
    if alias not in ALIASES:
        raise RegistryError(f"alias must be one of {ALIASES}")
    client = client or _client()
    mv = client.get_model_version(MODEL_NAME, str(version))
    client.set_registered_model_alias(MODEL_NAME, alias, mv.version)
    stamp = f"{_now()} by {getpass.getuser()}: {reason or 'no reason given'}"
    client.set_model_version_tag(MODEL_NAME, mv.version, f"{alias}_since", stamp)


def resolve(alias: str, client=None):
    from mlflow.exceptions import MlflowException

    client = client or _client()
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException as exc:
        raise RegistryError(f"no version has alias {alias!r}") from exc


def fetch(mv, models_root: Path) -> Path:
    """Download a registered version into models/<bundle_version>/, verified by load_bundle."""
    import mlflow

    from churn.bundle import BundleError, load_bundle

    models_root = Path(models_root)
    bundle_version = mv.tags.get("bundle_version")
    if not bundle_version:
        raise RegistryError(f"version {mv.version} has no bundle_version tag")
    target = models_root / bundle_version
    if target.is_dir():
        load_bundle(target)  # already here: still verify before anyone serves it
        return target
    models_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{bundle_version}-fetch-", dir=models_root))
    try:
        src = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{MODEL_NAME}/{mv.version}", dst_path=str(tmp / "dl")
        )
        staged = tmp / bundle_version
        shutil.move(src, staged)
        try:
            load_bundle(staged)
        except BundleError as exc:
            raise RegistryError(f"version {mv.version} failed bundle checks: {exc}") from exc
        for path in [staged, *staged.rglob("*")]:
            path.chmod(0o755 if path.is_dir() else 0o644)
        staged.rename(target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return target


def describe(client=None) -> list[dict]:
    client = client or _client()
    model = client.get_registered_model(MODEL_NAME)
    by_version: dict[str, list[str]] = {}
    for alias, version in (model.aliases or {}).items():
        by_version.setdefault(str(version), []).append(alias)
    rows = []
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        rows.append(
            {
                "version": int(mv.version),
                "bundle_version": mv.tags.get("bundle_version", ""),
                "model_type": mv.tags.get("model_type", ""),
                "val_ap": mv.tags.get("val_ap", ""),
                "aliases": ",".join(sorted(by_version.get(str(mv.version), []))),
            }
        )
    return sorted(rows, key=lambda r: r["version"])


# --------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MLflow model registry for churn bundles")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="register models/<version> as a new model version")
    r.add_argument("--version", required=True, help="bundle version, e.g. v1")
    r.add_argument("--alias", choices=ALIASES)
    p = sub.add_parser("promote", help="point an alias at a registered version")
    p.add_argument("--model-version", required=True, help="registry version number")
    p.add_argument("--alias", default="champion", choices=ALIASES)
    p.add_argument("--reason", default="")
    f = sub.add_parser("fetch", help="download the version behind an alias into models/")
    f.add_argument("--alias", default="champion", choices=ALIASES)
    f.add_argument("--print-version", action="store_true", help="print only the bundle version")
    sub.add_parser("list", help="list registered versions and aliases")
    args = parser.parse_args(argv)

    models_root = Path(os.environ.get("MODELS_ROOT", "models"))
    try:
        if args.cmd == "register":
            bundle_dir = models_root / args.version
            meta = json.loads((bundle_dir / "metadata.json").read_text())
            mv = register(bundle_dir, meta.get("mlflow_run_id"))
            if args.alias:
                set_alias(args.alias, mv.version, f"registered {args.version}")
            print(f"{MODEL_NAME} version {mv.version} = bundle {args.version}")
        elif args.cmd == "promote":
            set_alias(args.alias, args.model_version, args.reason)
            print(f"{MODEL_NAME}@{args.alias} -> version {args.model_version}")
        elif args.cmd == "fetch":
            mv = resolve(args.alias)
            path = fetch(mv, models_root)
            if args.print_version:
                print(path.name)
            else:
                print(f"{MODEL_NAME}@{args.alias} = version {mv.version} -> {path} (verified)")
        else:
            print("| version | bundle | type | val AP | aliases |\n| --- | --- | --- | --- | --- |")
            for row in describe():
                print(
                    f"| {row['version']} | {row['bundle_version']} | {row['model_type']} | "
                    f"{row['val_ap']} | {row['aliases']} |"
                )
    except (RegistryError, FileNotFoundError) as exc:
        print(f"registry: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
