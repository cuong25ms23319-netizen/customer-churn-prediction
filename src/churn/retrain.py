"""Retraining job: new data in, a gated challenger out. Never promotes on its own.

1. Collect `data/incoming/*.csv` (same columns as the IBM file). Nothing new, or the same files as
   last time (SHA-256 fingerprint), means a no-op: the public dataset is a fixed snapshot, so
   retraining on unchanged data would only reproduce the same model.
2. Merge with the base data. The test split stays locked: incoming customers never enter it, and
   rows for customers already in the test split are dropped. New customers go to train or
   validation by a hash of their customerID (deterministic); known customers are updated in place.
3. Train the next version (`v<N+1>`): E07 only (`retrain.model`, default `kd`). The TabICL
   teacher first scores the new training customers (`churn.teacher.extend_teacher`), using the
   customers it already scored as context, so every student row has a soft label.
4. Quality gate against the current champion, both scored on the same new validation set:
   AP >= champion AP - `ap_margin`; SeniorCitizen FPR gap no worse than champion + `max_fpr_gap_
   increase`; golden rows pass (`load_bundle`). A rejected bundle is deleted.
5. Passed: log to MLflow, register, alias `challenger`. A person promotes it (`make promote`).

Every run writes ops/status/retrain.json (alert RetrainFailed, Grafana "Last retrain").

CLI: python -m churn.retrain run [--force]      one run (`make retrain`)
     python -m churn.retrain schedule           loop for the `retrainer` service
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from churn import evaluate as ev
from churn import ops_status

log = logging.getLogger("churn.retrain")
DEFAULTS = {
    "incoming_dir": "data/incoming",
    "val_share": 0.15,
    "ap_margin": 0.01,
    "max_fpr_gap_increase": 0.05,
    # E07 only: the TabICL teacher scores the new training customers, the students learn them.
    "model": "kd",
    "teacher_out": "splits/teacher_tabicl_retrain.json",
}
VERSION_RE = re.compile(r"^v(\d+)$")


class GateRejected(Exception):
    pass


@dataclass
class GateResult:
    ok: bool
    reasons: list[str]
    ap_new: float
    ap_champion: float | None
    fpr_gap_new: float
    fpr_gap_champion: float | None


def settings(cfg: dict) -> dict:
    return DEFAULTS | (cfg.get("retrain") or {})


def incoming_files(incoming_dir: Path) -> list[Path]:
    return sorted(Path(incoming_dir).glob("*.csv"))


def fingerprint(files: list[Path]) -> str:
    from churn.data import sha256_file

    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(sha256_file(f).encode())
    return h.hexdigest()


def goes_to_val(customer_id: str, val_share: float) -> bool:
    digest = hashlib.sha256(str(customer_id).encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < val_share


def merge(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_ids: set[str],
    new: pd.DataFrame,
    val_share: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    new = new.drop_duplicates("customerID", keep="last")
    ids = new["customerID"].astype(str)
    in_test = ids.isin(test_ids)
    new = new[~in_test]
    ids = ids[~in_test]
    known_train = ids.isin(set(train_df["customerID"].astype(str)))
    known_val = ids.isin(set(val_df["customerID"].astype(str)))
    fresh = ~(known_train | known_val)
    to_val = fresh & ids.map(lambda i: goes_to_val(i, val_share))
    to_train = fresh & ~to_val

    def update(base: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
        keep = ~base["customerID"].astype(str).isin(set(rows["customerID"].astype(str)))
        return pd.concat([base[keep], rows], ignore_index=True)

    train_out = update(train_df, new[known_train | to_train])
    val_out = update(val_df, new[known_val | to_val])
    counts = {
        "dropped_test": int(in_test.sum()),
        "updated": int((known_train | known_val).sum()),
        "new_train": int(to_train.sum()),
        "new_val": int(to_val.sum()),
    }
    return train_out, val_out, counts


def next_version(models_root: Path, registered: list[str] = ()) -> str:
    nums = [0]
    for name in [p.name for p in Path(models_root).iterdir() if p.is_dir()] + list(registered):
        m = VERSION_RE.match(name)
        if m:
            nums.append(int(m.group(1)))
    return f"v{max(nums) + 1}"


def _senior_fpr_gap(bundle, val_df) -> float:
    from churn.bundle import predict_proba

    p = predict_proba(bundle, val_df)
    table = ev.fairness_gaps(
        val_df["y"].to_numpy(),
        p,
        val_df[["SeniorCitizen"]],
        bundle.metadata["threshold"],
        n_boot=0,
    )
    row = table[(table["attribute"] == "SeniorCitizen") & (table["metric"] == "fpr")]
    return float(abs(row["gap"].iloc[0]))


def quality_gate(new_bundle, champion, val_df: pd.DataFrame, s: dict) -> GateResult:
    from churn.bundle import predict_proba

    y = val_df["y"].to_numpy()
    ap_new = ev._ap(y, predict_proba(new_bundle, val_df))
    gap_new = _senior_fpr_gap(new_bundle, val_df)
    if champion is None:
        return GateResult(True, [], ap_new, None, gap_new, None)
    ap_champ = ev._ap(y, predict_proba(champion, val_df))
    gap_champ = _senior_fpr_gap(champion, val_df)
    reasons = []
    if ap_new < ap_champ - s["ap_margin"]:
        reasons.append(f"AP {ap_new:.3f} < champion {ap_champ:.3f} - {s['ap_margin']}")
    if gap_new > gap_champ + s["max_fpr_gap_increase"]:
        reasons.append(
            f"senior FPR gap {gap_new:.3f} > champion {gap_champ:.3f} + {s['max_fpr_gap_increase']}"
        )
    return GateResult(not reasons, reasons, ap_new, ap_champ, gap_new, gap_champ)


def _champion_bundle(models_root: Path, use_registry: bool):
    from churn.bundle import load_bundle

    if not use_registry:
        name = os.environ.get("CHAMPION_VERSION")
        return load_bundle(models_root / name) if name else None
    from churn import registry

    try:
        mv = registry.resolve("champion")
    except registry.RegistryError:
        log.warning("no champion in the registry: gating on the training gate only")
        return None
    return load_bundle(registry.fetch(mv, models_root))


def _registered_versions(use_registry: bool) -> list[str]:
    if not use_registry:
        return []
    from churn import registry

    try:
        return [r["bundle_version"] for r in registry.describe()]
    except Exception:  # no registered model yet
        return []


def run(config: Path, force: bool = False, use_registry: bool | None = None) -> int:
    from churn.bundle import load_bundle
    from churn.config import load_config, load_schema
    from churn.data import DataValidationError, clean, load_raw, load_split, validate
    from churn.train import train_and_package

    if use_registry is None:
        use_registry = bool(os.environ.get("MLFLOW_TRACKING_URI"))
    cfg = load_config(Path(config))
    s = settings(cfg)
    schema = load_schema()
    models_root = Path(os.environ.get("MODELS_ROOT", "models"))
    files = incoming_files(Path(s["incoming_dir"]))
    last = ops_status.read_status("retrain") or {}
    if not files and not force:
        ops_status.write_status("retrain", ops_status.NOOP, "no new data in incoming folder")
        print("no new data")
        return 0
    fp = fingerprint(files)
    if fp == last.get("fingerprint") and not force:
        ops_status.write_status(
            "retrain", ops_status.NOOP, "no new data since last run", {"fingerprint": fp}
        )
        print("no new data since last run")
        return 0

    version = None
    numbers: dict = {"fingerprint": fp}
    try:
        base = clean(load_raw(Path(cfg["data"]["csv"])))
        train_df, val_df, test_df = load_split(base, Path(cfg["split"]["path"]))
        new_parts = []
        for f in files:
            raw = load_raw(f)
            # schema, types and ranges; not strict: the row-count checks are for the IBM file
            validate(raw, schema, strict=False)
            new_parts.append(clean(raw))
        counts = {"dropped_test": 0, "updated": 0, "new_train": 0, "new_val": 0}
        if new_parts:
            train_df, val_df, counts = merge(
                train_df,
                val_df,
                set(test_df["customerID"].astype(str)),
                pd.concat(new_parts, ignore_index=True),
                s["val_share"],
            )
        log.info("data: %s; train %d, val %d", counts, len(train_df), len(val_df))
        if s["model"] == "kd":
            cfg, teacher_numbers = _teacher_for_new_customers(train_df, cfg, schema, s)
            numbers |= teacher_numbers
        version = next_version(models_root, _registered_versions(use_registry))
        out = train_and_package(train_df, val_df, cfg, schema, version, models_root, s["model"])
        new_bundle = load_bundle(out.path, schema)  # contract + golden rows
        champion = _champion_bundle(models_root, use_registry)
        gate = quality_gate(new_bundle, champion, val_df, s)
        numbers |= {
            "version": version,
            "data": counts,
            "ap_new": round(gate.ap_new, 4),
            "ap_champion": None if gate.ap_champion is None else round(gate.ap_champion, 4),
            "fpr_gap_new": round(gate.fpr_gap_new, 4),
            "fpr_gap_champion": (
                None if gate.fpr_gap_champion is None else round(gate.fpr_gap_champion, 4)
            ),
        }
        if not gate.ok:
            shutil.rmtree(out.path, ignore_errors=True)
            raise GateRejected("; ".join(gate.reasons))
        detail = f"{version} ready for review (AP {gate.ap_new:.3f}"
        detail += ")" if gate.ap_champion is None else f" vs champion {gate.ap_champion:.3f})"
        if use_registry:
            mv_version = _log_and_register(out, cfg, s["model"])
            numbers["registry_version"] = mv_version
            detail = f"{version} = registry v{mv_version}, challenger" + detail[len(version) :]
        ops_status.write_status("retrain", ops_status.OK, detail, numbers)
        print(detail)
        return 0
    except GateRejected as exc:
        ops_status.write_status(
            "retrain", ops_status.FAILED, f"gate rejected {version}: {exc}", numbers
        )
        print(f"rejected {version}: {exc}", file=sys.stderr)
        return 3
    except (DataValidationError, ev.GateError, KeyError, ValueError, OSError, ImportError) as exc:
        if version and (models_root / version).exists():
            shutil.rmtree(models_root / version, ignore_errors=True)
        ops_status.write_status(
            "retrain", ops_status.FAILED, f"{type(exc).__name__}: {exc}", {"fingerprint": fp}
        )
        print(f"retrain failed: {exc}", file=sys.stderr)
        return 1


def _teacher_for_new_customers(train_df, cfg: dict, schema: dict, s: dict) -> tuple[dict, dict]:
    """Extend the teacher file with the new training customers; point E07 at the result."""
    from churn.config import REPO_ROOT
    from churn.teacher import extend_teacher
    from churn.train import TeacherError, load_teacher

    teacher = load_teacher(cfg)
    if teacher is None:
        raise TeacherError("no teacher file: run scripts/distill_teacher.py (see its docstring)")
    out_path = Path(s["teacher_out"])
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    path, numbers = extend_teacher(teacher, train_df, schema, out_path)
    if path is not None:
        cfg = cfg | {"kd": cfg["kd"] | {"teacher_path": str(path)}}
    return cfg, numbers


def _log_and_register(out, cfg: dict, model: str) -> str:
    import mlflow

    from churn import registry
    from churn.train import _log_mlflow

    run_id = _log_mlflow(out, cfg, model)
    meta_path = out.path / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["mlflow_run_id"] = run_id
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifacts(str(out.path), artifact_path="bundle")
    mv = registry.register(out.path, run_id)
    registry.set_alias("challenger", mv.version, f"retrain {out.path.name}")
    return str(mv.version)


def next_run(now: datetime, weekday: int, hour: int) -> datetime:
    """Next weekly slot (UTC) strictly after now."""
    base = now.replace(hour=hour, minute=0, second=0, microsecond=0)
    candidate = base + timedelta(days=(weekday - now.weekday()) % 7)
    if candidate <= now:
        candidate += timedelta(days=7)
    return candidate


def schedule(config: Path) -> None:  # pragma: no cover - runs forever
    interval = int(os.environ.get("RETRAIN_INTERVAL_SECONDS", "0"))
    weekday = int(os.environ.get("RETRAIN_WEEKDAY", "0"))  # Monday
    hour = int(os.environ.get("RETRAIN_HOUR_UTC", "2"))
    while True:
        now = datetime.now(UTC)
        due = now + timedelta(seconds=interval) if interval else next_run(now, weekday, hour)
        print(f"next retrain check at {due:%Y-%m-%d %H:%M} UTC", flush=True)
        time.sleep(max(1.0, (due - now).total_seconds()))
        try:
            run(config)
        except Exception as exc:  # keep the scheduler alive; the status file records it
            ops_status.write_status("retrain", ops_status.FAILED, f"{type(exc).__name__}: {exc}")
            print(f"retrain crashed: {exc}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrain on new data and register a challenger")
    parser.add_argument("cmd", choices=["run", "schedule"])
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--force", action="store_true", help="train even without new data")
    args = parser.parse_args(argv)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(message)s")
    if args.cmd == "schedule":
        schedule(Path(args.config))
        return 0
    return run(Path(args.config), force=args.force)


if __name__ == "__main__":
    sys.exit(main())
