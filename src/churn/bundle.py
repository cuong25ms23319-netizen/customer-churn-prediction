"""Model bundle: save, load with every contract check, and score."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from churn.config import lib_versions, load_schema
from churn.drift import REFERENCE_FILE, load_reference
from churn.evaluate import apply_platt
from churn.features import CATEGORICAL, FEATURE_VERSION, MODEL_COLUMNS, RAW_COLUMNS, to_model_frame

log = logging.getLogger("churn.bundle")

REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "bundle_format", "version", "model_type", "experiment_id", "feature_version", "input_dim",
        "raw_columns", "model_columns", "feature_names", "feature_groups", "categories", "arch",
        "calibration", "threshold", "threshold_high", "threshold_rule", "threshold_interval",
        "rule_params", "metrics_val", "golden", "lib_versions", "git_sha", "mlflow_run_id",
        "split_id", "seed", "created_at",
    }
)  # fmt: skip
MODEL_TYPES = ("lr", "xgb", "mlp")
GOLDEN_TOL = 1e-5


class BundleError(Exception):
    pass


@dataclass
class Bundle:
    preprocessor: ColumnTransformer
    model: object
    model_type: str
    metadata: dict
    background: np.ndarray
    version: str
    reference: dict | None = None  # drift profile (reference.json); None for older bundles


def model_filename(model_type: str) -> str:
    return "model.pt" if model_type == "mlp" else "model.joblib"


def save_model(out_dir: Path, model, model_type: str) -> None:
    path = Path(out_dir) / model_filename(model_type)
    if model_type == "mlp":
        import torch

        torch.save(model.state_dict(), path)
    else:
        joblib.dump(model, path)


def load_model(model_dir: Path, model_type: str, input_dim: int, arch: dict | None):
    path = Path(model_dir) / model_filename(model_type)
    if model_type != "mlp":
        return joblib.load(path)
    import torch

    from churn.train import build_mlp

    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # pickled modules are refused by weights_only=True
        raise BundleError(f"model.pt is not a plain state_dict: {exc}") from exc
    if not isinstance(state, dict):
        raise BundleError("model.pt is not a state_dict")
    model = build_mlp(input_dim, arch)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise BundleError(f"model.pt does not match arch/input_dim: {exc}") from exc
    model.eval()
    return model


def save_bundle(
    out_dir: Path,
    preprocessor,
    model,
    model_type: str,
    metadata: dict,
    background: np.ndarray,
    reference: dict | None = None,
) -> Path:
    missing = REQUIRED_KEYS - set(metadata)
    if missing:
        raise BundleError(f"metadata is missing keys {sorted(missing)}")
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}-", dir=out_dir.parent))
    try:
        joblib.dump(preprocessor, tmp / "preprocessor.joblib")
        save_model(tmp, model, model_type)
        np.save(tmp / "background.npy", np.asarray(background, dtype=np.float32))
        (tmp / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if reference is not None:
            (tmp / REFERENCE_FILE).write_text(json.dumps(reference, indent=2) + "\n")
        # mkdtemp creates the directory 0700; the serving container runs as another user
        # (uid 1000) and mounts the bundle read-only, so make it readable by everyone.
        for path in [tmp, *tmp.rglob("*")]:
            path.chmod(0o755 if path.is_dir() else 0o644)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        tmp.rename(out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out_dir


def _model_input_dim(model, model_type: str) -> int | None:
    if model_type == "mlp":
        declared = getattr(model, "input_dim", None)  # PLR ensemble: first parameter is not W
        return int(declared or next(model.parameters()).shape[1])
    return int(getattr(model, "n_features_in_", 0)) or None


def load_bundle(model_dir: Path, schema: dict | None = None) -> Bundle:
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise BundleError(f"bundle directory {model_dir} not found")
    meta_path = model_dir / "metadata.json"
    if not meta_path.is_file():
        raise BundleError(f"{meta_path} not found")
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError as exc:
        raise BundleError(f"metadata.json is not valid JSON: {exc}") from exc
    missing = REQUIRED_KEYS - set(meta)
    if missing:
        raise BundleError(f"metadata is missing keys {sorted(missing)}")
    if meta["version"] != model_dir.name:
        raise BundleError(f"metadata version {meta['version']!r} != directory {model_dir.name!r}")
    model_type = meta["model_type"]
    if model_type not in MODEL_TYPES:
        raise BundleError(f"unknown model_type {model_type!r}")
    if meta["feature_version"] != FEATURE_VERSION:
        raise BundleError(f"feature_version {meta['feature_version']} != code {FEATURE_VERSION}")
    if meta["raw_columns"] != RAW_COLUMNS or meta["model_columns"] != MODEL_COLUMNS:
        raise BundleError("raw_columns / model_columns differ from the code")
    schema = schema or load_schema()
    expected_cats = {c: list(schema["categorical"][c]) for c in CATEGORICAL}
    if meta["categories"] != expected_cats:
        raise BundleError("categories differ from configs/schema.yaml")
    for name in ("preprocessor.joblib", model_filename(model_type), "background.npy"):
        if not (model_dir / name).is_file():
            raise BundleError(f"bundle file {name} missing")

    input_dim = meta["input_dim"]
    pre = joblib.load(model_dir / "preprocessor.joblib")
    width = len(pre.get_feature_names_out())
    if width != input_dim or len(meta["feature_names"]) != input_dim:
        raise BundleError(f"input_dim {input_dim} != preprocessor width {width}")
    if len(meta["feature_groups"]) != input_dim:
        raise BundleError("feature_groups length != input_dim")
    model = load_model(model_dir, model_type, input_dim, meta["arch"])
    model_dim = _model_input_dim(model, model_type)
    if model_dim is not None and model_dim != input_dim:
        raise BundleError(f"model input dim {model_dim} != input_dim {input_dim}")
    background = np.load(model_dir / "background.npy", allow_pickle=False)
    if background.ndim != 2 or background.shape[1] != input_dim:
        raise BundleError(f"background shape {background.shape} does not match input_dim")

    current = lib_versions()
    for lib, ver in meta["lib_versions"].items():
        if current.get(lib) and ver and current[lib] != ver:
            log.warning("bundle built with %s %s, running %s", lib, ver, current[lib])

    bundle = Bundle(
        pre,
        model,
        model_type,
        meta,
        background.astype(np.float32),
        meta["version"],
        load_reference(model_dir),
    )
    golden = meta["golden"]
    if len(golden) != 5:
        raise BundleError(f"expected 5 golden rows, found {len(golden)}")
    scores = predict_proba(bundle, pd.DataFrame([g["input"] for g in golden]))
    for g, s in zip(golden, scores, strict=True):
        if abs(float(s) - g["churn_score"]) > GOLDEN_TOL:
            raise BundleError(
                f"golden row deviates: {float(s):.8f} vs {g['churn_score']:.8f} (> {GOLDEN_TOL})"
            )
    return bundle


def encode(preprocessor, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(preprocessor.transform(to_model_frame(df)), dtype=np.float32)


def predict_logit_frame(preprocessor, model, model_type: str, df: pd.DataFrame) -> np.ndarray:
    from churn.train import predict_logit

    return predict_logit(model, encode(preprocessor, df))


def predict_proba(bundle: Bundle, df: pd.DataFrame) -> np.ndarray:
    """17 raw columns -> calibrated churn probability, shape (n,)."""
    return predict_proba_encoded(bundle, encode(bundle.preprocessor, df))


def predict_proba_encoded(bundle: Bundle, X: np.ndarray) -> np.ndarray:
    """Same as predict_proba for rows already encoded (lets /predict encode once)."""
    from churn.train import predict_logit

    cal = bundle.metadata["calibration"]
    return apply_platt(predict_logit(bundle.model, X), cal["a"], cal["b"])


def risk_level(p: float, metadata: dict) -> str:
    if p < metadata["threshold"]:
        return "low"
    if p >= metadata["threshold_high"]:
        return "high"
    return "medium"


def load_candidate(cdir: Path, input_dim: int) -> tuple[dict, object]:
    cand = json.loads((Path(cdir) / "candidate.json").read_text())
    model_type = cand["model_type"]
    model = load_model(cdir, model_type, input_dim, cand["arch"])
    return cand, model
