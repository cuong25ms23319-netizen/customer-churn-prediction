"""Data and prediction drift: a binned reference profile stored in the bundle, and PSI.

At training time `build_reference` summarises the training inputs (deciles for the numeric fields,
category shares for the categorical ones) and the validation scores into `reference.json`. Only
aggregate shares are stored, never a customer row. At serving time the API counts every request
into the same bins (`bin_of`), and Prometheus compares the live shares with the reference
(Population Stability Index, see monitoring/prometheus/alerts.yml). `psi` here is the same formula
in Python, used by tests and by `python -m churn.drift report`.

Without ground-truth labels after serving, this detects input and score drift, not accuracy loss.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from churn.features import CATEGORICAL, NUMERIC_RAW

REFERENCE_FILE = "reference.json"
SCORE_FEATURE = "_score"  # the model's own output, profiled like an input field
SCORE_EDGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # same buckets as churn_score
N_QUANTILE_BINS = 10
EPS = 1e-4  # floor for empty bins, as in the Prometheus rule
PSI_WATCH = 0.1
PSI_ALERT = 0.2


def _edges(values: np.ndarray) -> list[float]:
    qs = np.quantile(values, np.linspace(0, 1, N_QUANTILE_BINS + 1)[1:-1])
    return [float(x) for x in np.unique(np.round(qs, 4))]


def _bin_labels(n_edges: int) -> list[str]:
    return [f"b{i:02d}" for i in range(n_edges + 1)]


def _numeric_bin(value: float, edges: list[float]) -> str:
    # right-closed bins: b00 = (-inf, e0], b01 = (e0, e1], ..., last = (e_k, inf)
    i = 0
    while i < len(edges) and value > edges[i]:
        i += 1
    return f"b{i:02d}"


def _shares(labels: list[str], all_labels: list[str]) -> dict[str, float]:
    s = pd.Series(labels).value_counts(normalize=True)
    return {b: float(s.get(b, 0.0)) for b in all_labels}


def build_reference(train_df: pd.DataFrame, val_scores: np.ndarray, schema: dict) -> dict:
    features: dict[str, dict] = {}
    for col in NUMERIC_RAW:
        edges = _edges(train_df[col].to_numpy(dtype=float))
        labels = _bin_labels(len(edges))
        binned = [_numeric_bin(float(v), edges) for v in train_df[col]]
        features[col] = {"kind": "numeric", "edges": edges, "shares": _shares(binned, labels)}
    for col in CATEGORICAL:
        values = [str(v) for v in schema["categorical"][col]]
        features[col] = {
            "kind": "categorical",
            "shares": _shares([str(v) for v in train_df[col]], values),
        }
    labels = _bin_labels(len(SCORE_EDGES))
    binned = [_numeric_bin(float(s), SCORE_EDGES) for s in np.asarray(val_scores)]
    features[SCORE_FEATURE] = {
        "kind": "numeric",
        "edges": list(SCORE_EDGES),
        "shares": _shares(binned, labels),
    }
    return {
        "format": 1,
        "n_train": int(len(train_df)),
        "n_val_scores": int(len(val_scores)),
        "features": features,
    }


def bin_of(feature: str, value, reference: dict) -> str:
    spec = reference["features"][feature]
    if spec["kind"] == "numeric":
        return _numeric_bin(float(value), spec["edges"])
    return str(value)


def bin_row(row: dict, score: float, reference: dict) -> dict[str, str]:
    """All feature bins of one request, plus the score bin."""
    out = {f: bin_of(f, row[f], reference) for f in reference["features"] if f != SCORE_FEATURE}
    out[SCORE_FEATURE] = bin_of(SCORE_FEATURE, score, reference)
    return out


def psi(actual: dict[str, float], expected: dict[str, float]) -> float:
    """Population Stability Index of two share dicts over the same bins (missing = 0)."""
    total = 0.0
    for b in set(actual) | set(expected):
        p = max(actual.get(b, 0.0), EPS)
        q = max(expected.get(b, 0.0), EPS)
        total += (p - q) * math.log(p / q)
    return total


def psi_frame(df: pd.DataFrame, scores: np.ndarray, reference: dict) -> dict[str, float]:
    """PSI per feature of a batch of rows (with their scores) against the reference."""
    out = {}
    for feature, spec in reference["features"].items():
        if feature == SCORE_FEATURE:
            labels = [bin_of(feature, s, reference) for s in np.asarray(scores)]
        else:
            labels = [bin_of(feature, v, reference) for v in df[feature]]
        out[feature] = psi(_shares(labels, list(spec["shares"])), spec["shares"])
    return out


def status(value: float) -> str:
    if value >= PSI_ALERT:
        return "drift"
    if value >= PSI_WATCH:
        return "watch"
    return "stable"


def load_reference(bundle_dir: Path) -> dict | None:
    path = Path(bundle_dir) / REFERENCE_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- cli


def _backfill(version: str, config: Path, models_root: Path) -> int:
    """Write reference.json into an existing bundle (built before drift existed)."""
    from churn.bundle import load_bundle, predict_proba
    from churn.config import load_config, load_schema
    from churn.data import clean, load_raw, load_split

    cfg = load_config(config)
    schema = load_schema()
    bundle_dir = models_root / version
    bundle = load_bundle(bundle_dir, schema)
    df = clean(load_raw(Path(cfg["data"]["csv"])))
    train_df, val_df, _ = load_split(df, Path(cfg["split"]["path"]))
    ref = build_reference(train_df, predict_proba(bundle, val_df), schema)
    path = bundle_dir / REFERENCE_FILE
    path.write_text(json.dumps(ref, indent=2) + "\n")
    path.chmod(0o644)
    print(f"wrote {path}")
    return 0


def _report(version: str, csv_path: Path, models_root: Path) -> int:
    """PSI of a CSV batch against a bundle's reference, as a table."""
    from churn.bundle import load_bundle, predict_proba
    from churn.data import clean, load_raw

    bundle = load_bundle(models_root / version)
    ref = load_reference(models_root / version)
    if ref is None:
        print(f"{version} has no {REFERENCE_FILE}", file=sys.stderr)
        return 1
    df = clean(load_raw(csv_path))
    values = psi_frame(df, predict_proba(bundle, df), ref)
    print("| feature | PSI | status |\n| --- | --- | --- |")
    for feature, value in sorted(values.items(), key=lambda kv: -kv[1]):
        print(f"| {feature} | {value:.4f} | {status(value)} |")
    return 0


def main(argv: list[str] | None = None) -> int:
    import os

    parser = argparse.ArgumentParser(description="Drift reference and PSI report")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill", help="add reference.json to an existing bundle")
    b.add_argument("--version", required=True)
    b.add_argument("--config", default="configs/train.yaml")
    r = sub.add_parser("report", help="PSI of a CSV against a bundle's reference")
    r.add_argument("--version", required=True)
    r.add_argument("--csv", required=True)
    args = parser.parse_args(argv)
    models_root = Path(os.environ.get("MODELS_ROOT", "models"))
    if args.cmd == "backfill":
        return _backfill(args.version, Path(args.config), models_root)
    return _report(args.version, Path(args.csv), models_root)


if __name__ == "__main__":
    sys.exit(main())
