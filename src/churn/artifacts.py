"""Full MLflow artifact set for a model bundle.

The training run already logs the bundle itself. This module adds what a reviewer needs to judge
the model without opening the repo: data lineage, config, validation plots, SHAP, fairness, the
experiment comparison and a model card. Everything is laid out under one folder per topic:

    data/            manifest.json (source URL, sha256, row counts), split, schema
    config/          train.yaml, library versions
    evaluation/      metrics_val.json, experiments.csv, PR curve, calibration, confusion matrix,
                     threshold sweep (all on the validation split)
    explainability/  SHAP figures and report
    fairness/        fairness_val.md, SHAP senior gap
    analysis/        feature ablation, profit curve, MLP learning curve
    test_once/       the locked test results, copied as they are (never recomputed here)
    model_card.md

Files under reports/ are only taken when reports/metrics_val.json names the same bundle version,
so a later retrain never gets another model's reports attached to it.

Usage:
    python -m churn.artifacts stage  --version v1 --out /tmp/v1-artifacts
    python -m churn.artifacts log    --version v1             # into the run the registry points to
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from churn.config import REPO_ROOT

REPORT_FILES = {
    "evaluation": ["metrics_val.json", "experiments.csv"],
    "explainability": [
        "shap_report.md",
        "figures/shap_global.png",
        "figures/shap_summary.png",
        "figures/shap_dependence.png",
    ],
    "fairness": ["fairness_val.md", "figures/shap_senior_gap.png"],
    "analysis": [
        "feature_ablation.md",
        "profit_curve.md",
        "figures/profit_curve.png",
        "figures/mlp_learning_curve.png",
        "experiments_research.csv",
    ],
    "test_once": ["test_metrics.json", "fairness_test.md"],
}


def reports_match(reports_dir: Path, version: str) -> bool:
    """True when reports/ was written for this bundle version."""
    path = Path(reports_dir) / "metrics_val.json"
    if not path.exists():
        return False
    return json.loads(path.read_text()).get("version") == version


def _copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def evaluation_plots(y: np.ndarray, p: np.ndarray, meta: dict, out_dir: Path) -> list[Path]:
    """PR curve, reliability diagram, confusion matrix and threshold sweep on one split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

    out_dir.mkdir(parents=True, exist_ok=True)
    t, t_high = meta["threshold"], meta["threshold_high"]
    written = []

    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, label=f"AP = {average_precision_score(y, p):.3f}")
    ax.axhline(y.mean(), color="grey", ls="--", label=f"base rate {y.mean():.3f}")
    pred = p >= t
    ax.scatter([pred[y == 1].mean()], [y[pred].mean()], color="red", zorder=3, label=f"t = {t:.3f}")
    ax.set(xlabel="recall", ylabel="precision", title="Precision-recall (validation)")
    ax.legend()
    fig.tight_layout()
    written.append(out_dir / "pr_curve.png")
    fig.savefig(written[-1], dpi=120)
    plt.close(fig)

    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="grey", ls="--", label="perfect")
    ax.plot(mean_pred, frac_pos, marker="o", label="Platt-calibrated")
    ax.set(xlabel="mean predicted", ylabel="observed churn rate", title="Calibration (validation)")
    ax.legend()
    fig.tight_layout()
    written.append(out_dir / "calibration.png")
    fig.savefig(written[-1], dpi=120)
    plt.close(fig)

    cm = confusion_matrix(y, pred.astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="black", fontsize=13)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["stay", "churn"],
        yticklabels=["stay", "churn"],
        xlabel="predicted",
        ylabel="actual",
        title=f"Confusion matrix at t = {t:.3f}",
    )
    fig.tight_layout()
    written.append(out_dir / "confusion_matrix.png")
    fig.savefig(written[-1], dpi=120)
    plt.close(fig)

    grid = np.linspace(0.05, 0.95, 91)
    rows = []
    for g in grid:
        pr = p >= g
        tp = int((pr & (y == 1)).sum())
        precision = tp / pr.sum() if pr.sum() else np.nan
        recall = tp / (y == 1).sum()
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
        rows.append((precision, recall, f1))
    arr = np.array(rows, dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for k, name in enumerate(["precision", "recall", "F1"]):
        ax.plot(grid, arr[:, k], label=name)
    ax.axvline(t, color="red", ls="--", label=f"threshold {t:.3f}")
    ax.axvline(t_high, color="darkred", ls=":", label=f"high risk {t_high:.3f}")
    ax.set(xlabel="threshold", ylim=(0, 1.02), title="Threshold sweep (validation)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    written.append(out_dir / "threshold_sweep.png")
    fig.savefig(written[-1], dpi=120)
    plt.close(fig)
    return written


def model_card(meta: dict, manifest: dict | None, test: dict | None) -> str:
    m = meta["metrics_val"]

    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    lines = [
        f"# Model card: churn-model {meta['version']}",
        "",
        "## What it does",
        "Scores how likely a telecom customer is to cancel, so the retention team can call the",
        "riskiest customers first. Output: calibrated probability, risk level (low / medium /",
        "high), the top reasons (SHAP) and a suggested retention action.",
        "",
        "## Model",
        f"- Experiment {meta['experiment_id']}, type `{meta['model_type']}`, "
        f"feature version {meta.get('feature_version', 'n/a')}",
        f"- Calibration: Platt (a = {meta['calibration']['a']:.4f}, "
        f"b = {meta['calibration']['b']:.4f}), fitted on validation",
        f"- Threshold {meta['threshold']:.4f} ({meta['threshold_rule']}), "
        f"high risk from {meta['threshold_high']:.4f}",
        f"- git {meta.get('git_sha', 'n/a')}, split `{meta.get('split_id', 'n/a')}`, "
        f"seed {meta.get('seed', 'n/a')}, created {meta.get('created_at', 'n/a')}",
        "",
        "## Data",
    ]
    if manifest:
        lines += [
            f"- Source: {manifest['url']}",
            f"- sha256 `{manifest['sha256']}`",
            f"- {manifest['n_rows']} rows, churn rate {manifest['churn_rate']:.3f}",
        ]
    lines += [
        "- IBM Telco snapshot: one row per customer, no time axis. The split is stratified "
        "random 70/15/15, not out-of-time.",
        "",
        "## Validation metrics",
        "| AP | ROC-AUC | precision | recall | F1 | lift@10% |",
        "|---|---|---|---|---|---|",
        f"| {f(m.get('ap'))} | {f(m.get('roc_auc'))} | {f(m.get('precision'))} | "
        f"{f(m.get('recall'))} | {f(m.get('f1'))} | {f(m.get('lift_at_10'))} |",
        "",
    ]
    if test:
        champ = test.get("experiments", {}).get(test.get("champion"), {})
        tm = champ.get("metrics", {})

        def point(k):
            v = tm.get(k)
            if isinstance(v, dict):
                v = v.get("point")
            return f(v) if isinstance(v, int | float) else "n/a"

        lines += [
            "## Test (evaluated once, locked)",
            f"AP {point('ap')}, ROC-AUC {point('roc_auc')}, precision {point('precision')}, "
            f"recall {point('recall')}. Full numbers and CIs: `test_once/test_metrics.json`.",
            "",
        ]
    lines += [
        "## Fairness",
        "Gender and SeniorCitizen are model inputs but never drive the suggested action. The",
        "false-positive-rate gap for senior customers is reported in `fairness/`; it is flagged,",
        "not corrected with an age-specific threshold.",
        "",
        "## Limits",
        "- Features were recorded at churn time in the source data, so live performance can be",
        "  lower than validation.",
        "- Validation was reused for calibration, threshold and model choice.",
        "- SHAP shows what the model relies on, not why customers leave.",
        "",
    ]
    return "\n".join(lines)


def stage(
    bundle_dir: Path,
    out_dir: Path,
    reports_dir: Path | None = None,
    val_df=None,
    root: Path = REPO_ROOT,
) -> list[str]:
    """Copy and generate the artifact set into out_dir. Returns the relative paths written."""
    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    reports_dir = Path(reports_dir) if reports_dir else root / "reports"
    meta = json.loads((bundle_dir / "metadata.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = root / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    _copy(manifest_path, out_dir / "data/manifest.json")
    split_id = meta.get("split_id")
    if split_id:
        _copy(root / f"splits/{split_id}.json", out_dir / f"data/{split_id}.json")
    _copy(root / "configs/schema.yaml", out_dir / "data/schema.yaml")
    _copy(root / "configs/train.yaml", out_dir / "config/train.yaml")
    (out_dir / "config").mkdir(parents=True, exist_ok=True)
    (out_dir / "config/lib_versions.json").write_text(
        json.dumps(meta.get("lib_versions", {}), indent=2) + "\n"
    )

    test = None
    if reports_match(reports_dir, meta["version"]):
        for folder, names in REPORT_FILES.items():
            for name in names:
                _copy(reports_dir / name, out_dir / folder / Path(name).name)
        test_path = reports_dir / "test_metrics.json"
        if test_path.exists():
            test = json.loads(test_path.read_text())

    if val_df is not None:
        from churn.bundle import load_bundle, predict_proba

        bundle = load_bundle(bundle_dir)
        p = predict_proba(bundle, val_df)
        evaluation_plots(val_df["y"].to_numpy(), np.asarray(p), meta, out_dir / "evaluation")

    (out_dir / "model_card.md").write_text(model_card(meta, manifest, test))
    return sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())


def log_to_run(run_id: str, staged: Path, data_sha256: str | None = None) -> None:
    """Upload a staged folder into an existing run and tag it."""
    import mlflow

    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifacts(str(staged))
        if data_sha256:
            mlflow.set_tag("data_sha256", data_sha256)
        mlflow.set_tag("artifact_set", "full")


def _load_val(root: Path):
    from churn.config import load_config
    from churn.data import clean, load_raw, load_split

    cfg = load_config(root / "configs/train.yaml")
    df = clean(load_raw(root / cfg["data"]["csv"]))
    _, val_df, _ = load_split(df, root / cfg["split"]["path"])
    return val_df


# Command line


def main(argv: list[str] | None = None) -> int:
    import os
    import tempfile

    parser = argparse.ArgumentParser(description="Stage or log the full MLflow artifact set")
    parser.add_argument("command", choices=["stage", "log"])
    parser.add_argument("--version", required=True, help="bundle version under models/, e.g. v1")
    parser.add_argument("--out", help="stage: target folder")
    parser.add_argument("--run-id", help="log: run to attach to (default: the registry's run)")
    parser.add_argument("--no-plots", action="store_true", help="skip plots (no raw data needed)")
    args = parser.parse_args(argv)

    models_root = Path(os.environ.get("MODELS_ROOT", REPO_ROOT / "models"))
    bundle_dir = models_root / args.version
    if not (bundle_dir / "metadata.json").exists():
        print(f"{bundle_dir}/metadata.json not found", file=sys.stderr)
        return 2
    val_df = None if args.no_plots else _load_val(REPO_ROOT)

    if args.command == "stage":
        out = Path(args.out or f"{args.version}-artifacts")
        files = stage(bundle_dir, out, val_df=val_df)
        print(f"staged {len(files)} files in {out}")
        for name in files:
            print(f"  {name}")
        return 0

    run_id = args.run_id
    if run_id is None:
        from churn import registry

        mv = registry.find_by_bundle(registry._client(), args.version)
        if mv is None:
            print(f"bundle {args.version} is not registered; pass --run-id", file=sys.stderr)
            return 3
        run_id = mv.run_id
    manifest = REPO_ROOT / "data/manifest.json"
    sha = json.loads(manifest.read_text())["sha256"] if manifest.exists() else None
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(bundle_dir, Path(tmp), val_df=val_df)
        log_to_run(run_id, Path(tmp), sha)
    print(f"logged {len(files)} files to run {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
