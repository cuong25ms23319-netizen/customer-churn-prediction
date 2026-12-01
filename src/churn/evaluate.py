"""Calibration, metrics, threshold, gate, bootstrap, fairness and the one-time test run."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


class GateError(Exception):
    pass


def sigmoid(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def fit_platt(logit_values, y) -> tuple[float, float]:
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(np.asarray(logit_values, dtype=np.float64).reshape(-1, 1), np.asarray(y))
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    assert a > 0, f"Platt slope must be positive, got {a}"
    return a, b


def apply_platt(logit_values, a: float, b: float) -> np.ndarray:
    return sigmoid(a * np.asarray(logit_values, dtype=np.float64) + b)


def _top_k(y, score) -> tuple[int, int]:
    y = np.asarray(y)
    k = math.ceil(0.10 * len(y))
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    return k, int(y[order[:k]].sum())


def lift_at_10(y, score) -> float:
    k, tp = _top_k(y, score)
    prevalence = float(np.mean(y))
    return (tp / k) / prevalence if prevalence > 0 else float("nan")


def recall_at_10(y, score) -> float:
    _, tp = _top_k(y, score)
    n_pos = int(np.sum(y))
    return tp / n_pos if n_pos else float("nan")


def ranking_metrics(y, score) -> dict:
    return {
        "ap": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_10": float(recall_at_10(y, score)),
        "lift_at_10": float(lift_at_10(y, score)),
    }


def brier_metrics(y, p) -> dict:
    y = np.asarray(y)
    brier = float(brier_score_loss(y, p))
    prior = float(np.mean(y))
    ref = float(np.mean((prior - y) ** 2))
    return {"brier": brier, "brier_skill": 1.0 - brier / ref if ref > 0 else float("nan")}


def threshold_metrics(y, p, t: float) -> dict:
    pred = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(np.asarray(y), pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold(y, p, min_recall: float = 0.70, min_precision: float = 0.50) -> dict:
    precision, recall, thresholds = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    feasible = (recall >= min_recall) & (precision >= min_precision)

    def best(mask: np.ndarray) -> int:
        idx = np.flatnonzero(mask)
        top = f1[idx].max()
        winners = idx[f1[idx] == top]
        return int(winners[np.argmax(thresholds[winners])])  # tie: higher threshold

    if feasible.any():
        i = best(feasible)
        rule = "constrained_f1"
        t_lo = float(thresholds[feasible].min())
        t_hi = float(thresholds[feasible].max())
    else:
        i = best(np.ones_like(f1, dtype=bool))
        rule, t_lo, t_hi = "max_f1", None, None
    return {
        "threshold": float(thresholds[i]),
        "rule": rule,
        "t_lo": t_lo,
        "t_hi": t_hi,
        "precision": float(precision[i]),
        "recall": float(recall[i]),
        "f1": float(f1[i]),
    }


def threshold_high(p_val, threshold: float) -> float:
    return float(max(threshold, np.quantile(np.asarray(p_val), 0.90)))


def check_gate(metrics: dict, cfg: dict) -> None:
    limit = cfg["gate"]["min_val_ap"]
    if metrics["ap"] < limit:
        raise GateError(f"gate failed: validation AP {metrics['ap']:.4f} < {limit}")


def _ap(y, p) -> float:
    return float(average_precision_score(y, p))


def bootstrap_ci(y, p, metric_fn, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    y, p = np.asarray(y), np.asarray(p)
    point = float(metric_fn(y, p))
    rng = np.random.default_rng(seed)
    stats = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(metric_fn(y[idx], p[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(min(lo, point)), float(max(hi, point))


def paired_bootstrap_delta(
    y, p_a, p_b, metric_fn, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """Delta = metric(p_a) - metric(p_b) with a paired percentile CI."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    point = float(metric_fn(y, p_a) - metric_fn(y, p_b))
    rng = np.random.default_rng(seed)
    stats = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(metric_fn(y[idx], p_a[idx]) - metric_fn(y[idx], p_b[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


_GROUPS = {"gender": ("Female", "Male"), "SeniorCitizen": ("1", "0")}


def _rate(y, pred, which: str) -> float:
    mask = y == (1 if which == "tpr" else 0)
    return float(pred[mask].mean()) if mask.any() else float("nan")


def fairness_gaps(y, p, group: pd.DataFrame, t: float, n_boot: int = 1000, seed: int = 42):
    """TPR and FPR gaps (first group minus second) with bootstrap CIs.

    `group` holds the audit columns `gender` and `SeniorCitizen` (a Series is accepted for one
    attribute, using its name). Selection rate is reported, never given a verdict.
    """
    if isinstance(group, pd.Series):
        group = group.to_frame()
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= t).astype(int)
    rng = np.random.default_rng(seed)
    rows = []
    for attr in [c for c in _GROUPS if c in group.columns]:
        first, second = _GROUPS[attr]
        g = group[attr].astype(str).to_numpy()
        a, b = g == first, g == second
        for metric in ("tpr", "fpr", "selection_rate"):

            def gap(idx, metric=metric, a=a, b=b):
                yy, pp, aa, bb = y[idx], pred[idx], a[idx], b[idx]
                ya, pa, yb, pb = yy[aa], pp[aa], yy[bb], pp[bb]
                if metric == "selection_rate":
                    return float(pa.mean() - pb.mean())
                return _rate(ya, pa, metric) - _rate(yb, pb, metric)

            point = gap(np.arange(len(y)))
            boots = [gap(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
            boots = np.asarray(boots)
            boots = boots[np.isfinite(boots)]
            lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) else (np.nan, np.nan)
            if metric == "selection_rate":
                verdict = "report only"
            elif lo <= 0 <= hi:
                verdict = "inconclusive"
            elif abs(point) > 0.10:
                verdict = "flag"
            else:
                verdict = "no gap"
            rows.append(
                {
                    "attribute": attr,
                    "metric": metric,
                    "groups": f"{first} - {second}",
                    "gap": point,
                    "lo": float(lo),
                    "hi": float(hi),
                    "n_a": int(a.sum()),
                    "n_b": int(b.sum()),
                    "n_pos_a": int(y[a].sum()),
                    "n_pos_b": int(y[b].sum()),
                    "verdict": verdict,
                }
            )
    return pd.DataFrame(rows)


def fairness_markdown(table: pd.DataFrame, title: str, note: str) -> str:
    lines = [f"# {title}", "", note, ""]
    lines.append("| attribute | metric | groups | gap | 95% CI | n | n_pos | verdict |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in table.itertuples():
        lines.append(
            f"| {r.attribute} | {r.metric} | {r.groups} | {r.gap:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}]"
            f" | {r.n_a} / {r.n_b} | {r.n_pos_a} / {r.n_pos_b} | {r.verdict} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- one-time test run

TARGETS = {"brier_max": 0.145, "brier_skill_min": 0.25, "lift_at_10_min": 2.5}


def _metric_cis(y, p, threshold, n_boot: int, seed: int) -> dict:
    out = {}
    fns = {
        "ap": _ap,
        "roc_auc": lambda yy, pp: float(roc_auc_score(yy, pp)),
        "brier": lambda yy, pp: float(brier_score_loss(yy, pp)),
        "lift_at_10": lift_at_10,
    }
    if threshold is not None:
        for key in ("precision", "recall", "f1"):
            fns[key] = lambda yy, pp, key=key: threshold_metrics(yy, pp, threshold)[key]
    for name, fn in fns.items():
        point, lo, hi = bootstrap_ci(y, p, fn, n_boot=n_boot, seed=seed)
        out[name] = {"point": point, "lo": lo, "hi": hi}
    if threshold is None:
        for key in ("precision", "recall", "f1"):
            out[key] = None
    return out


def evaluate_test(bundle_dir: Path, df_val, df_test, out: Path, n_boot: int = 1000) -> dict:
    """Score every frozen candidate once on the test split. Refuses to run twice."""
    from churn.bundle import load_bundle, load_candidate, predict_logit_frame
    from churn.config import git_sha

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists: the test set has already been evaluated")
    bundle_dir = Path(bundle_dir)
    cand_root = bundle_dir / "candidates"
    if not cand_root.is_dir():
        raise FileNotFoundError(f"{cand_root} missing: run a full training (--model auto)")
    bundle = load_bundle(bundle_dir)
    y_test = df_test["y"].to_numpy()
    seed = 42

    experiments: dict[str, dict] = {}
    for cdir in sorted(p for p in cand_root.iterdir() if p.is_dir()):
        cand, model = load_candidate(cdir, bundle.metadata["input_dim"])
        lg = predict_logit_frame(bundle.preprocessor, model, cand["model_type"], df_test)
        cal = cand["calibration"]
        p = apply_platt(lg, cal["a"], cal["b"])
        entry = _metric_cis(y_test, p, cand["threshold"], n_boot, seed)
        exp = experiments.setdefault(cand["experiment_id"], {"model_type": cand["model_type"]})
        exp.setdefault("seeds", {})[str(cand["seed"])] = entry

    for exp in experiments.values():
        seeds = exp["seeds"]
        if len(seeds) == 1:
            exp["metrics"] = next(iter(seeds.values()))
            continue
        ref = seeds.get("42", next(iter(seeds.values())))
        summary = {}
        for name, value in ref.items():
            if value is None:
                summary[name] = None
                continue
            points = [s[name]["point"] for s in seeds.values()]
            summary[name] = {
                "point": value["point"],
                "lo": value["lo"],
                "hi": value["hi"],
                "mean": float(np.mean(points)),
                "std": float(np.std(points, ddof=1)),
            }
        exp["metrics"] = summary

    from churn.bundle import predict_proba

    meta = bundle.metadata
    p_test = predict_proba(bundle, df_test)
    brier = brier_metrics(y_test, p_test)
    lift = bootstrap_ci(y_test, p_test, lift_at_10, n_boot=n_boot, seed=seed)
    brier_ci = bootstrap_ci(
        y_test, p_test, lambda yy, pp: float(brier_score_loss(yy, pp)), n_boot=n_boot, seed=seed
    )

    def skill(yy, pp) -> float:
        return brier_metrics(yy, pp)["brier_skill"]

    skill_ci = bootstrap_ci(y_test, p_test, skill, n_boot=n_boot, seed=seed)

    def target(op: str, limit: float, point: float, ci) -> dict:
        met = point <= limit if op == "<=" else point >= limit
        return {"target": f"{op} {limit}", "point": point, "ci": list(ci), "met": bool(met)}

    targets = {
        "brier": target("<=", TARGETS["brier_max"], brier["brier"], brier_ci[1:]),
        "brier_skill": target(">=", TARGETS["brier_skill_min"], brier["brier_skill"], skill_ci[1:]),
        "lift_at_10": target(">=", TARGETS["lift_at_10_min"], lift[0], lift[1:]),
    }

    pooled = pd.concat([df_val, df_test], ignore_index=True)
    p_pooled = predict_proba(bundle, pooled)
    fair = fairness_gaps(
        pooled["y"].to_numpy(),
        p_pooled,
        pooled[["gender", "SeniorCitizen"]],
        meta["threshold"],
        n_boot=n_boot,
        seed=seed,
    )
    result = {
        "version": meta["version"],
        "champion": meta["experiment_id"],
        "split_id": meta["split_id"],
        "n_test": int(len(df_test)),
        "git_sha": git_sha(),
        "experiments": experiments,
        "targets": targets,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out.parent / "fairness_test.md").write_text(
        fairness_markdown(
            fair,
            "Fairness on pooled validation + test (report only)",
            f"Champion {meta['experiment_id']} ({meta['version']}), threshold "
            f"{meta['threshold']:.4f}, n = {len(pooled)}. Gaps are first group minus second.",
        )
    )
    return result


def main(argv: list[str] | None = None) -> int:
    from churn.config import load_config, load_schema
    from churn.data import clean, load_raw, load_split, validate

    parser = argparse.ArgumentParser(description="One-time test-set evaluation")
    parser.add_argument("--version", required=True)
    parser.add_argument("--out", default="reports/test_metrics.json")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--models-root", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(Path(args.config))
    schema = load_schema()
    models_root = Path(args.models_root or os.environ.get("MODELS_ROOT", "models"))
    df = load_raw(Path(cfg["data"]["csv"]))
    validate(df, schema, strict=True)
    df = clean(df)
    _, val_df, test_df = load_split(df, Path(cfg["split"]["path"]))
    try:
        evaluate_test(
            models_root / args.version,
            val_df,
            test_df,
            Path(args.out),
            n_boot=cfg["bootstrap"]["n_boot"],
        )
    except FileExistsError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
