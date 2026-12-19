"""Optional experiment: does fine-tuning TabICL improve the teacher, and through it E07?

Four arms on the CV folds of scripts/distill_benchmark.py (same folds, same seeds, same
early-stopping slice; the locked test split is never loaded):

    1. pretrained TabICL                       3. MLP-PLR x5 distilled from (1)
    2. fine-tuned TabICL                       4. MLP-PLR x5 distilled from (2)

Fine-tuning uses the library's own `tabicl.FinetunedTabICLClassifier` (tabicl >= 2.2), which
needs the `finetune` extra: `pip install "tabicl[finetune]"` (adds `transformers`). Nothing in
`churn.train`, the bundle or the API depends on this file.

Leakage rules, per CV fold (training rows = fitting rows + early-stopping slice):
- Hyperparameters: each grid point is fine-tuned on 85% of the fitting rows and early-stopped on
  the other 15%; the grid point with the best AP on the early-stopping slice wins.
- Arm 2: fine-tune on the fitting rows with the winning grid point, early-stop on the
  early-stopping slice, score the held-out fold. Arm 1 is the pretrained model given the same
  fitting rows as context.
- Soft labels: K folds inside the fitting rows; each part is scored by a teacher (pretrained or
  fine-tuned with the winning grid point) that never saw it. The fine-tuned teacher early-stops on
  a split the library takes from its own training part.
- Students see the fitting rows and their soft labels, early-stop on the true labels of the
  early-stopping slice, and are scored on the held-out fold.

    <tabicl venv>/python scripts/finetune_tabicl.py teacher [options]   # slow; resumable
    make finetune-report                                                # students, MLflow, report

Outputs: reports/finetune_tabicl/r<rep>f<fold>.npz + .json (teacher stage),
reports/finetune_tabicl.md and reports/finetune_tabicl_folds.csv (report stage).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
OUT = REPO / "reports/finetune_tabicl"
N_ESTIMATORS = 8  # ensemble size at inference, the same for both teachers


def rss_gb() -> float:
    """Peak resident memory of this process so far (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e9 if sys.platform == "darwin" else 1e6)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=["teacher", "report"])
    p.add_argument("--folds", default="0:0,0:1,0:2,0:3,0:4", help="rep:fold list (default rep 0)")
    p.add_argument("--inner-folds", type=int, default=3, help="folds for out-of-fold soft labels")
    p.add_argument("--lr", default="1e-5,3e-5", help="learning rates to try")
    p.add_argument("--weight-decay", default="0.01,0.1", help="weight decays to try")
    p.add_argument("--epochs", default="10,30", help="epoch budgets to try (LR schedule length)")
    p.add_argument("--patience", type=int, default=5, help="early-stopping patience, in epochs")
    p.add_argument("--time-limit", type=float, default=300, help="seconds per fine-tune")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args(argv)


# ---------------------------------------------------------------- teacher stage (tabicl venv)
def teacher(args) -> None:
    import torch  # before scikit-learn (macOS OpenMP)

    torch.set_num_threads(args.threads)
    import distill_benchmark as dist
    import dl_benchmark as base
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from tabicl import TabICLClassifier

    try:
        from tabicl import FinetunedTabICLClassifier
    except ImportError as exc:
        sys.exit(f'fine-tuning needs the extra: pip install "tabicl[finetune]" ({exc})')

    from churn.features import CATEGORICAL, ENGINEERED, NUMERIC_RAW

    frame, y, schema, *_ = base.load_xy()
    num = frame[NUMERIC_RAW + ENGINEERED].to_numpy(float)
    cats = [
        frame[c].map({v: i for i, v in enumerate(schema["categorical"][c])}).to_numpy(float)
        for c in CATEGORICAL
    ]
    A = np.hstack([num, np.stack(cats, 1)])
    wanted = {tuple(map(int, f.split(":"))) for f in args.folds.split(",")}
    grid = [
        {"learning_rate": float(lr), "weight_decay": float(wd), "epochs": int(ep)}
        for lr, wd, ep in itertools.product(
            args.lr.split(","), args.weight_decay.split(","), str(args.epochs).split(",")
        )
    ]
    OUT.mkdir(parents=True, exist_ok=True)

    def pretrained(fit_rows, score_rows):
        t0 = time.time()
        m = TabICLClassifier(n_estimators=N_ESTIMATORS, device=args.device, random_state=42)
        m.fit(A[fit_rows], y[fit_rows])
        t_fit = time.time() - t0
        t0 = time.time()
        z = logit(m.predict_proba(A[score_rows])[:, 1])
        return z, t_fit, (time.time() - t0) / len(score_rows) * 1e3

    def finetuned(fit_rows, score_rows, hp, val_rows=None):
        """Fine-tune on fit_rows; early-stop on val_rows, or on the library's own 10% split."""
        t0 = time.time()
        m = FinetunedTabICLClassifier(
            early_stopping=True, patience=args.patience,
            time_limit=args.time_limit, n_estimators_inference=N_ESTIMATORS,
            eval_metric="roc_auc", device=args.device, random_state=42, **hp,
        )  # fmt: skip
        val = {} if val_rows is None else {"X_val": A[val_rows], "y_val": y[val_rows]}
        m.fit(A[fit_rows], y[fit_rows], **val)
        t_fit = time.time() - t0
        t0 = time.time()
        z = logit(m.predict_proba(A[score_rows])[:, 1])
        return z, t_fit, (time.time() - t0) / len(score_rows) * 1e3

    for rep, fold, _tr, te, fit_i, es_i, seed in dist.fold_indices(y):
        path = OUT / f"r{rep}f{fold}"
        if (rep, fold) not in wanted or path.with_suffix(".json").exists():
            continue
        meta = {"rep": rep, "fold": fold, "grid": [], "args": vars(args)}
        hp_fit, hp_val = train_test_split(
            fit_i, test_size=0.15, stratify=y[fit_i], random_state=seed
        )
        for hp in grid:  # selection never touches the scored fold
            z, t_fit, _ = finetuned(hp_fit, es_i, hp, val_rows=hp_val)
            meta["grid"].append(
                hp | {"ap_es": float(average_precision_score(y[es_i], z)), "sec": t_fit}
            )
            print(f"r{rep}f{fold} grid {meta['grid'][-1]}", flush=True)
        best = max(meta["grid"], key=lambda g: g["ap_es"])
        hp = {k: best[k] for k in ("learning_rate", "weight_decay", "epochs")}
        arrays = {}
        both = np.concatenate([te, es_i])  # the slice only sets the precision/recall threshold
        z, meta["fit_sec_pre"], meta["ms_row_pre"] = pretrained(fit_i, both)
        arrays["te_pre"], arrays["es_pre"] = z[: len(te)], z[len(te) :]
        meta["rss_gb_after_pretrained"] = rss_gb()
        z, meta["fit_sec_ft"], meta["ms_row_ft"] = finetuned(fit_i, both, hp, es_i)
        arrays["te_ft"], arrays["es_ft"] = z[: len(te)], z[len(te) :]
        meta["rss_gb_after_finetune"] = rss_gb()
        oof_pre, oof_ft, t_pre, t_ft = np.zeros(len(fit_i)), np.zeros(len(fit_i)), 0.0, 0.0
        inner = StratifiedKFold(args.inner_folds, shuffle=True, random_state=seed)
        for a, b in inner.split(fit_i, y[fit_i]):
            oof_pre[b], t, _ = pretrained(fit_i[a], fit_i[b])
            t_pre += t
            oof_ft[b], t, _ = finetuned(fit_i[a], fit_i[b], hp)
            t_ft += t
        arrays |= {"oof_pre": oof_pre, "oof_ft": oof_ft}
        meta |= {"best": hp, "oof_sec_pre": t_pre, "oof_sec_ft": t_ft, "rss_gb_peak": rss_gb()}
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"r{rep}f{fold} done: best {hp}", flush=True)


# ---------------------------------------------------------------- report stage (project venv)
ARMS = {
    "tabicl_pretrained": "1. Pretrained TabICL",
    "tabicl_finetuned": "2. Fine-tuned TabICL",
    "student_pretrained": "3. MLP-PLR x5, distilled from pretrained TabICL",
    "student_finetuned": "4. MLP-PLR x5, distilled from fine-tuned TabICL",
}
PAIRS = [
    ("tabicl_finetuned", "tabicl_pretrained"),
    ("student_finetuned", "student_pretrained"),
    ("student_finetuned", "tabicl_finetuned"),
]


def score_fold(job):
    import distill_benchmark as dist
    import dl_benchmark as base
    import xgboost  # noqa: F401  before torch (macOS OpenMP)
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

    from churn.features import build_preprocessor

    rep, fold, te, fit_i, es_i, seed, arrays, meta = job
    frame, y, schema, _cfg, cards = base.load_xy()
    pre = build_preprocessor(schema).fit(frame.iloc[fit_i])

    def enc(rows):
        return np.asarray(pre.transform(frame.iloc[rows]), dtype=np.float32)

    X, Xes, Xte = enc(fit_i), enc(es_i), enc(te)
    seeds = [seed + 7919 * (k + 1) for k in range(dist.N_SEEDS)]
    rows = []

    def record(name, z_te, z_es, fit_sec, ms_row):
        # Threshold = best F1 on the early-stopping slice, then applied to the held-out fold.
        row = {"rep": rep, "fold": fold, "model": name, "fit_sec": fit_sec, "ms_per_row": ms_row}
        row |= {"ap": average_precision_score(y[te], z_te), "auc": roc_auc_score(y[te], z_te)}
        prec, rec, thr = precision_recall_curve(y[es_i], z_es)
        f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
        flag = z_te >= thr[int(np.argmax(f1[:-1]))]
        tp = int((flag & (y[te] == 1)).sum())
        p, r = tp / max(int(flag.sum()), 1), tp / int(y[te].sum())
        row |= {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12)}
        rows.append(row)

    for tag in ("pre", "ft"):
        long = "pretrained" if tag == "pre" else "finetuned"
        record(
            f"tabicl_{long}",
            arrays[f"te_{tag}"],
            arrays[f"es_{tag}"],
            meta[f"fit_sec_{tag}"],
            meta[f"ms_row_{tag}"],
        )
        soft = (1 / (1 + np.exp(-arrays[f"oof_{tag}"]))).astype(np.float32)
        t0 = time.time()
        fs = [dist.fit_student(X, soft, Xes, y[es_i], cards, s) for s in seeds]
        fit_sec = time.time() - t0 + meta[f"oof_sec_{tag}"]  # the teacher's scoring is part of it
        t0 = time.time()
        for i in range(50):
            for f in fs:
                f(Xte[i : i + 1])
        ms_row = (time.time() - t0) / 50 * 1e3
        z_te = np.mean([f(Xte) for f in fs], 0)
        record(f"student_{long}", z_te, np.mean([f(Xes) for f in fs], 0), fit_sec, ms_row)
    return rows


def report(_args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    import distill_benchmark as dist
    import dl_benchmark as base

    _frame, y, *_ = base.load_xy()
    jobs, metas = [], []
    for rep, fold, _tr, te, fit_i, es_i, seed in dist.fold_indices(y):
        path = OUT / f"r{rep}f{fold}"
        if path.with_suffix(".json").exists():
            meta = json.loads(path.with_suffix(".json").read_text())
            arrays = dict(np.load(path.with_suffix(".npz")))
            jobs.append((rep, fold, te, fit_i, es_i, seed, arrays, meta))
            metas.append(meta)
    if not jobs:
        sys.exit(f"no teacher outputs in {OUT}: run the `teacher` stage first (see the docstring)")
    with ProcessPoolExecutor(max_workers=min(10, len(jobs))) as ex:
        df = pd.DataFrame(sum(ex.map(score_fold, jobs), []))
    df.to_csv(REPO / "reports/finetune_tabicl_folds.csv", index=False, float_format="%.6f")
    lines = build_report(df, metas, dist)
    (REPO / "reports/finetune_tabicl.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log_mlflow(df, metas)


def build_report(df, metas, dist) -> list[str]:
    n = df[["rep", "fold"]].drop_duplicates().shape[0]
    g = df.groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
    a0 = metas[0]["args"]
    lines = [
        "# Fine-tuning TabICL: does it improve the teacher or the distilled student?",
        "",
        f"Generated by `scripts/finetune_tabicl.py`. {n} CV fold(s) of the distillation study, "
        "train + validation only; the test split is not used. Fine-tuning: "
        f"`tabicl.FinetunedTabICLClassifier`, epoch budgets {{{a0['epochs']}}}, early stopping "
        f"with patience {a0['patience']}, time limit {a0['time_limit']:.0f} s per run, "
        f"device `{a0['device']}`, "
        f"grid lr {{{a0['lr']}}} x weight decay {{{a0['weight_decay']}}}, "
        f"{a0['inner_folds']} inner folds for soft labels.",
        "",
        "| arm | AP | ROC-AUC | precision | recall | F1 | fit time (s) | ms / row |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def cell(name, col, digits=4):
        m, s = mean.loc[name, col], std.loc[name, col]
        return "n/a" if np.isnan(m) else f"{m:.{digits}f} ± {0 if np.isnan(s) else s:.{digits}f}"

    for name, label in ARMS.items():
        cols = [cell(name, c) for c in ("ap", "auc", "precision", "recall", "f1")]
        cols += [cell(name, "fit_sec", 0), cell(name, "ms_per_row", 2)]
        lines.append(f"| {label} | " + " | ".join(cols) + " |")
    lines += [
        "",
        "Mean ± standard deviation over folds. Precision, recall and F1 use the threshold with the "
        "best F1 on the early-stopping slice (for the fine-tuned teacher that slice also stopped "
        "its training). Teacher fit time is fine-tuning only: TabICL does its in-context work at "
        "prediction time. Student fit time includes the teacher's out-of-fold scoring.",
        "",
        "| comparison (AP) | mean difference | folds won | corrected 95% interval |",
        "| --- | --- | --- | --- |",
    ]
    ap = df.pivot_table(index=["rep", "fold"], columns="model", values="ap")
    for a, b in PAIRS:
        if n < 2:
            lines.append(
                f"| `{a}` minus `{b}` | {(ap[a] - ap[b]).mean():+.4f} | n/a | n/a (1 fold) |"
            )
            continue
        c = dist.corrected(ap[a] - ap[b])
        interval = f"[{c['lo']:+.4f}, {c['hi']:+.4f}]" if n == 10 else "n/a (needs all 10 folds)"
        lines.append(f"| `{a}` minus `{b}` | {c['mean']:+.4f} | {c['wins']}/{n} | {interval} |")
    if n == 10:
        gains = [dist.corrected(ap[a] - ap[b]) for a, b in PAIRS[:2]]
        proven = all(g["lo"] > 0 for g in gains)
        extra = mean.loc["student_finetuned", "fit_sec"] / mean.loc["student_pretrained", "fit_sec"]
        verdict = "Adopt fine-tuning." if proven else "Do not adopt fine-tuning."
        reading = "Both intervals exclude zero." if proven else "Both intervals contain zero."
        if not proven and any(g["lo"] > 0 for g in gains):
            reading = "Only one of the two intervals excludes zero."
        lines += [
            "",
            "## Recommendation",
            "",
            f"{verdict} Teacher AP changes by {gains[0]['mean']:+.4f} and student AP by "
            f"{gains[1]['mean']:+.4f}. {reading} Training the student pipeline takes "
            f"{extra:.0f}x longer with a fine-tuned teacher and adds the `transformers` "
            "dependency to the training step. Serving cost is unchanged, because only the student "
            "is served. A likely reason: the pretrained model already uses the training rows as "
            "context, so a few gradient steps on about 4,000 rows have little left to learn.",
        ]
    best = pd.DataFrame([m["best"] for m in metas]).value_counts().to_dict()
    peak = max(m["rss_gb_peak"] for m in metas)
    lines += [
        "",
        f"Grid points chosen per fold (learning rate, weight decay, epochs): {best}. Peak memory "
        f"of the teacher process: {peak:.1f} GB. The library restores the pretrained weights "
        "when no epoch improves the validation ROC-AUC, so a fine-tuned teacher can equal the "
        "pretrained one.",
    ]
    return lines


def log_mlflow(df, metas) -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        print("MLFLOW_TRACKING_URI not set: nothing logged to MLflow")
        return
    import mlflow

    mlflow.set_experiment("churn-finetune-tabicl")
    mean = df.groupby("model").mean(numeric_only=True)
    std = df.groupby("model").std(numeric_only=True)
    for name in ARMS:
        with mlflow.start_run(run_name=name):
            mlflow.log_params({k: v for k, v in metas[0]["args"].items() if k != "stage"})
            mlflow.log_param("n_folds", len(metas))
            for col in ("ap", "auc", "precision", "recall", "f1", "fit_sec", "ms_per_row"):
                if not np.isnan(mean.loc[name, col]):
                    mlflow.log_metric(f"cv_{col}_mean", mean.loc[name, col])
                    if not np.isnan(std.loc[name, col]):
                        mlflow.log_metric(f"cv_{col}_std", std.loc[name, col])
            mlflow.log_artifact(str(REPO / "reports/finetune_tabicl.md"))
    print(f"logged {len(ARMS)} runs to {uri} (experiment churn-finetune-tabicl)")


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    teacher(args) if args.stage == "teacher" else report(args)
