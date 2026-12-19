"""Distillation study: does an MLP-PLR taught by TabICL beat XGBoost, and by how much?

10 folds (2 x stratified 5-fold) on train + validation; the locked test split is never loaded.
Folds, preprocessing and the early-stopping slice are those of scripts/dl_benchmark.py.

    <tabicl venv>/python scripts/distill_benchmark.py teacher   # hours on CPU; writes the cache
    make distill                                                 # students + report, ~10 minutes

`teacher` needs `tabicl` (see scripts/distill_teacher.py) and writes
reports/distillation_teacher_cv.npz: per fold, TabICL's out-of-fold logits for the training rows
(5 folds inside the training fold) and its logits for the scored fold when fit on all training
rows. The default command needs only the project venv and writes reports/distillation.md and
reports/distillation_folds.csv.
"""

from __future__ import annotations

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
CACHE = REPO / "reports/distillation_teacher_cv.npz"
N_REP, N_FOLD, N_SEEDS = 2, 5, 5
T_CRIT_9 = 2.262  # two-sided 95%, 9 degrees of freedom
XGB_GRID = [
    {"max_depth": d, "min_child_weight": w, "reg_lambda": lam}
    for d in (1, 2, 3)
    for w in (1, 5, 20)
    for lam in (1, 10)
]
MODELS = {
    "tabicl": "TabICL, used directly (the teacher; too slow to serve)",
    "mlp_plr_kd_x5": "**MLP-PLR x5, distilled from TabICL (E07, production)**",
    "xgb_kd": "XGBoost regressor distilled from TabICL",
    "xgb_tuned": "XGBoost, 18 configs, picked on the early-stopping slice",
    "mlp_plr_hard_x5": "MLP-PLR x5, 0/1 labels",
    "xgb_x5": "XGBoost, production config, 5 seeds averaged",
    "xgb": "XGBoost, production config, 1 seed (as in dl_research.md)",
}
PAIRS = [
    ("mlp_plr_kd_x5", "xgb"),
    ("mlp_plr_kd_x5", "xgb_x5"),
    ("mlp_plr_kd_x5", "xgb_tuned"),
    ("mlp_plr_kd_x5", "mlp_plr_hard_x5"),
    ("mlp_plr_kd_x5", "xgb_kd"),
    ("mlp_plr_kd_x5", "tabicl"),
]


def fold_indices(y):
    """(rep, fold, train rows, scored rows, fit rows, early-stopping rows, seed) for 10 folds."""
    import dl_benchmark as base
    from sklearn.model_selection import StratifiedKFold

    for rep in range(N_REP):
        skf = StratifiedKFold(N_FOLD, shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            seed, fit_i, es_i = base._split(rep, fold, tr, y)
            yield rep, fold, tr, te, fit_i, es_i, seed


def teacher() -> None:
    """TabICL logits per fold -> CACHE. Run with a venv that has tabicl."""
    import torch  # before scikit-learn (macOS OpenMP)

    torch.set_num_threads(4)
    import dl_benchmark as base
    from sklearn.model_selection import StratifiedKFold
    from tabicl import TabICLClassifier

    from churn.features import CATEGORICAL, ENGINEERED, NUMERIC_RAW

    frame, y, schema, *_ = base.load_xy()
    num = frame[NUMERIC_RAW + ENGINEERED].to_numpy(float)
    cats = [
        frame[c].map({v: i for i, v in enumerate(schema["categorical"][c])}).to_numpy(float)
        for c in CATEGORICAL
    ]
    A = np.hstack([num, np.stack(cats, 1)])

    def logit(fit_rows, score_rows):
        m = TabICLClassifier(device="cpu", random_state=42).fit(A[fit_rows], y[fit_rows])
        p = np.clip(m.predict_proba(A[score_rows])[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    out = {}
    for rep, fold, tr, te, _fit_i, _es_i, seed in fold_indices(y):
        oof = np.zeros(len(tr))
        inner = StratifiedKFold(5, shuffle=True, random_state=seed)
        for a, b in inner.split(tr, y[tr]):
            oof[b] = logit(tr[a], tr[b])
        out[f"r{rep}f{fold}_oof"] = oof  # aligned with the fold's training rows
        out[f"r{rep}f{fold}_te"] = logit(tr, te)
        print(f"rep {rep} fold {fold} done", flush=True)
    np.savez_compressed(CACHE, **out)
    print(f"wrote {CACHE}")


def fit_student(X, soft, Xes, yes, cards, seed):
    """MLP-PLR on soft labels; same loop as dl_benchmark.fit_torch, BCE without pos_weight."""
    import dl_benchmark as base
    import torch
    from sklearn.metrics import average_precision_score

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = base.build("mlp_plr", X.shape[1], cards, torch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    Xt = torch.tensor(X, dtype=torch.float32)
    tt = torch.tensor(soft, dtype=torch.float32)
    Xe = torch.tensor(Xes, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)

    def predict(A):
        model.eval()
        with torch.inference_mode():
            out = model(A).double().numpy()
        model.train()
        return out

    best, state, bad = -1.0, None, 0
    for _ in range(200):
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), 256):
            b = perm[i : i + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(Xt[b]), tt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        ap = average_precision_score(yes, predict(Xe))
        if ap > best + 1e-4:
            best, bad = ap, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 16:
                break
    model.load_state_dict(state)
    return lambda A: predict(torch.tensor(A, dtype=torch.float32))


def run_fold(job):
    import dl_benchmark as base
    import xgboost  # noqa: F401  before torch (macOS OpenMP)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from xgboost import XGBClassifier, XGBRegressor

    from churn.features import build_preprocessor

    rep, fold, tr, te, fit_i, es_i, seed, oof, te_teacher = job
    frame, y, schema, cfg, cards = base.load_xy()
    pre = build_preprocessor(schema).fit(frame.iloc[fit_i])

    def enc(rows):
        return np.asarray(pre.transform(frame.iloc[rows]), dtype=np.float32)

    X, Xes, Xte = enc(fit_i), enc(es_i), enc(te)
    yf, yes, yte = y[fit_i], y[es_i], y[te]
    pos = {r: i for i, r in enumerate(tr)}
    z_fit = oof[[pos[r] for r in fit_i]]  # teacher logits for the rows the student fits on
    z_es = oof[[pos[r] for r in es_i]]
    seeds = [seed + 7919 * (k + 1) for k in range(N_SEEDS)]
    spw = (len(yf) - yf.sum()) / yf.sum()
    rows = []

    def record(name, z, z_es_model=None):
        row = {"rep": rep, "fold": fold, "model": name}
        row |= {"ap": average_precision_score(yte, z), "auc": roc_auc_score(yte, z)}
        if z_es_model is not None:  # Platt on the early-stopping slice, Brier on the scored fold
            platt = LogisticRegression(C=1e6).fit(z_es_model[:, None], yes)
            row["brier"] = brier_score_loss(yte, platt.predict_proba(z[:, None])[:, 1])
        rows.append(row)

    def xgb(s, weight=spw, **over):
        params = dict(cfg["xgb"]) | over
        m = XGBClassifier(**params, scale_pos_weight=weight, random_state=s)
        m.fit(X, yf, eval_set=[(Xes, yes)], verbose=False)
        return lambda A: m.predict(A, output_margin=True).astype(float)

    def mean(fs, A):
        return np.mean([f(A) for f in fs], 0)

    f = xgb(seed)
    record("xgb", f(Xte), f(Xes))
    fs = [xgb(s) for s in seeds]
    record("xgb_x5", mean(fs, Xte), mean(fs, Xes))
    best_ap, best_f = -1.0, None
    for g in XGB_GRID:
        f = xgb(seed, 1.0, learning_rate=0.02, n_estimators=2000, **g)
        ap = average_precision_score(yes, f(Xes))
        if ap > best_ap:
            best_ap, best_f = ap, f
    record("xgb_tuned", best_f(Xte), best_f(Xes))
    fs = [base.fit_torch("mlp_plr", X, yf, Xes, yes, cards, s) for s in seeds]
    record("mlp_plr_hard_x5", mean(fs, Xte), mean(fs, Xes))
    soft = (1 / (1 + np.exp(-z_fit))).astype(np.float32)
    fs = [fit_student(X, soft, Xes, yes, cards, s) for s in seeds]
    record("mlp_plr_kd_x5", mean(fs, Xte), mean(fs, Xes))
    reg = XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.8,
        early_stopping_rounds=50, tree_method="hist", n_jobs=1, random_state=seed,
    )  # fmt: skip
    reg.fit(X, z_fit, eval_set=[(Xes, z_es)], verbose=False)
    record("xgb_kd", reg.predict(Xte).astype(float), reg.predict(Xes).astype(float))
    record("tabicl", te_teacher)
    return rows


def corrected(d: pd.Series, ratio: float = 1 / (N_FOLD - 1)) -> dict:
    """Mean difference with the Nadeau-Bengio corrected interval for repeated k-fold CV.

    Folds share training rows, so the naive standard error is too small; the correction adds
    n_test / n_train (0.25 for 5-fold) to 1 / n inside the variance.
    """
    n, m, v = len(d), d.mean(), d.var(ddof=1)
    se = math.sqrt(v * (1 / n + ratio))
    return {"mean": m, "wins": int((d > 0).sum()), "lo": m - T_CRIT_9 * se, "hi": m + T_CRIT_9 * se}


def main() -> None:
    import dl_benchmark as base

    if not CACHE.exists():
        sys.exit(f"{CACHE} missing: run `scripts/distill_benchmark.py teacher` (needs tabicl)")
    cache = np.load(CACHE)
    _frame, y, *_ = base.load_xy()
    jobs = [
        (*job, cache[f"r{job[0]}f{job[1]}_oof"], cache[f"r{job[0]}f{job[1]}_te"])
        for job in fold_indices(y)
    ]
    with ProcessPoolExecutor(max_workers=10) as ex:
        df = pd.DataFrame(sum(ex.map(run_fold, jobs), []))
    df.to_csv(REPO / "reports/distillation_folds.csv", index=False, float_format="%.6f")
    write_report(df)


def write_report(df: pd.DataFrame) -> None:
    ap = df.pivot_table(index=["rep", "fold"], columns="model", values="ap")
    mean = df.groupby("model")[["ap", "auc", "brier"]].mean()
    lines = [
        "# Distillation study: MLP-PLR taught by TabICL",
        "",
        "Generated by `scripts/distill_benchmark.py` (`make distill`). 10 folds (2 x stratified "
        "5-fold) on train + validation, 5,986 customers. The test split is not used.",
        "",
        "| model | AP | ROC-AUC | Brier after Platt |",
        "| --- | --- | --- | --- |",
    ]
    for name, label in MODELS.items():
        m = mean.loc[name]
        brier = "n/a" if np.isnan(m["brier"]) else f"{m['brier']:.4f}"
        lines.append(f"| {label} | {m['ap']:.4f} | {m['auc']:.4f} | {brier} |")
    lines += [
        "",
        "## Differences in AP, with the interval corrected for overlapping folds",
        "",
        "The 10 folds share training rows, so a plain standard error is too small. The interval "
        "below uses the Nadeau-Bengio correction (Nadeau and Bengio, 2003). An interval that "
        "contains 0 means the difference is not established by this data.",
        "",
        "| comparison | mean difference | folds won | corrected 95% interval |",
        "| --- | --- | --- | --- |",
    ]
    for a, b in PAIRS:
        c = corrected(ap[a] - ap[b])
        lines.append(
            f"| `{a}` minus `{b}` | {c['mean']:+.4f} | {c['wins']}/10 | "
            f"[{c['lo']:+.4f}, {c['hi']:+.4f}] |"
        )
    lines += ["", *NOTES]
    (REPO / "reports/distillation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


NOTES = """## What this shows

1. The distilled MLP-PLR has the highest mean AP of the models that can be served, and it
   reaches the teacher's level. Every interval against XGBoost contains 0, so what the data
   supports is "on par with a tuned XGBoost, slightly higher on average", not "better".
2. The first comparison (single-seed XGBoost, production config) overstates the gap. With
   `aucpr` early stopping and patience 50, some seeds stop after a handful of trees (4 and 17
   trees in two folds), which drags the single-seed mean down. About half of the gap disappears
   with 5 seeds and two thirds with tuning; tuned XGBoost is the fair comparator.
3. Distillation is worth about +0.006 AP over the same MLP-PLR trained on 0/1 labels.
4. An XGBoost student taught by the same TabICL scores does as well as the MLP student. The
   gain comes from the teacher's soft labels, not from the student being a neural network.

## Why the MLP-PLR student is the production model

- The course requires a deep learning model. Both teacher (TabICL, a pretrained transformer)
  and student (MLP with periodic embeddings) are neural networks.
- Its mean AP is at or above XGBoost's in every comparison above, and its Brier score after
  Platt scaling is the lowest of the served models.
- It serves in about 5 ms per request on CPU. TabICL needs the training set at prediction time
  and takes seconds.

## Limits

- Model choice, tuning grid and the 5-seed setting were all made on these same 10 folds.
- The distilled arms get a small head start: here the teacher's soft labels are built from all
  training-fold rows, including the 15% early-stopping slice that the 0/1 baselines never fit on.
  `reports/finetune_tabicl.md` repeats the study with the teacher restricted to the fitting rows:
  the student then scores 0.6711, which is +0.0036 over tuned XGBoost (6/10 folds, interval
  [-0.0077, +0.0148]) instead of +0.0047. The conclusion does not change.
- CV ran on macOS. The single-seed XGBoost is fragile under early stopping: on the validation
  split, seed 42 stops at 6 trees on macOS (AP 0.649) and other seeds at 141-228 trees
  (AP 0.666-0.672); the Linux container run gave 0.668.
- The test split was scored once, for XGBoost, before this study. It has not been scored for
  E07, and with 1,057 rows its interval (about +/- 0.06 AP) could not confirm a 0.005 gain.
- `/predict` picks the action for neural bundles from fixed rules, not from per-request SHAP
  (PermutationExplainer takes about 0.1 s per customer); `/explain` still returns SHAP.
- Retraining needs TabICL scores for the training rows (`scripts/distill_teacher.py`). When more
  than 10% of the rows have no score, E07 is skipped and the pipeline falls back to E01-E04.
""".splitlines()


if __name__ == "__main__":
    teacher() if sys.argv[1:] == ["teacher"] else main()
