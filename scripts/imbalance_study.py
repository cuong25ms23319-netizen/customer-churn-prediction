"""Class imbalance study: which way of handling the 26.5% churn rate helps the neural model?

Same 2 x 5 CV folds, seeds and early-stopping slice as scripts/distill_benchmark.py; train +
validation rows only, the locked test split is never loaded. Every arm is the production student
architecture (MLP-PLR), averaged over 3 seeds, and differs only in how it treats the imbalance:

    none          plain BCE on the 0/1 labels
    pos_weight    BCE with the churners weighted by n_neg / n_pos
    focal         focal loss (gamma 2, class-balanced alpha)
    oversample    churners repeated at random until the classes are 50/50
    undersample   non-churners dropped at random until the classes are 50/50
    smote         synthetic churners (SMOTE, k = 5) until the classes are 50/50
    soft_labels   BCE on the TabICL teacher's out-of-fold probabilities (E07's method)

Resampling touches the fitting rows only. The early-stopping slice and the scored fold keep the
real class mix. Two XGBoost rows (with and without scale_pos_weight) are there for reference.

One more arm, `smote_before_split`, is deliberately wrong: it applies SMOTE to all rows and only
then splits them, as many published Telco results do. It is reported apart, to show how much that
protocol inflates the numbers.

    make imbalance      # writes reports/imbalance.md and reports/imbalance_folds.csv
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

N_SEEDS = 3
ARMS = {
    "none": "MLP-PLR, plain BCE (no handling)",
    "pos_weight": "MLP-PLR, weighted BCE (pos_weight)",
    "focal": "MLP-PLR, focal loss",
    "oversample": "MLP-PLR, random oversampling",
    "undersample": "MLP-PLR, random undersampling",
    "smote": "MLP-PLR, SMOTE inside the training fold",
    "soft_labels": "MLP-PLR, teacher soft labels (E07's method)",
    "xgb_none": "XGBoost, no handling",
    "xgb_weighted": "XGBoost, scale_pos_weight",
}
LEAKY = "smote_before_split"


def smote(X, y, rng, k: int = 5):
    """Plain SMOTE on the encoded features: new churners between a churner and a near churner."""
    from sklearn.neighbors import NearestNeighbors

    minority = X[y == 1]
    need = int((y == 0).sum() - len(minority))
    near = NearestNeighbors(n_neighbors=k + 1).fit(minority).kneighbors(minority)[1][:, 1:]
    base = rng.integers(0, len(minority), need)
    other = near[base, rng.integers(0, k, need)]
    gap = rng.random((need, 1)).astype(np.float32)
    new = minority[base] + gap * (minority[other] - minority[base])
    return np.vstack([X, new]).astype(np.float32), np.concatenate([y, np.ones(need, y.dtype)])


def resample(kind: str, X, y, rng):
    if kind == "smote":
        return smote(X, y, rng)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if kind == "oversample":
        keep = np.concatenate([neg, pos, rng.choice(pos, len(neg) - len(pos))])
    else:  # undersample
        keep = np.concatenate([pos, rng.choice(neg, len(pos), replace=False)])
    return X[keep], y[keep]


def fit_net(X, target, Xes, yes, cards, seed, loss="bce", pos_weight=None):
    """MLP-PLR, the loop of distill_benchmark.fit_student with a choice of loss."""
    import dl_benchmark as base
    import torch
    from sklearn.metrics import average_precision_score
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = base.build("mlp_plr", X.shape[1], cards, torch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    Xt = torch.tensor(X, dtype=torch.float32)
    tt = torch.tensor(target, dtype=torch.float32)
    Xe = torch.tensor(Xes, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    pw = None if pos_weight is None else torch.tensor(pos_weight, dtype=torch.float32)

    def loss_fn(out, t):
        if loss == "bce":
            return bce(out, t, pos_weight=pw)
        raw = bce(out, t, reduction="none")  # focal: down-weight the easy examples
        p_true = torch.exp(-raw)
        alpha = torch.where(t == 1, 1 - t.mean(), t.mean())
        return (alpha * (1 - p_true) ** 2 * raw).mean()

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
            step = loss_fn(model(Xt[b]), tt[b])
            opt.zero_grad()
            step.backward()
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


def metrics(y_te, z_te, y_es, z_es) -> dict:
    """Ranking, raw-probability and thresholded metrics for one model on one fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        precision_recall_curve,
        roc_auc_score,
    )

    def prf(flag):
        tp = int((flag & (y_te == 1)).sum())
        p, r = tp / max(int(flag.sum()), 1), tp / int(y_te.sum())
        return p, r, 2 * p * r / max(p + r, 1e-12)

    p_raw = 1 / (1 + np.exp(-z_te))
    platt = LogisticRegression(C=1e6).fit(z_es[:, None], y_es)
    prec, rec, thr = precision_recall_curve(y_es, z_es)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    p05, r05, f05 = prf(p_raw >= 0.5)
    pt, rt, ft = prf(z_te >= thr[int(np.argmax(f1[:-1]))])
    return {
        "ap": average_precision_score(y_te, z_te),
        "auc": roc_auc_score(y_te, z_te),
        "mean_prob": p_raw.mean(),
        "brier_raw": brier_score_loss(y_te, p_raw),
        "brier_platt": brier_score_loss(y_te, platt.predict_proba(z_te[:, None])[:, 1]),
        "precision_05": p05,
        "recall_05": r05,
        "f1_05": f05,
        "precision_tuned": pt,
        "recall_tuned": rt,
        "f1_tuned": ft,
    }


def run_fold(job):
    import dl_benchmark as base
    import xgboost  # noqa: F401  before torch (macOS OpenMP)
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier

    from churn.features import build_preprocessor

    rep, fold, tr, te, fit_i, es_i, seed, oof = job
    frame, y, schema, cfg, cards = base.load_xy()
    pre = build_preprocessor(schema).fit(frame.iloc[fit_i])

    def enc(rows, p=pre):
        return np.asarray(p.transform(frame.iloc[rows]), dtype=np.float32)

    X, Xes, Xte = enc(fit_i), enc(es_i), enc(te)
    yf, yes, yte = y[fit_i], y[es_i], y[te]
    pos = {r: i for i, r in enumerate(tr)}
    soft = (1 / (1 + np.exp(-oof[[pos[r] for r in fit_i]]))).astype(np.float32)
    seeds = [seed + 7919 * (k + 1) for k in range(N_SEEDS)]
    spw = float((len(yf) - yf.sum()) / yf.sum())
    rows = []

    def record(name, fs, y_te=yte, A_te=Xte, y_es=yes, A_es=Xes):
        z_te, z_es = np.mean([f(A_te) for f in fs], 0), np.mean([f(A_es) for f in fs], 0)
        rows.append({"rep": rep, "fold": fold, "arm": name} | metrics(y_te, z_te, y_es, z_es))

    def nets(target_of, **kw):
        out = []
        for s in seeds:
            Xs, ts = target_of(np.random.default_rng(s))
            out.append(fit_net(Xs, ts, Xes, yes, cards, s, **kw))
        return out

    record("none", nets(lambda rng: (X, yf)))
    record("pos_weight", nets(lambda rng: (X, yf), pos_weight=spw))
    record("focal", nets(lambda rng: (X, yf), loss="focal"))
    for kind in ("oversample", "undersample", "smote"):
        record(kind, nets(lambda rng, kind=kind: resample(kind, X, yf, rng)))
    record("soft_labels", nets(lambda rng: (X, soft)))
    for name, weight in (("xgb_none", 1.0), ("xgb_weighted", spw)):
        fs = []
        for s in seeds:
            m = XGBClassifier(**cfg["xgb"], scale_pos_weight=weight, random_state=s)
            m.fit(X, yf, eval_set=[(Xes, yes)], verbose=False)
            fs.append(lambda A, m=m: m.predict(A, output_margin=True).astype(float))
        record(name, fs)

    # The wrong protocol: encode and SMOTE every row of the fold first, split afterwards.
    pool = np.concatenate([tr, te])
    Xall, yall = smote(
        enc(pool, build_preprocessor(schema).fit(frame.iloc[pool])),
        y[pool],
        np.random.default_rng(seed),
    )
    rest, hold = train_test_split(
        np.arange(len(yall)), test_size=0.2, stratify=yall, random_state=seed
    )
    fit2, es2 = train_test_split(rest, test_size=0.15, stratify=yall[rest], random_state=seed)
    fs = [fit_net(Xall[fit2], yall[fit2], Xall[es2], yall[es2], cards, s) for s in seeds]
    record(LEAKY, fs, yall[hold], Xall[hold], yall[es2], Xall[es2])
    return rows


def main() -> None:
    import distill_benchmark as dist
    import dl_benchmark as base

    _frame, y, *_ = base.load_xy()
    cache = np.load(dist.CACHE)
    jobs = [(*job, cache[f"r{job[0]}f{job[1]}_oof"]) for job in dist.fold_indices(y)]
    with ProcessPoolExecutor(max_workers=5) as ex:
        df = pd.DataFrame(sum(ex.map(run_fold, jobs), []))
    df.to_csv(REPO / "reports/imbalance_folds.csv", index=False, float_format="%.6f")
    lines = build_report(df, float(y.mean()), dist)
    (REPO / "reports/imbalance.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def build_report(df: pd.DataFrame, base_rate: float, dist) -> list[str]:
    mean = df.groupby("arm").mean(numeric_only=True)
    ap = df.pivot_table(index=["rep", "fold"], columns="arm", values="ap")
    lines = [
        "# Class imbalance: what helps the neural model, and what only looks like it helps",
        "",
        "Generated by `scripts/imbalance_study.py` (`make imbalance`). 2 x 5-fold CV on train + "
        f"validation (5,986 customers, {base_rate:.1%} churn); the test split is not used. Each "
        f"arm is the same MLP-PLR network averaged over {N_SEEDS} seeds. Resampling is applied to "
        "the fitting rows only; early stopping and scoring use the real class mix.",
        "",
        "## Ranking quality: does the method find churners better?",
        "",
        "| method | AP | ROC-AUC | AP minus no handling | folds won | corrected 95% interval |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for arm, label in ARMS.items():
        row = f"| {label} | {mean.loc[arm, 'ap']:.4f} | {mean.loc[arm, 'auc']:.4f} |"
        ref = "xgb_none" if arm.startswith("xgb") else "none"
        if arm == ref:
            lines.append(row + " reference | | |")
            continue
        c = dist.corrected(ap[arm] - ap[ref])
        lines.append(
            f"{row} {c['mean']:+.4f} | {c['wins']}/10 | [{c['lo']:+.4f}, {c['hi']:+.4f}] |"
        )
    lines += [
        "",
        "XGBoost rows are compared with XGBoost without handling.",
        "",
        "## Probabilities and decisions: what the method changes",
        "",
        f'The true churn rate is {base_rate:.3f}. "At 0.5" uses the raw output with the default '
        'threshold; "tuned" picks the threshold with the best F1 on the early-stopping slice.',
        "",
        "| method | mean predicted probability | Brier, raw | Brier, after Platt | recall at 0.5 "
        "| precision at 0.5 | F1 at 0.5 | recall tuned | precision tuned | F1 tuned |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    cols = [
        "mean_prob", "brier_raw", "brier_platt", "recall_05", "precision_05", "f1_05",
        "recall_tuned", "precision_tuned", "f1_tuned",
    ]  # fmt: skip
    for arm, label in ARMS.items():
        lines.append(f"| {label} | " + " | ".join(f"{mean.loc[arm, c]:.3f}" for c in cols) + " |")
    leak, honest = mean.loc[LEAKY], mean.loc["smote"]
    lines += [
        "",
        "## The wrong protocol: SMOTE before the split",
        "",
        "Same network, same data, but SMOTE is applied to all rows and the split is made "
        "afterwards, so synthetic neighbours of a held-out customer sit in the training set and "
        "the held-out set is itself half synthetic churners.",
        "",
        "| protocol | AP | ROC-AUC | F1 at 0.5 |",
        "| --- | --- | --- | --- |",
        f"| SMOTE inside the training fold (correct) | {honest['ap']:.3f} | {honest['auc']:.3f} "
        f"| {honest['f1_05']:.3f} |",
        f"| SMOTE before the split (leaks) | {leak['ap']:.3f} | {leak['auc']:.3f} "
        f"| {leak['f1_05']:.3f} |",
        "",
        f"The inflated row is not a better model: its AP is measured on a balanced set whose "
        f"chance level is 0.50 instead of {base_rate:.2f}, and part of what it scores is "
        "interpolated from its own training rows.",
    ]
    return lines + NOTES


NOTES = """
## What this shows

1. No imbalance method improves ranking. Class weights, focal loss, oversampling, undersampling
   and SMOTE all land within noise of the untreated network (every interval contains 0), and
   SMOTE is the lowest. At a 26.5% churn rate the network already sees enough churners.
2. What these methods change is the operating point. They push the raw probabilities up (mean
   prediction about 0.40 against a true rate of 0.265), which lifts recall at the default 0.5
   threshold from about 53% to 76-80% and costs precision. Choosing the threshold on held-out
   rows gives the untreated network the same recall, precision and F1.
3. They pay for it in calibration: the raw Brier score gets worse (0.134 to 0.156-0.176). Platt
   scaling repairs it, so the damage is avoidable, but the method has then bought nothing.
4. The only method that raises AP is the teacher's soft labels, and it is not an imbalance
   method: it keeps the probabilities at the true rate.
5. SMOTE before the split turns the same network into an "AP 0.90, F1 0.84" model. That is the
   size of the error behind many published Telco results above 0.9.

## What the project does about imbalance

- Split: stratified, so train, validation and test all hold 26.5% churners.
- Metric: Average Precision and lift, which do not reward predicting the majority class;
  accuracy is not reported.
- Training: E07 learns from soft labels with plain BCE; E01, E02 and E04 keep class weights as
  baselines.
- Decision: the threshold is chosen on validation (0.37 instead of 0.5) and probabilities are
  Platt-calibrated, which is where the imbalance is actually handled.

## Limits

- One architecture (MLP-PLR) and one dataset; focal loss uses gamma 2 without tuning.
- SMOTE here is the plain version on the encoded features, as in most Telco papers: it
  interpolates one-hot columns too. SMOTE-NC or CTGAN were not tried.
- The class ratio is 1 to 2.8, a mild imbalance. With a rarer positive class (1% fraud, say)
  resampling and class weights matter more than they do here.
""".splitlines()


if __name__ == "__main__":
    main()
