"""Does supervised contrastive learning (SupCon) improve the distilled student (E07 / bundle v5)?

Same 2 x 5 CV folds, early-stopping slice, seeds and cached TabICL out-of-fold scores as
scripts/distill_benchmark.py; train + validation rows only, the locked test split is never loaded.
Every arm is the production MLP-PLR, a 5-seed ensemble, and differs only in the training loss:

    hard            BCE on 0/1 labels                                   (no KD, no SupCon)
    kd              BCE on the teacher's soft labels                    (E07, the v5 method)
    hard_supcon     hard + lambda * SupCon
    kd_supcon       kd + lambda * SupCon
    kd_supcon_cb    kd + lambda * class-balanced SupCon
    kd_supcon_bb    kd + lambda * SupCon on a second, 50/50 batch
    kd_supcon_warm  kd + lambda * SupCon, lambda ramped up over the first 10 epochs
    kd_two_stage    SupCon pre-training of the encoder, then kd
    kd_tg_supcon    kd + lambda * teacher-guided SupCon (positives weighted by score distance)

SupCon acts on a projection head over the last hidden layer. The head is used only in training:
the saved network is the same MLP-PLR as v5, so serving does not change.

    scripts/supcon_kd.py screen   # 3 folds, 1 seed: pick lambda, tau, sigma on the inner slice
    scripts/supcon_kd.py run      # 10 folds, 5 seeds: all arms with the screened values
    scripts/supcon_kd.py report   # reports/supcon_kd.md, figures, MLflow (if configured)
    make supcon-kd                # all three
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

OUT = REPO / "reports"
SCREEN = OUT / "supcon_kd_screen.csv"
CHOICE = OUT / "supcon_kd_choice.json"
FOLDS = OUT / "supcon_kd_folds.csv"
PREDS = OUT / "supcon_kd_oof.npz"
EMB = OUT / "supcon_kd_embeddings.npz"

N_SEEDS = 5
LAMBDAS = [0.01, 0.025, 0.05, 0.1, 0.2]
TAUS = [0.1, 0.3]
SIGMAS = [0.1, 0.2, 0.3, 0.5]
WARMUP_EPOCHS = 10
PRETRAIN_EPOCHS = 30
ARMS = {
    "hard": ("MLP-PLR, hard labels (no KD, no SupCon)", {"target": "hard"}),
    "kd": ("KD ensemble, the v5 method", {}),
    "hard_supcon": ("Hard labels + SupCon", {"target": "hard", "supcon": "plain"}),
    "kd_supcon": ("KD + SupCon", {"supcon": "plain"}),
    "kd_supcon_cb": ("KD + class-balanced SupCon", {"supcon": "class_balanced"}),
    "kd_supcon_bb": ("KD + SupCon on balanced batches", {"supcon": "balanced_batch"}),
    "kd_supcon_warm": ("KD + SupCon with warm-up", {"supcon": "plain", "warmup": True}),
    "kd_two_stage": ("SupCon pre-training, then KD", {"two_stage": True}),
    "kd_tg_supcon": ("KD + teacher-guided SupCon", {"supcon": "teacher_guided"}),
}
EMBED_ARMS = ["hard", "kd", "kd_supcon"]


def supcon_loss(z, y, tau: float, weights=None, class_balanced: bool = False):
    """Supervised contrastive loss (Khosla et al., 2020) on L2-normalised embeddings z.

    weights: optional (B, B) non-negative weights for positive pairs, normalised per anchor.
    class_balanced: average the anchors of each class first, then the classes.
    Anchors without a positive are skipped; with no valid anchor the result is a zero that
    still carries a gradient path.
    """
    import torch

    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = (z @ z.T) / tau
    log_prob = sim - torch.logsumexp(sim.masked_fill(eye, float("-inf")), dim=1, keepdim=True)
    w = ((y[:, None] == y[None, :]) & ~eye).to(z.dtype)
    if weights is not None:
        w = w * weights
    total = w.sum(1)
    valid = total > 0
    if not bool(valid.any()):
        return z.sum() * 0.0
    per_anchor = -(w * log_prob.masked_fill(eye, 0.0)).sum(1)[valid] / total[valid]
    if not class_balanced:
        return per_anchor.mean()
    labels = y[valid]
    return torch.stack([per_anchor[labels == c].mean() for c in torch.unique(labels)]).mean()


def teacher_weights(p, sigma: float):
    """Positive-pair weight exp(-|p_i - p_j| / sigma) from the teacher's probabilities."""
    import torch

    return torch.exp(-(p[:, None] - p[None, :]).abs() / sigma)


def fit(X, soft, y, Xes, yes, cards, seed, *, target="soft", supcon=None, lam=0.05, tau=0.1,
        sigma=0.2, warmup=False, two_stage=False):  # fmt: skip
    """One MLP-PLR student. Without SupCon this is distill_benchmark.fit_student, step for step.

    Returns (predict, encode, info): logits, last-hidden-layer embeddings, and the loss terms of
    the last epoch before the best one was kept.
    """
    import dl_benchmark as base
    import torch
    from sklearn.metrics import average_precision_score
    from torch.nn.functional import binary_cross_entropy_with_logits as bce
    from torch.nn.functional import normalize

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = base.build("mlp_plr", X.shape[1], cards, torch)
    encoder, head = model.net[:-1], model.net[-1]
    params = list(model.parameters())
    proj = None
    if supcon or two_stage:
        width = head.in_features
        proj = torch.nn.Sequential(
            torch.nn.Linear(width, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32)
        )
        params += list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=3e-4)
    Xt = torch.tensor(X, dtype=torch.float32)
    tt = torch.tensor(y if target == "hard" else soft, dtype=torch.float32)
    pt = torch.tensor(soft, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    Xe = torch.tensor(Xes, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    pos, neg = torch.nonzero(yt == 1).squeeze(1), torch.nonzero(yt == 0).squeeze(1)

    def hidden(A):
        num, cat = A[:, : base.N_NUM], A[:, base.N_NUM :]
        return encoder(torch.cat([model.emb(num).flatten(1), cat], 1))

    def contrast(b):
        z = normalize(proj(hidden(Xt[b])), dim=1)
        w = teacher_weights(pt[b], sigma) if supcon == "teacher_guided" else None
        return supcon_loss(z, yt[b], tau, w, class_balanced=supcon == "class_balanced")

    def balanced_batch(n=256):
        half = n // 2
        return torch.cat(
            [
                pos[torch.randint(len(pos), (half,), generator=gen)],
                neg[torch.randint(len(neg), (half,), generator=gen)],
            ]
        )

    def run(A, fn):
        model.eval()
        with torch.inference_mode():
            out = fn(A).double().numpy()
        model.train()
        return out

    if two_stage:  # stage 1: the encoder learns from SupCon alone
        for _ in range(PRETRAIN_EPOCHS):
            perm = torch.randperm(len(Xt), generator=gen)
            for i in range(0, len(Xt), 256):
                b = perm[i : i + 256]
                step = supcon_loss(normalize(proj(hidden(Xt[b])), dim=1), yt[b], tau)
                opt.zero_grad()
                step.backward()
                opt.step()

    best, state, bad, info, kept = -1.0, None, 0, {}, {}
    for epoch in range(200):
        weight = lam * min(1.0, (epoch + 1) / WARMUP_EPOCHS) if warmup else lam
        sums, n = np.zeros(2), 0
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), 256):
            b = perm[i : i + 256]
            if supcon:
                h = hidden(Xt[b])
                fit_term = bce(head(h).squeeze(-1), tt[b])
                if supcon == "balanced_batch":
                    con = contrast(balanced_batch())
                else:
                    z = normalize(proj(h), dim=1)
                    w = teacher_weights(pt[b], sigma) if supcon == "teacher_guided" else None
                    con = supcon_loss(z, yt[b], tau, w, class_balanced=supcon == "class_balanced")
                loss = fit_term + weight * con
                sums += [fit_term.item(), con.item()]
            else:
                loss = bce(model(Xt[b]), tt[b])
                sums += [loss.item(), 0.0]
            n += 1
            opt.zero_grad()
            loss.backward()
            opt.step()
        info = {"loss_fit": sums[0] / n, "loss_supcon": sums[1] / n, "epochs": epoch + 1}
        ap = average_precision_score(yes, run(Xe, model))
        if ap > best + 1e-4:
            best, bad, kept = ap, 0, info
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 16:
                break
    model.load_state_dict(state)
    kept = kept | {"es_ap": best, "epochs_run": info["epochs"]}

    def as_tensor(A):
        return torch.tensor(A, dtype=torch.float32)

    return (lambda A: run(as_tensor(A), model)), (lambda A: run(as_tensor(A), hidden)), kept


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(
        sum(
            (idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
            for b in range(bins)
            if (idx == b).any()
        )
    )


def metrics(y_te, z_te, y_es, z_es) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        precision_recall_curve,
        roc_auc_score,
    )

    out = {"ap": average_precision_score(y_te, z_te), "auc": roc_auc_score(y_te, z_te)}
    order = np.argsort(-z_te)
    for share in (10, 20):
        top = y_te[order[: max(1, round(len(y_te) * share / 100))]]
        out[f"precision_at_{share}"] = top.mean()
        out[f"recall_at_{share}"] = top.sum() / y_te.sum()
    out["lift_at_10"] = out["precision_at_10"] / y_te.mean()
    prec, rec, thr = precision_recall_curve(y_es, z_es)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    flag = z_te >= thr[int(np.argmax(f1[:-1]))]
    tp = int((flag & (y_te == 1)).sum())
    p, r = tp / max(int(flag.sum()), 1), tp / int(y_te.sum())
    out["f1"] = 2 * p * r / max(p + r, 1e-12)
    prob = LogisticRegression(C=1e6).fit(z_es[:, None], y_es).predict_proba(z_te[:, None])[:, 1]
    return out | {"brier": brier_score_loss(y_te, prob), "ece": ece(y_te, prob)}


def _fold_data(job):
    import dl_benchmark as base
    import xgboost  # noqa: F401  before torch (macOS OpenMP)

    from churn.features import build_preprocessor

    rep, fold, tr, te, fit_i, es_i, seed, oof = job
    frame, y, schema, _cfg, cards = base.load_xy()
    pre = build_preprocessor(schema).fit(frame.iloc[fit_i])

    def enc(rows):
        return np.asarray(pre.transform(frame.iloc[rows]), dtype=np.float32)

    pos = {r: i for i, r in enumerate(tr)}
    soft = (1 / (1 + np.exp(-oof[[pos[r] for r in fit_i]]))).astype(np.float32)
    seeds = [seed + 7919 * (k + 1) for k in range(N_SEEDS)]
    return rep, fold, enc(fit_i), soft, y[fit_i], enc(es_i), y[es_i], enc(te), y[te], cards, seeds


def screen_fold(job):
    """One seed per configuration; the early-stopping slice decides, the scored fold is not used."""
    from sklearn.metrics import average_precision_score

    rep, fold, X, soft, yf, Xes, yes, Xte, yte, cards, seeds = _fold_data(job)
    rows = []

    def one(stage, **kw):
        predict, _enc, info = fit(X, soft, yf, Xes, yes, cards, seeds[0], **kw)
        row = {"stage": stage, "rep": rep, "fold": fold, "es_ap": info["es_ap"]}
        rows.append(row | {k: kw.get(k) for k in ("lam", "tau", "sigma")})
        rows[-1]["outer_ap"] = average_precision_score(yte, predict(Xte))  # reported, not used

    one("kd")
    for lam in LAMBDAS:
        for tau in TAUS:
            one("supcon", supcon="plain", lam=lam, tau=tau)
    best = max(
        (r for r in rows if r["stage"] == "supcon"), key=lambda r: r["es_ap"]
    )  # per-fold pick, only to place the sigma grid
    for sigma in SIGMAS:
        one("teacher_guided", supcon="teacher_guided", lam=best["lam"], tau=best["tau"],
            sigma=sigma)  # fmt: skip
    return rows


def run_fold(args):
    job, choice = args
    rep, fold, X, soft, yf, Xes, yes, Xte, yte, cards, seeds = _fold_data(job)
    rows, preds, embs = [], {}, {}
    for arm, (_label, kw) in ARMS.items():
        kw = dict(kw)
        if kw.get("supcon") or kw.get("two_stage"):
            kw |= {"lam": choice["lam"], "tau": choice["tau"], "sigma": choice["sigma"]}
        start = time.perf_counter()
        nets = [fit(X, soft, yf, Xes, yes, cards, s, **kw) for s in seeds]
        seconds = time.perf_counter() - start
        each = np.array([f(Xte) for f, _e, _i in nets])
        z_te, z_es = each.mean(0), np.mean([f(Xes) for f, _e, _i in nets], 0)
        info = pd.DataFrame([i for _f, _e, i in nets]).mean().to_dict()
        from sklearn.metrics import average_precision_score

        h = nets[0][1](Xte)
        unit = h / np.linalg.norm(h, axis=1, keepdims=True).clip(1e-12)
        cos = unit @ unit.T
        same = yte[:, None] == yte[None, :]
        off = ~np.eye(len(yte), dtype=bool)
        rows.append(
            {"rep": rep, "fold": fold, "arm": arm, "fit_seconds": seconds}
            | metrics(yte, z_te, yes, z_es)
            | {
                "ap_single_mean": np.mean([average_precision_score(yte, z) for z in each]),
                "ap_single_std": np.std([average_precision_score(yte, z) for z in each]),
                "cos_same_class": cos[same & off].mean(),
                "cos_other_class": cos[~same].mean(),
            }
            | info
        )
        preds[arm] = z_te
        if rep == 0 and fold == 0 and arm in EMBED_ARMS:
            embs[arm] = h
    return rows, (rep, fold, preds, yte), embs


def _jobs():
    import distill_benchmark as dist
    import dl_benchmark as base

    if not dist.CACHE.exists():
        sys.exit(f"{dist.CACHE} missing: run `scripts/distill_benchmark.py teacher` first")
    _frame, y, *_ = base.load_xy()
    cache = np.load(dist.CACHE)
    return [(*job, cache[f"r{job[0]}f{job[1]}_oof"]) for job in dist.fold_indices(y)]


def screen() -> None:
    jobs = [j for j in _jobs() if j[0] == 0 and j[1] < 3]
    with ProcessPoolExecutor(max_workers=3) as ex:
        df = pd.DataFrame(sum(ex.map(screen_fold, jobs), []))
    df.to_csv(SCREEN, index=False, float_format="%.6f")
    grid = df[df.stage == "supcon"].groupby(["lam", "tau"])["es_ap"].mean()
    lam, tau = grid.idxmax()
    tg = df[df.stage == "teacher_guided"].groupby("sigma")["es_ap"].agg(["mean", "count"])
    sigma = float(tg["mean"].idxmax())
    choice = {"lam": float(lam), "tau": float(tau), "sigma": sigma}
    CHOICE.write_text(json.dumps(choice, indent=2) + "\n")
    print(grid.unstack().round(4), tg.round(4), choice, sep="\n")


def run() -> None:
    choice = json.loads(CHOICE.read_text())
    with ProcessPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(run_fold, [(j, choice) for j in _jobs()]))
    pd.DataFrame(sum((r[0] for r in results), [])).to_csv(FOLDS, index=False, float_format="%.6f")
    store = {}
    for _rows, (rep, fold, preds, yte), _embs in results:
        store[f"r{rep}f{fold}_y"] = yte
        for arm, z in preds.items():
            store[f"r{rep}f{fold}_{arm}"] = z
    np.savez_compressed(PREDS, **store)
    embs = next(e for *_x, e in results if e)
    np.savez_compressed(EMB, y=store["r0f0_y"], **embs)
    print(pd.read_csv(FOLDS).groupby("arm")[["ap", "auc"]].mean().round(4))


def bootstrap(arm: str, ref: str, n: int = 2000) -> tuple[float, float]:
    """Paired bootstrap of the AP difference on the pooled out-of-fold scores, per repetition."""
    from sklearn.metrics import average_precision_score

    store, rng, diffs = np.load(PREDS), np.random.default_rng(0), []
    for rep in (0, 1):
        y = np.concatenate([store[f"r{rep}f{f}_y"] for f in range(5)])
        # scores are pooled within a repetition after ranking inside each fold
        a, b = (
            np.concatenate(
                [pd.Series(store[f"r{rep}f{f}_{m}"]).rank(pct=True).to_numpy() for f in range(5)]
            )
            for m in (arm, ref)
        )
        for _ in range(n // 2):
            i = rng.integers(0, len(y), len(y))
            diffs.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def figures(df: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    stay, churn, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    style = {"font.size": 10, "axes.edgecolor": "#d0d0d0", "text.color": ink}
    plt.rcParams.update(
        style | dict.fromkeys(["axes.labelcolor", "xtick.color", "ytick.color"], muted)
    )
    emb = np.load(EMB)
    y = emb["y"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=False, sharey=False)
    for ax, arm in zip(axes, EMBED_ARMS, strict=True):
        xy = PCA(n_components=2, random_state=0).fit_transform(emb[arm])
        for label, colour, name in ((0, stay, "stayed"), (1, churn, "churned")):
            ax.scatter(*xy[y == label].T, s=9, color=colour, alpha=0.55, linewidths=0, label=name)
        ax.set_title(ARMS[arm][0], fontsize=10, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, loc="best", markerscale=1.6)
    fig.suptitle(
        "Last hidden layer on held-out customers (fold 1, first seed), first two principal "
        "components",
        x=0.01, ha="left", fontsize=11,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "figures/supcon_kd_embeddings.png", dpi=150)
    plt.close(fig)

    ap = df.pivot_table(index=["rep", "fold"], columns="arm", values="ap")
    arms = [a for a in ARMS if a != "kd"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, arm in enumerate(arms):
        d = (ap[arm] - ap["kd"]).to_numpy()
        ax.scatter(d, np.full(len(d), i), s=22, color=stay, alpha=0.55, linewidths=0)
        ax.scatter([d.mean()], [i], s=70, color=ink, marker="|", linewidths=2)
    ax.axvline(0, color="#b0b0b0", linewidth=1)
    ax.set_yticks(range(len(arms)), [ARMS[a][0] for a in arms])
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(plt.MaxNLocator(6))
    ax.set_xlabel("AP minus the v5 method, one dot per CV fold (black mark: mean)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(OUT / "figures/supcon_kd_folds.png", dpi=150)
    plt.close(fig)


def report() -> None:
    import distill_benchmark as dist

    df = pd.read_csv(FOLDS)
    choice = json.loads(CHOICE.read_text())
    screen_df = pd.read_csv(SCREEN)
    mean, std = df.groupby("arm").mean(numeric_only=True), df.groupby("arm").std(numeric_only=True)
    ap = df.pivot_table(index=["rep", "fold"], columns="arm", values="ap")
    ref = pd.read_csv(OUT / "distillation_folds.csv").pivot_table(
        index=["rep", "fold"], columns="model", values="ap"
    )
    repro = float((ap["kd"] - ref["mlp_plr_kd_x5"]).abs().max())
    grid = screen_df[screen_df.stage == "supcon"].groupby(["lam", "tau"])["es_ap"].mean()
    kd_es = screen_df[screen_df.stage == "kd"]["es_ap"].mean()
    lines = [
        "# SupCon + knowledge distillation: does a contrastive term improve the v5 student?",
        "",
        "Generated by `scripts/supcon_kd.py` (`make supcon-kd`). 2 x 5-fold CV on train + "
        "validation (5,986 customers); the test split is not used. Every arm is the production "
        f"MLP-PLR as a {N_SEEDS}-seed ensemble on the same folds, seeds and cached TabICL "
        "out-of-fold scores as `reports/distillation.md`.",
        "",
        "## Result",
        "",
        "| arm | AP | ROC-AUC | AP minus v5 method | folds won | corrected 95% interval "
        "| paired bootstrap 95% |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| Tuned XGBoost (from `distillation_folds.csv`) | {ref['xgb_tuned'].mean():.4f} | | "
        f"{(ref['xgb_tuned'] - ap['kd']).mean():+.4f} | "
        f"{int((ref['xgb_tuned'] > ap['kd']).sum())}/10 | | |",
        f"| TabICL teacher (from `distillation_folds.csv`) | {ref['tabicl'].mean():.4f} | | "
        f"{(ref['tabicl'] - ap['kd']).mean():+.4f} | "
        f"{int((ref['tabicl'] > ap['kd']).sum())}/10 | | |",
    ]
    for arm, (label, _kw) in ARMS.items():
        row = f"| {label} | {mean.loc[arm, 'ap']:.4f} ± {std.loc[arm, 'ap']:.4f} "
        row += f"| {mean.loc[arm, 'auc']:.4f} |"
        if arm == "kd":
            lines.append(row + " reference | | | |")
            continue
        c = dist.corrected(ap[arm] - ap["kd"])
        lo, hi = bootstrap(arm, "kd")
        lines.append(
            f"{row} {c['mean']:+.4f} | {c['wins']}/10 | [{c['lo']:+.4f}, {c['hi']:+.4f}] "
            f"| [{lo:+.4f}, {hi:+.4f}] |"
        )
    best = max((a for a in ARMS if a != "kd"), key=lambda a: mean.loc[a, "ap"])
    gain = dist.corrected(ap[best] - ap["kd"])
    target = max(mean.loc[a, "ap"] for a in ARMS)
    lines += [
        "",
        f"AP is mean ± standard deviation over the 10 folds. The `kd` arm reproduces the "
        f"`mlp_plr_kd_x5` row of `reports/distillation.md` (largest per-fold difference "
        f"{repro:.6f}).",
        "",
        "## Other metrics",
        "",
        "| arm | P@10% | R@10% | P@20% | R@20% | lift@10% | F1 | Brier | ECE | single-net AP "
        "| seed std | fit seconds (5 nets) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    cols = ["precision_at_10", "recall_at_10", "precision_at_20", "recall_at_20", "lift_at_10",
            "f1", "brier", "ece"]  # fmt: skip
    for arm, (label, _kw) in ARMS.items():
        m = mean.loc[arm]
        lines.append(
            f"| {label} | " + " | ".join(f"{m[c]:.3f}" for c in cols)
            + f" | {m['ap_single_mean']:.4f} | {m['ap_single_std']:.4f} | {m['fit_seconds']:.0f} |"
        )  # fmt: skip
    lines += [
        "",
        "F1 uses the threshold with the best F1 on the early-stopping slice; Brier and ECE are "
        "after Platt scaling on that slice. Seed std is the spread of single-net AP inside a "
        "fold.",
        "",
        "## What the contrastive term does to the representation",
        "",
        "Cosine similarity between last-hidden-layer embeddings of held-out customers (first "
        "seed, mean over folds), and the loss terms at the kept epoch.",
        "",
        "| arm | same class | different class | gap | fit loss | SupCon loss | epochs kept |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, (label, _kw) in ARMS.items():
        m = mean.loc[arm]
        lines.append(
            f"| {label} | {m['cos_same_class']:.3f} | {m['cos_other_class']:.3f} "
            f"| {m['cos_same_class'] - m['cos_other_class']:.3f} | {m['loss_fit']:.4f} "
            f"| {m['loss_supcon']:.3f} | {m['epochs']:.0f} |"
        )
    lines += [
        "",
        "![embeddings](figures/supcon_kd_embeddings.png)",
        "",
        "![per-fold AP](figures/supcon_kd_folds.png)",
        "",
        "## How lambda, tau and sigma were chosen",
        "",
        "Three folds, one seed, `kd_supcon`; the choice is made on the early-stopping slice "
        f"(inner validation), never on the scored fold. KD alone scores {kd_es:.4f} there.",
        "",
        "| lambda | " + " | ".join(f"tau {t}" for t in TAUS) + " |",
        "| --- |" + " --- |" * len(TAUS),
    ]
    for lam in LAMBDAS:
        lines.append(f"| {lam} | " + " | ".join(f"{grid[(lam, t)]:.4f}" for t in TAUS) + " |")
    tg = (
        screen_df[screen_df.stage == "teacher_guided"]
        .groupby("sigma")["es_ap"]
        .agg(["mean", "count"])
    )
    lines += [
        "",
        f"Chosen: lambda {choice['lam']}, tau {choice['tau']}; all SupCon arms use them. "
        f"Teacher-guided sigma {choice['sigma']} (inner AP by sigma: "
        + ", ".join(f"{s}: {r['mean']:.4f} on {int(r['count'])} folds" for s, r in tg.iterrows())
        + "; each fold tried sigma at its own best lambda and tau).",
        "",
        "## Recommendation",
        "",
    ]
    if gain["lo"] > 0:
        lines.append(
            f"Adopt `{best}`: AP {mean.loc[best, 'ap']:.4f}, {gain['mean']:+.4f} over the v5 "
            f"method with an interval above zero [{gain['lo']:+.4f}, {gain['hi']:+.4f}]."
        )
    else:
        lines.append(
            f"**Keep v5.** The best SupCon arm (`{best}`) reaches AP {mean.loc[best, 'ap']:.4f} "
            f"against {mean.loc['kd', 'ap']:.4f} for the v5 method: {gain['mean']:+.4f}, "
            f"{gain['wins']}/10 folds, corrected interval [{gain['lo']:+.4f}, {gain['hi']:+.4f}]"
            ", which contains zero. "
            + (
                "No arm reaches the 0.680 target."
                if target < 0.68
                else "The 0.680 target is reached on the mean, without a reliable difference."
            )
        )
    lines += NOTES
    (OUT / "supcon_kd.md").write_text("\n".join(lines) + "\n")
    figures(df)
    log_mlflow(df, choice)
    print("\n".join(lines))


def log_mlflow(df: pd.DataFrame, choice: dict) -> None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        print("MLFLOW_TRACKING_URI not set: skipping MLflow")
        return
    import subprocess

    import mlflow

    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO, check=False
    ).stdout.strip()
    mlflow.set_experiment("churn-supcon-kd")
    mean, std = df.groupby("arm").mean(numeric_only=True), df.groupby("arm").std(numeric_only=True)
    for arm, (label, kw) in ARMS.items():
        with mlflow.start_run(run_name=arm):
            mlflow.set_tags({"label": label, "git_sha": sha})
            mlflow.log_params(
                {"n_folds": 10, "n_seeds": N_SEEDS, "teacher": "tabicl out-of-fold, cached",
                 "teacher_cache": "reports/distillation_teacher_cv.npz", "split": "split_v1"}
                | kw
                | (choice if kw.get("supcon") or kw.get("two_stage") else {})
            )  # fmt: skip
            for col in mean.columns.drop(["rep", "fold"]):
                mlflow.log_metric(f"cv_{col}_mean", mean.loc[arm, col])
            mlflow.log_metric("cv_ap_std", std.loc[arm, "ap"])
            for name in ("supcon_kd.md", "supcon_kd_folds.csv", "figures/supcon_kd_folds.png",
                         "figures/supcon_kd_embeddings.png"):  # fmt: skip
                mlflow.log_artifact(str(OUT / name))


NOTES = """
## Limits

- The interval is the Nadeau-Bengio corrected one for repeated CV; the bootstrap resamples
  customers on pooled out-of-fold ranks and does not account for retraining, so it is narrower.
  Both are exploratory: ten arms were compared on the same folds.
- lambda, tau and sigma come from a small grid on three folds (no Optuna); the other
  hyperparameters are v5's, unchanged. A wider search could move the numbers by a few thousandths.
- As in `reports/distillation.md`, the cached teacher scores for a fold also cover its
  early-stopping slice, which favours every KD arm equally.
- PCA only (UMAP is not installed). Separated clusters are not evidence of better prediction.
- Not run: the variant with a fine-tuned TabICL teacher. `reports/finetune_tabicl.md` found the
  fine-tuned teacher no better than the pretrained one, so the condition for it was not met.
- Serving is unchanged in every arm: the projection head is dropped after training, so latency,
  bundle format and API are those of v5.
""".splitlines()


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage not in ("screen", "run", "report"):
        sys.exit("usage: supcon_kd.py screen|run|report")
    {"screen": screen, "run": run, "report": report}[stage]()
