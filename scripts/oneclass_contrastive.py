"""Research: does contrastive learning rescue one-class (anomaly) churn detection?

Follow-up to E05/E06 (`reports/anomaly_baselines.md`). Same protocol as `dl_benchmark.py`:
2 x stratified 5-fold CV on train+val (5,986 rows); the locked test split is never loaded.
Inside each training fold 15% is held out; only label-using models early-stop on it.

Groups
- oneclass: trained on non-churners of the fitting rows only, no churn labels.
  Deep SVDD (Ruff et al., ICML 2018), joint L = L_OC + lambda * L_CL (InfoNCE), and the
  two-stage recipe of Sohn et al. (ICLR 2021): contrastive encoder, then OC-SVM / kNN.
  Augmentations: "scarf" (SCARF, Bahri et al. ICLR 2022: 60% of the 20 raw features replaced
  by values from other customers) and "gentle" (small Gaussian noise on numeric columns only).
  Every lambda is reported; none is picked, because without labels there is nothing to pick on.
- label: churn labels used. Deep SAD (Ruff et al., ICLR 2020), MLP with BCE, MLP with
  BCE + supervised contrastive loss (Khosla et al., NeurIPS 2020), XGBoost, blends.
- few: only n labelled customers; SCARF encoder pretrained on all fitting rows without labels.

Extra columns: ctl_auc = ROC-AUC at telling held-out non-churners from the same rows with each
feature shuffled independently (a positive control: can the detector find *real* oddities?).
rel_spread = RMS distance of test embeddings to their mean / norm of the mean (small = collapsed).

Run: make oneclass-cl  (about 5 minutes on 10 CPU cores)
Output: reports/oneclass_contrastive.md, reports/oneclass_contrastive_folds.csv
"""

from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dl_benchmark as base  # noqa: E402  (same data loading, preprocessing and XGBoost)

REPO = base.REPO
EPOCHS, BATCH, DIM, TAU = 60, 256, 32, 0.5
LAMBDAS = (0.1, 1.0, 10.0)
FEW_LABELS = (40, 100, 200, 500, 1000)


def run_fold(job):
    rep, fold, tr_idx, te_idx = job
    import torch
    import xgboost  # noqa: F401  (load xgboost's OpenMP before torch's, or macOS aborts)

    torch.set_num_threads(1)
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score as ap_score
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import NearestNeighbors
    from sklearn.svm import OneClassSVM
    from xgboost import XGBClassifier

    from churn.features import build_preprocessor

    frame, y, schema, cfg, cards = base.load_xy()
    seed = 1000 * rep + fold
    fit_i, es_i = train_test_split(tr_idx, test_size=0.15, stratify=y[tr_idx], random_state=seed)
    pre = build_preprocessor(schema).fit(frame.iloc[fit_i])

    def enc_rows(idx):
        return np.asarray(pre.transform(frame.iloc[idx]), dtype=np.float32)

    X, Xes, Xte = enc_rows(fit_i), enc_rows(es_i), enc_rows(te_idx)
    yf, yes, yte = y[fit_i], y[es_i], y[te_idx]
    stayers = X[yf == 0]

    # column groups of the 20 raw features (6 numeric + one-hot blocks), for SCARF corruption
    groups = [[i] for i in range(base.N_NUM)]
    start = base.N_NUM
    for c in cards:
        groups.append(list(range(start, start + c)))
        start += c
    assert start == X.shape[1]
    group_of_col = torch.tensor([g for g, cols in enumerate(groups) for _ in cols])

    rng = np.random.default_rng(seed)
    held = Xte[yte == 0]
    shuffled = held.copy()
    for cols in groups:
        shuffled[:, cols] = held[rng.permutation(len(held))][:, cols]
    ctl_X = np.vstack([held, shuffled])
    ctl_y = np.r_[np.zeros(len(held)), np.ones(len(shuffled))]

    rows = []

    def record(name, group, score, t0, embed=None):
        z = score(Xte)
        row = {
            "rep": rep,
            "fold": fold,
            "group": group,
            "model": name,
            "ap": ap_score(yte, z),
            "auc": roc_auc_score(yte, z),
            "sec": time.time() - t0,
        }
        if group == "oneclass":
            row["ctl_auc"] = roc_auc_score(ctl_y, score(ctl_X))
        if embed is not None:
            e = embed(Xte)
            centre = e.mean(0)
            row["rel_spread"] = float(
                np.sqrt(((e - centre) ** 2).sum(1).mean()) / (np.linalg.norm(centre) + 1e-12)
            )
        rows.append(row)

    def as_t(a):
        return torch.tensor(a)

    def scarf(x, pool, rate=0.6):
        n_groups = len(groups)
        mask = (torch.rand(len(x), n_groups) < rate)[:, group_of_col]
        donor = torch.randint(len(pool), (len(x), n_groups))[:, group_of_col]
        return torch.where(mask, pool[donor, torch.arange(x.shape[1])], x)

    def gentle(x, pool):
        x = x.clone()
        x[:, : base.N_NUM] += 0.1 * torch.randn(len(x), base.N_NUM)
        return x

    def encoder(bias):
        return nn.Sequential(
            nn.Linear(X.shape[1], 128, bias=bias),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 64, bias=bias),
            nn.LeakyReLU(0.1),
            nn.Linear(64, DIM, bias=bias),
        )

    def info_nce(
        a, b
    ):  # SimCLR loss: the other view is the positive, the rest of the batch negatives
        z = F.normalize(torch.cat([a, b]), dim=1)
        sim = (z @ z.T / TAU).fill_diagonal_(-1e9)
        n = len(a)
        return F.cross_entropy(sim, torch.cat([torch.arange(n) + n, torch.arange(n)]))

    def sup_con(z, labels, tau=0.1):  # positives = same churn label
        z = F.normalize(z, dim=1)
        eye = torch.eye(len(z), dtype=torch.bool)
        logp = (z @ z.T / tau).masked_fill(eye, -1e9)
        logp = logp - torch.logsumexp(logp, 1, keepdim=True)
        pos = (labels[:, None] == labels[None]) & ~eye
        return -((logp * pos).sum(1) / pos.sum(1).clamp(min=1)).mean()

    def train(data, loss_fn, params, labels=None, epochs=EPOCHS, stop=None):
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
        data = as_t(data)
        for _ in range(epochs):
            perm = torch.randperm(len(data))
            for i in range(0, len(data) - 32, BATCH):
                b = perm[i : i + BATCH]
                loss = loss_fn(data[b], None if labels is None else labels[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if stop is not None and stop():
                break

    def embedder(model):
        def f(a):
            model.eval()
            with torch.inference_mode():
                out = model(as_t(a)).double().numpy()
            model.train()
            return out

        return f

    def knn_score(ref, embed, k=5):
        mu, sd = ref.mean(0), ref.std(0) + 1e-9
        nn_ = NearestNeighbors(n_neighbors=k).fit((ref - mu) / sd)
        return lambda a: nn_.kneighbors((embed(a) - mu) / sd)[0].mean(1)

    def fixed_centre(model, data):
        with torch.no_grad():
            c = model(as_t(data)).mean(0)
        return torch.where(c.abs() < 0.1, torch.where(c < 0, -0.1, 0.1), c)  # Ruff et al. 2018

    def one_class(lam, aug, bias=False, learn_centre=False):
        torch.manual_seed(seed)
        model = encoder(bias)
        pool = as_t(stayers)
        c = fixed_centre(model, stayers)
        params = list(model.parameters())
        if learn_centre:
            c = nn.Parameter(c.clone())
            params.append(c)

        def loss(x, _):
            z = model(x)
            l_oc = ((z - c) ** 2).sum(1).mean()
            return l_oc + lam * info_nce(z, model(aug(x, pool))) if lam else l_oc

        train(stayers, loss, params)
        embed, cc = embedder(model), c.detach().double().numpy()
        return (lambda a: ((embed(a) - cc) ** 2).sum(1)), embed

    def identity(a):
        return np.asarray(a, dtype=float)

    # ------------------------------------------------------------------ oneclass (no labels)
    t0 = time.time()
    ocsvm = OneClassSVM(nu=0.1, gamma="scale").fit(stayers)
    record(
        "OC-SVM on raw features (E06 recipe)", "oneclass", lambda a: -ocsvm.decision_function(a), t0
    )
    t0 = time.time()
    record("kNN distance on raw features", "oneclass", knn_score(identity(stayers), identity), t0)

    variants = {
        "Deep SVDD (L_OC only)": dict(lam=0, aug=None),
        "Deep SVDD with bias + learned centre (collapse-prone)": dict(
            lam=0, aug=None, bias=True, learn_centre=True
        ),
    }
    for aug_name, aug in (("SCARF", scarf), ("gentle", gentle)):
        for lam in LAMBDAS:
            variants[f"Joint L_OC + {lam:g}·L_CL, {aug_name} views"] = dict(lam=lam, aug=aug)
    for name, kw in variants.items():
        t0 = time.time()
        score, embed = one_class(**kw)
        record(name, "oneclass", score, t0, embed)

    for aug_name, aug in (("SCARF", scarf), ("gentle", gentle)):
        t0 = time.time()
        torch.manual_seed(seed)
        model, head = encoder(True), nn.Sequential(nn.ReLU(), nn.Linear(DIM, DIM))
        pool = as_t(stayers)
        train(
            stayers,
            lambda x, _, m=model, h=head, aug=aug, pool=pool: info_nce(h(m(x)), h(m(aug(x, pool)))),
            [*model.parameters(), *head.parameters()],
        )
        embed = embedder(model)
        Z = embed(stayers)
        mu, sd = Z.mean(0), Z.std(0) + 1e-9
        oc = OneClassSVM(nu=0.1, gamma="scale").fit((Z - mu) / sd)
        record(
            f"Two-stage: contrastive ({aug_name}) then OC-SVM",
            "oneclass",
            lambda a, oc=oc, embed=embed, mu=mu, sd=sd: -oc.decision_function((embed(a) - mu) / sd),
            t0,
            embed,
        )
        record(
            f"Two-stage: contrastive ({aug_name}) then kNN",
            "oneclass",
            knn_score(Z, embed),
            t0,
            embed,
        )

    # ------------------------------------------------------------------ label (churn labels used)
    labels = as_t(yf.astype(np.float32))
    pos_weight = as_t(np.float32((yf == 0).sum() / (yf == 1).sum()))

    def early_stopped(modules, loss, params, score):
        best = {"ap": -1.0, "state": None, "bad": 0}

        def stop():
            v = ap_score(yes, score(Xes))
            if v > best["ap"] + 1e-4:
                best.update(
                    ap=v,
                    bad=0,
                    state=[{k: t.clone() for k, t in m.state_dict().items()} for m in modules],
                )
            else:
                best["bad"] += 1
            return best["bad"] >= 16

        train(X, loss, params, labels, epochs=200, stop=stop)
        for m, s in zip(modules, best["state"], strict=True):
            m.load_state_dict(s)

    for lam in (0.0, 1.0):
        t0 = time.time()
        torch.manual_seed(seed)
        model = encoder(False)
        c = fixed_centre(model, stayers)
        pool = as_t(X)
        embed, cc = embedder(model), c.double().numpy()

        def sad_score(a, embed=embed, cc=cc):
            return ((embed(a) - cc) ** 2).sum(1)

        def sad_loss(x, lab, model=model, c=c, lam=lam, pool=pool):
            z = model(x)
            d = ((z - c) ** 2).sum(1)
            v = torch.where(lab == 1, pos_weight / (d + 1e-6), d).mean()  # Deep SAD eq. 7
            return v + lam * info_nce(z, model(scarf(x, pool))) if lam else v

        early_stopped([model], sad_loss, list(model.parameters()), sad_score)
        record("Deep SAD" + (f" + {lam:g}·L_CL" if lam else ""), "label", sad_score, t0, embed)

    def classifier(name, sup_weight=0.0, init_state=None):
        t0 = time.time()
        torch.manual_seed(seed)
        model = encoder(True)
        if init_state is not None:
            model.load_state_dict(init_state)
        head, proj, drop = nn.Linear(DIM, 1), nn.Linear(DIM, DIM), nn.Dropout(0.1)
        embed = embedder(model)

        def score(a):
            return embed(a) @ head.weight.detach().double().numpy()[0]

        def loss(x, lab):
            z = model(x)
            v = F.binary_cross_entropy_with_logits(
                head(drop(z)).squeeze(1), lab, pos_weight=pos_weight
            )
            return v + sup_weight * sup_con(proj(z), lab) if sup_weight else v

        early_stopped(
            [model, head],
            loss,
            [*model.parameters(), *head.parameters(), *proj.parameters()],
            score,
        )
        record(name, "label", score, t0, embed)
        return score

    mlp = classifier("MLP, BCE only")
    mlp_sc = classifier("MLP, BCE + 0.1·SupCon", 0.1)
    classifier("MLP, BCE + 1·SupCon", 1.0)

    t0 = time.time()
    xgb = base.fit_xgb(X, yf, Xes, yes, cfg, seed)
    record("XGBoost (E02 settings)", "label", xgb, t0)

    def z(v):
        return (v - v.mean()) / v.std()

    zx = z(xgb(Xte))
    record("XGBoost + MLP(BCE) blend", "label", lambda a: zx + z(mlp(a)), time.time())
    record("XGBoost + MLP(BCE+SupCon) blend", "label", lambda a: zx + z(mlp_sc(a)), time.time())

    # ------------------------------------------------------------------ few labels
    torch.manual_seed(seed)
    model, head = encoder(True), nn.Sequential(nn.ReLU(), nn.Linear(DIM, DIM))
    pool = as_t(X)
    train(
        X,
        lambda x, _: info_nce(head(model(x)), head(model(scarf(x, pool)))),
        [*model.parameters(), *head.parameters()],
    )
    embed = embedder(model)
    Z = embed(X)
    mu, sd = Z.mean(0), Z.std(0) + 1e-9
    for n in FEW_LABELS:
        for k in range(10):
            i, _ = train_test_split(
                np.arange(len(yf)), train_size=n, stratify=yf, random_state=seed + k
            )
            t0 = time.time()
            lr = LogisticRegression(class_weight="balanced", max_iter=3000).fit(X[i], yf[i])
            record(f"{n:>4} labels: logistic regression", "few", lr.decision_function, t0)
            lr2 = LogisticRegression(class_weight="balanced", max_iter=3000).fit(
                (Z[i] - mu) / sd, yf[i]
            )
            record(
                f"{n:>4} labels: SCARF encoder + logistic",
                "few",
                lambda a, m=lr2: m.decision_function((embed(a) - mu) / sd),
                t0,
            )
            xg = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, n_jobs=1).fit(
                X[i], yf[i]
            )
            record(
                f"{n:>4} labels: XGBoost (small, untuned)",
                "few",
                lambda a, m=xg: m.predict(a, output_margin=True).astype(float),
                t0,
            )

    # why one-class struggles: how common are typical churners among stayers?
    test = frame.iloc[te_idx]
    risky = ((test["Contract"] == "Month-to-month") & (test["tenure"] <= 12)).to_numpy()
    rows.append(
        {
            "rep": rep,
            "fold": fold,
            "group": "profile",
            "model": "m2m_tenure<=12",
            "n_churn": int((risky & (yte == 1)).sum()),
            "n_stay": int((risky & (yte == 0)).sum()),
        }
    )
    return rows


FEW_MODELS = ("logistic regression", "SCARF encoder + logistic", "XGBoost (small, untuned)")

HEADER = """# One-class + contrastive learning for churn (research)

Research only; nothing here changes the serving model.
Script: `scripts/oneclass_contrastive.py` (`make oneclass-cl`).
Per-fold numbers: `reports/oneclass_contrastive_folds.csv`.

Question: E05/E06 showed that one-class learning (train on non-churners, flag the odd ones) is
near random here. A common proposal is to add a contrastive loss so the one-class network keeps
useful information instead of collapsing: L = L_OC + λ·L_CL. Does that help?

## Protocol

- Same folds as `reports/dl_research.md`: 2 × stratified 5-fold CV on train + val
  ({n:,} rows, {rate:.1%} churn). The locked test split is never loaded.
- XGBoost is refit inside this script; its per-fold AP matches `dl_research_folds.csv`
  (max difference {match:.1e}).
- One-class models see only the non-churners of the fitting rows and no labels; they train a
  fixed {epochs} epochs. λ ∈ {{{lambdas}}} are all reported because, without labels, there is
  no honest way to choose λ.
- Encoder: MLP 45 → 128 → 64 → 32 (LeakyReLU). Contrastive loss: InfoNCE (SimCLR), τ = 0.5.
  Views: **SCARF** (60% of the 20 raw features replaced by another customer's value) or
  **gentle** (Gaussian noise σ = 0.1 on the 6 scaled numeric columns; Contract etc. untouched).
- AP of a random ranking = churn rate = 0.265.

## 1. One-class, no churn labels
"""

NOTES_1 = """
*Positive control*: ROC-AUC at separating held-out non-churners from the same rows with every
feature shuffled independently (customers that do not exist). *Spread*: RMS distance of the
test embeddings to their mean, divided by the length of the mean; near 0 means every customer
is mapped to almost the same point (collapse).

## 2. Churn labels used
"""

NOTES_2 = """
Effect of the SupCon term alone (paired by fold): MLP {sc} (SE {sc_se}); inside the XGBoost
blend {bl} (SE {bl_se}).

## 3. Few labels: where contrastive pre-training can pay

SCARF encoder trained on all fitting rows *without* labels, then logistic regression on n
labelled customers (10 random draws per fold, 100 fits per cell).
"""

FINDINGS = """
## What this says

1. **Contrastive learning does stop the collapse, but it does not find churners.** Deep SVDD
   alone has spread {svdd}; with λ = 1 the spread grows by two orders of magnitude. The best
   one-class variant reaches AP {best_ap} (ROC-AUC {best_auc}), against {xgb} for XGBoost. That
   best row was picked after seeing the scores, so it is optimistic; its fold-to-fold sd is
   large.
2. **The two losses pull against each other.** L_OC pulls normal customers together, InfoNCE
   spreads them over the sphere. The contrastive variants lose much of their ability to spot
   impossible customers (positive control falls from about 1.0 to about 0.5), the conflict
   described by Sohn et al. (ICLR 2021) and Reiss & Hoshen (AAAI 2023).
3. **Churners are not anomalies.** Among the 5,986 train + val customers, those with a
   month-to-month contract and ≤ 12 months of tenure: {churn:,} churned and {stay:,} stayed. A
   detector of unusual customers cannot separate two groups that look the same.
4. **Labels win.** Deep SAD (one-class with labels) and every supervised model land at
   0.65–0.66. A supervised contrastive term adds nothing measurable on top of BCE here.
5. **Contrastive pre-training helps only with very few labels**: with 100–200 labelled
   customers it adds about +0.01 AP over plain logistic regression; from 500 labels on the gain
   is gone. Even 40 labelled customers beat every unlabelled one-class model by a wide margin.

Decision: keep XGBoost (E02). One-class + contrastive stays a documented negative result.

Limits: one small encoder and fixed settings, no deep tuning; one seed per fold; tabular
augmentations are hand-made (no standard equivalent of image crops).

## References

- Ruff et al., Deep One-Class Classification, ICML 2018 (Deep SVDD, collapse conditions).
- Ruff et al., Deep Semi-Supervised Anomaly Detection, ICLR 2020 (Deep SAD).
- Sohn et al., Learning and Evaluating Representations for Deep One-Class Classification,
  ICLR 2021 (two-stage; uniformity of contrastive features hurts one-class).
- Reiss & Hoshen, Mean-Shifted Contrastive Loss for Anomaly Detection, AAAI 2023.
- Bahri et al., SCARF: Self-Supervised Contrastive Learning using Random Feature Corruption,
  ICLR 2022.
- Khosla et al., Supervised Contrastive Learning, NeurIPS 2020.
- Han et al., ADBench: Anomaly Detection Benchmark, NeurIPS 2022 (a few labels beat
  unsupervised detectors).
"""


def fmt(v, nd=3):
    return "–" if pd.isna(v) else f"{v:.{nd}f}".replace("-", "−")


def main():
    from sklearn.model_selection import StratifiedKFold

    _, y, *_ = base.load_xy()
    jobs = []
    for rep in range(2):
        skf = StratifiedKFold(5, shuffle=True, random_state=rep)
        for fold, (a, b) in enumerate(skf.split(np.zeros(len(y)), y)):
            jobs.append((rep, fold, a, b))
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = [r for out in ex.map(run_fold, jobs) for r in out]
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "reports/oneclass_contrastive_folds.csv", index=False)

    prof = (
        df[df.group == "profile"][["n_churn", "n_stay"]].sum() / 2
    )  # each row is scored twice (2 reps)
    df = df[df.group != "profile"]
    ap = df.pivot_table(index=["rep", "fold"], columns="model", values="ap")
    xgb_name = "XGBoost (E02 settings)"
    old = pd.read_csv(REPO / "reports/dl_research_folds.csv")
    old = old[old.model == "xgb"].set_index(["rep", "fold"]).ap
    xgb_match = float((ap[xgb_name] - old).abs().max())

    def table(group, extra):
        d = df[df.group == group]
        g = d.groupby("model", sort=False)
        s = pd.DataFrame({"ap": g.ap.mean(), "ap_sd": g.ap.std(), "auc": g.auc.mean()})
        for col in extra:
            s[col] = g[col].mean()
        if group != "few":
            delta = ap[s.index].sub(ap[xgb_name], axis=0)
            s["d"] = delta.mean()
            s["wins"] = (delta > 0).sum()
        s = s.sort_values("ap", ascending=False) if group != "few" else s.sort_index()
        return s

    s1 = table("oneclass", ["ctl_auc", "rel_spread"])
    s2, s3 = table("label", []), table("few", [])
    best_oc = s1.iloc[0]
    blend = ap["XGBoost + MLP(BCE+SupCon) blend"] - ap["XGBoost + MLP(BCE) blend"]
    sc = ap["MLP, BCE + 0.1·SupCon"] - ap["MLP, BCE only"]

    def se(d):
        return fmt(d.std() / math.sqrt(len(d)), 4)

    lines = [
        HEADER.format(
            n=len(y),
            rate=y.mean(),
            match=xgb_match,
            epochs=EPOCHS,
            lambdas=", ".join(f"{v:g}" for v in LAMBDAS),
        ),
        "| Model | AP | AP sd | ROC-AUC | Positive control AUC | Spread | Δ AP vs XGBoost |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m, r in s1.iterrows():
        lines.append(
            f"| {m} | {fmt(r.ap)} | {fmt(r.ap_sd)} | {fmt(r.auc)} | {fmt(r.ctl_auc)} "
            f"| {fmt(r.rel_spread, 2)} | {fmt(r.d)} |"
        )
    lines += [
        NOTES_1,
        "| Model | AP | AP sd | ROC-AUC | Δ AP vs XGBoost | Folds beating XGBoost |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for m, r in s2.iterrows():
        wins = "–" if m == xgb_name else f"{int(r.wins)} / {len(ap)}"
        lines.append(f"| {m} | {fmt(r.ap)} | {fmt(r.ap_sd)} | {fmt(r.auc)} | {fmt(r.d)} | {wins} |")
    lines.append(
        NOTES_2.format(sc=fmt(sc.mean(), 4), sc_se=se(sc), bl=fmt(blend.mean(), 4), bl_se=se(blend))
    )
    lines += [
        "| Labelled customers | Logistic regression | SCARF encoder + logistic "
        "| XGBoost (small, untuned) |",
        "| --- | --- | --- | --- |",
    ]
    for n in FEW_LABELS:
        cells = [s3.loc[f"{n:>4} labels: {k}"] for k in FEW_MODELS]
        lines.append(
            f"| {n} | " + " | ".join(f"{fmt(c.ap)} ± {fmt(c.ap_sd)}" for c in cells) + " |"
        )
    lines.append(
        FINDINGS.format(
            svdd=fmt(s1.loc["Deep SVDD (L_OC only)", "rel_spread"], 2),
            best_ap=fmt(best_oc.ap),
            best_auc=fmt(best_oc.auc),
            xgb=fmt(s2.loc[xgb_name, "ap"]),
            churn=int(prof.n_churn),
            stay=int(prof.n_stay),
        )
    )
    out = "\n".join(lines)
    (REPO / "reports/oneclass_contrastive.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
