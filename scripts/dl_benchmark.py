"""Research benchmark, not part of the training pipeline: deep-learning candidates vs XGBoost.

Uses train+val only; the locked test split is never given to any model.

Protocol: repeated stratified 5-fold CV on train+val (5,986 rows). Inside each training fold, 15%
is held out for early stopping, so the scored fold is never seen during fitting.
"""

from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

N_NUM = 6  # tenure, MonthlyCharges, TotalCharges, total_services, support_services, charge_ratio


def load_xy():
    from churn.config import load_config, load_schema
    from churn.data import clean, load_raw, load_split
    from churn.features import CATEGORICAL, to_model_frame

    cfg = load_config(REPO / "configs/train.yaml")
    schema = load_schema(REPO / "configs/schema.yaml")
    df = clean(load_raw(REPO / cfg["data"]["csv"]))
    tr, va, _test_unused = load_split(df, REPO / cfg["split"]["path"])
    dev = pd.concat([tr, va], ignore_index=True)
    frame = to_model_frame(dev)
    y = dev["y"].to_numpy().astype(int)
    cards = [len(schema["categorical"][c]) for c in CATEGORICAL]
    return frame, y, schema, cfg, cards


# ------------------------------------------------------------------ models (torch)
def _torch():
    import torch

    torch.set_num_threads(1)
    return torch


def build(kind: str, d_in: int, cards: list[int], torch):
    nn = torch.nn

    class PeriodicEmb(nn.Module):
        def __init__(self, n, k=16, d=16, sigma=0.5):
            super().__init__()
            self.c = nn.Parameter(torch.randn(n, k) * sigma)
            self.lin = nn.Parameter(torch.randn(n, 2 * k, d) / math.sqrt(2 * k))
            self.b = nn.Parameter(torch.zeros(n, d))
            self.d = d

        def forward(self, x):  # x (B, n)
            v = 2 * math.pi * self.c[None] * x[..., None]
            v = torch.cat([torch.sin(v), torch.cos(v)], -1)  # (B,n,2k)
            return torch.relu(torch.einsum("bnk,nkd->bnd", v, self.lin) + self.b)

    class MLP(nn.Module):
        def __init__(self, plr: bool, hidden=(256, 256), p=0.1):
            super().__init__()
            self.emb = PeriodicEmb(N_NUM) if plr else None
            first = (N_NUM * 16 if plr else N_NUM) + d_in - N_NUM
            layers, prev = [], first
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(p)]
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            num, cat = x[:, :N_NUM], x[:, N_NUM:]
            if self.emb is not None:
                num = self.emb(num).flatten(1)
            return self.net(torch.cat([num, cat], 1)).squeeze(-1)

    class BELinear(nn.Module):  # BatchEnsemble linear: shared W, per-member r (in) and s (out)
        def __init__(self, k, i, o, init_rs: str):
            super().__init__()
            self.W = nn.Linear(i, o, bias=False)
            r0 = torch.ones(k, i) if init_rs == "ones" else torch.randn(k, i).sign()
            self.r = nn.Parameter(r0)
            self.s = nn.Parameter(torch.ones(k, o))
            self.bias = nn.Parameter(torch.zeros(k, o))

        def forward(self, x):  # (B,k,i)
            return self.W(x * self.r) * self.s + self.bias

    class TabM(nn.Module):
        """TabM (Gorishniy et al., ICLR 2025): k implicit MLPs sharing weights, trained jointly."""

        def __init__(self, k=16, hidden=(256, 256), p=0.1, plr=True):
            super().__init__()
            self.k = k
            self.emb = PeriodicEmb(N_NUM) if plr else None
            first = (N_NUM * 16 if plr else N_NUM) + d_in - N_NUM
            self.layers = nn.ModuleList()
            prev = first
            for j, h in enumerate(hidden):
                self.layers.append(BELinear(k, prev, h, "random" if j == 0 else "ones"))
                prev = h
            self.drop = nn.Dropout(p)
            self.head = nn.Parameter(torch.randn(k, prev, 1) / math.sqrt(prev))
            self.head_b = nn.Parameter(torch.zeros(k, 1))

        def forward(self, x):  # returns (B,k) logits
            num, cat = x[:, :N_NUM], x[:, N_NUM:]
            if self.emb is not None:
                num = self.emb(num).flatten(1)
            h = torch.cat([num, cat], 1)[:, None].expand(-1, self.k, -1)
            for layer in self.layers:
                h = self.drop(torch.relu(layer(h)))
            return (torch.einsum("bki,kio->bko", h, self.head) + self.head_b).squeeze(-1)

    class FTT(nn.Module):
        """FT-Transformer (Gorishniy et al., 2021): one token per feature + CLS."""

        def __init__(self, d=64, layers=3, heads=4, p=0.1):
            super().__init__()
            self.cards = cards
            self.num_w = nn.Parameter(torch.randn(N_NUM, d) / math.sqrt(d))
            self.num_b = nn.Parameter(torch.zeros(N_NUM, d))
            self.cat_emb = nn.Embedding(sum(cards), d)
            self.register_buffer("offs", torch.tensor(np.cumsum([0] + cards[:-1])))
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            enc = nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.out = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

        def forward(self, x):
            num = x[:, :N_NUM, None] * self.num_w + self.num_b
            oh, idx, start = x[:, N_NUM:], [], 0
            for c in self.cards:
                idx.append(oh[:, start : start + c].argmax(1))
                start += c
            cat = self.cat_emb(torch.stack(idx, 1) + self.offs)
            t = torch.cat([self.cls.expand(len(x), -1, -1), num, cat], 1)
            return self.out(self.tf(t)[:, 0]).squeeze(-1)

    return {
        "mlp_base": lambda: MLP(False, (64, 32), 0.2),
        "mlp_plr": lambda: MLP(True),
        "tabm": lambda: TabM(),
        "ftt": lambda: FTT(),
    }[kind]()


def fit_torch(kind, X, y, Xes, yes, cards, seed):
    torch = _torch()
    from sklearn.metrics import average_precision_score

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(kind, X.shape[1], cards, torch)
    lr = {"ftt": 3e-4, "mlp_base": 1e-3}.get(kind, 1e-3)
    wd = {"ftt": 1e-5, "mlp_base": 1e-4}.get(kind, 3e-4)
    bs = 64 if kind == "mlp_base" else 256
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    pw = torch.tensor((len(y) - y.sum()) / y.sum(), dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    Xe = torch.tensor(Xes, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)

    def predict(m, A):
        m.eval()
        with torch.inference_mode():
            out = m(A)
            if out.ndim == 2:  # TabM: mean of member probabilities, back to logit
                p = torch.sigmoid(out).mean(1).clamp(1e-6, 1 - 1e-6)
                out = torch.log(p / (1 - p))
            return out.double().numpy()

    best, best_state, bad, patience = -1, None, 0, 16
    for _ in range(200):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i : i + bs]
            out = model(Xt[b])
            tgt = yt[b] if out.ndim == 1 else yt[b, None].expand_as(out)
            loss = lossf(out, tgt)  # TabM: every member gets its own loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        ap = average_precision_score(yes, predict(model, Xe))
        if ap > best + 1e-4:
            best, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return lambda A: predict(model, torch.tensor(A, dtype=torch.float32))


def fit_foundation(kind, frame, y, schema, fit_i, te_idx):
    """Pretrained tabular transformers: in-context learning on the fitting rows, no training.

    Native inputs: 6 numeric columns + 14 categoricals as integer codes (declared categorical).
    """
    from churn.features import CATEGORICAL, ENGINEERED, NUMERIC_RAW

    num = frame[NUMERIC_RAW + ENGINEERED].to_numpy(float)
    codes = [
        frame[c].map({v: i for i, v in enumerate(schema["categorical"][c])}).to_numpy(float)
        for c in CATEGORICAL
    ]
    A = np.hstack([num, np.stack(codes, 1)])
    cat_idx = list(range(num.shape[1], A.shape[1]))
    if kind == "tabpfn_v2":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        m = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,  # v2 weights: Prior Labs License (Apache 2.0 + attribution)
            categorical_features_indices=cat_idx,
            device="cpu",
            ignore_pretraining_limits=True,
        )
    else:
        from tabicl import TabICLClassifier

        m = TabICLClassifier(device="cpu", random_state=42)
    m.fit(A[fit_i], y[fit_i])
    p = np.clip(m.predict_proba(A[te_idx])[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _has_foundation() -> bool:
    try:
        import tabicl  # noqa: F401
        import tabpfn  # noqa: F401
    except ImportError:
        return False
    return True


def fit_xgb(X, y, Xes, yes, cfg, seed):
    from xgboost import XGBClassifier

    p = {k: v for k, v in cfg["xgb"].items()}
    m = XGBClassifier(**p, scale_pos_weight=(len(y) - y.sum()) / y.sum(), random_state=seed)
    m.fit(X, y, eval_set=[(Xes, yes)], verbose=False)
    return lambda A: m.predict(A, output_margin=True).astype(float)


def fit_lr(X, y, cfg):
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, y)
    return lambda A: m.decision_function(A)


KINDS = ["lr", "xgb", "mlp_base", "mlp_plr", "tabm", "ftt"]
FOUNDATION = ["tabicl", "tabpfn_v2"]  # used only if installed


def _split(rep, fold, tr_idx, y):
    from sklearn.model_selection import train_test_split

    seed = 1000 * rep + fold
    fit_i, es_i = train_test_split(tr_idx, test_size=0.15, stratify=y[tr_idx], random_state=seed)
    return seed, fit_i, es_i


def run_fold(args):
    """Trained models. Imports xgboost before torch (the other order segfaults on macOS)."""
    rep, fold, tr_idx, te_idx = args
    from churn.features import build_preprocessor

    frame, y, schema, cfg, cards = load_xy()
    seed, fit_i, es_i = _split(rep, fold, tr_idx, y)
    pre = build_preprocessor(schema).fit(frame.iloc[fit_i])
    T = lambda idx: np.asarray(pre.transform(frame.iloc[idx]), dtype=np.float32)  # noqa: E731
    X, Xes, Xte = T(fit_i), T(es_i), T(te_idx)
    yf, yes = y[fit_i], y[es_i]
    logits, secs = {}, {}
    for kind in KINDS:
        t0 = time.time()
        if kind == "lr":
            f = fit_lr(X, yf, cfg)
        elif kind == "xgb":
            f = fit_xgb(X, yf, Xes, yes, cfg, seed)
        else:
            f = fit_torch(kind, X, yf, Xes, yes, cards, seed)
        logits[kind], secs[kind] = f(Xte), time.time() - t0
    return rep, fold, logits, secs


def run_fold_foundation(args):
    """Pretrained models, in their own processes: torch must load before sklearn here."""
    import torch

    torch.set_num_threads(2)
    rep, fold, tr_idx, te_idx = args
    frame, y, schema, _cfg, _cards = load_xy()
    _seed, fit_i, _es_i = _split(rep, fold, tr_idx, y)  # same fitting rows as the trained models
    logits, secs = {}, {}
    for kind in FOUNDATION:
        t0 = time.time()
        logits[kind] = fit_foundation(kind, frame, y, schema, fit_i, te_idx)
        secs[kind] = time.time() - t0
    return rep, fold, logits, secs


BLENDS = {
    "xgb+tabm": ["xgb", "tabm"],
    "xgb+lr": ["xgb", "lr"],
    "xgb+tabm+lr": ["xgb", "tabm", "lr"],
    "xgb+tabpfn": ["xgb", "tabpfn_v2"],
    "tabpfn+tabicl": ["tabpfn_v2", "tabicl"],
    "xgb+tabpfn+tabicl": ["xgb", "tabpfn_v2", "tabicl"],
}


def main():
    from sklearn.model_selection import StratifiedKFold

    frame, y, *_ = load_xy()
    print(f"dev rows {len(y)}, churn {y.mean():.3f}", flush=True)
    jobs = []
    for rep in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2):
        skf = StratifiedKFold(5, shuffle=True, random_state=rep)
        for fold, (a, b) in enumerate(skf.split(np.zeros(len(y)), y)):
            jobs.append((rep, fold, a, b))
    import multiprocessing as mp

    from sklearn.metrics import average_precision_score, roc_auc_score

    ctx = mp.get_context("spawn")
    logits: dict = {(r, f): {} for r, f, *_ in jobs}
    secs: dict = {(r, f): {} for r, f, *_ in jobs}
    passes = [(run_fold, 12)] + ([(run_fold_foundation, 5)] if _has_foundation() else [])
    for fn, workers in passes:
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for rep, fold, lg, sc in ex.map(fn, jobs):
                logits[rep, fold] |= lg
                secs[rep, fold] |= sc
                print(f"{fn.__name__} rep {rep} fold {fold} done", flush=True)
    rows = []
    for rep, fold, _a, te_idx in jobs:
        yte, lg = y[te_idx], logits[rep, fold]
        zs = {k: (v - v.mean()) / v.std() for k, v in lg.items()}
        for name, ks in BLENDS.items():
            if all(k in lg for k in ks):
                lg[name] = sum(zs[k] for k in ks) / len(ks)
        for k, z in lg.items():
            rows.append(
                {
                    "rep": rep,
                    "fold": fold,
                    "model": k,
                    "ap": average_precision_score(yte, z),
                    "auc": roc_auc_score(yte, z),
                    "sec": secs[rep, fold].get(k, 0.0),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "reports/dl_research_folds.csv", index=False)
    piv = df.pivot_table(index=["rep", "fold"], columns="model", values="ap")
    summ = []
    for m in piv.columns:
        d = piv[m] - piv["xgb"]
        summ.append(
            {
                "model": m,
                "ap_mean": piv[m].mean(),
                "ap_std": piv[m].std(),
                "auc_mean": df[df.model == m].auc.mean(),
                "delta_vs_xgb": d.mean(),
                "delta_se": d.std() / math.sqrt(len(d)),
                "wins_vs_xgb": int((d > 0).sum()),
                "sec_per_fold": df[df.model == m].sec.mean(),
            }
        )
    s = pd.DataFrame(summ).sort_values("ap_mean", ascending=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    s.to_csv(REPO / "reports/dl_research.csv", index=False)


if __name__ == "__main__":
    main()
