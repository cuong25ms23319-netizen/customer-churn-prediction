"""Experiments E00-E04 and E07 (distilled MLP-PLR), champion selection, gate and bundle export.

Exit codes of main: 0 ok, 2 validation failed, 3 gate failed, 4 version exists.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from churn import evaluate as ev
from churn.config import REPO_ROOT, git_sha, lib_versions, load_config, load_schema
from churn.features import (
    CATEGORICAL,
    ENGINEERED,
    FEATURE_VERSION,
    MODEL_COLUMNS,
    NUMERIC_RAW,
    RAW_COLUMNS,
    build_preprocessor,
    feature_groups,
    to_model_frame,
)

log = logging.getLogger("churn.train")

EXPERIMENTS = {
    "E00": "dummy",
    "E01": "lr",
    "E02": "xgb",
    "E03": "mlp",
    "E04": "mlp",
    "E07": "mlp",  # MLP-PLR ensemble distilled from TabICL (bundle arch kind "plr_ensemble")
}
KD_EXP = "E07"
EXP_IDS_BY_MODEL = {
    "auto": ["E00", "E01", "E02", "E03", "E04"],
    "lr": ["E00", "E01"],
    "xgb": ["E00", "E02"],
    "mlp": ["E00", "E03", "E04"],
    "kd": ["E00", "E07"],
}
CANDIDATES_BY_MODEL = {
    "auto": ["E01", "E02", "E03", "E04", "E07"],
    "lr": ["E01"],
    "xgb": ["E02"],
    "mlp": ["E03", "E04"],
    "kd": ["E07"],
}


class VersionExistsError(Exception):
    pass


class TeacherError(ValueError):
    """E07 was asked for but the teacher's soft labels are missing or do not match the data."""


@dataclass
class ExperimentResult:
    exp_id: str
    model_type: str
    models: dict  # seed -> fitted model
    seeds: list[int]
    val_logits: dict  # seed -> raw validation logits, shape (n,)
    val_ap: float  # mean over seeds
    val_ap_std: float
    metrics_val: dict  # export seed, calibrated where it matters
    calibration: dict
    threshold: dict | None  # select_threshold output; None for E00
    history: dict = field(default_factory=dict)  # seed -> per-epoch curves (MLP only)
    export_seed: int = 42
    seed_eval: dict = field(default_factory=dict)  # seed -> {ap, calibration, threshold}
    arch: dict | None = None  # what build_mlp needs to rebuild the network (neural models)
    extra: dict = field(default_factory=dict)  # E07: teacher and coverage

    @property
    def model(self):
        return self.models[self.export_seed]

    @property
    def logits(self) -> np.ndarray:
        return self.val_logits[self.export_seed]


# Models


def train_dummy(X, y) -> DummyClassifier:
    return DummyClassifier(strategy="prior").fit(X, y)


def train_lr(X, y, cfg: dict) -> LogisticRegression:
    lr_cfg = cfg["lr"]
    model = LogisticRegression(
        C=lr_cfg["C"], class_weight=lr_cfg["class_weight"], max_iter=lr_cfg["max_iter"]
    )
    return model.fit(X, y)


def _xgb_params(cfg: dict, y) -> dict:
    x = dict(cfg["xgb"])
    n_pos = int(np.sum(y))
    params = {
        "n_estimators": x["n_estimators"],
        "learning_rate": x["learning_rate"],
        "max_depth": x["max_depth"],
        "subsample": x["subsample"],
        "colsample_bytree": x["colsample_bytree"],
        "eval_metric": x["eval_metric"],
        "tree_method": x["tree_method"],
        "n_jobs": x["n_jobs"],
        "scale_pos_weight": (len(y) - n_pos) / n_pos,
        "random_state": cfg["seed"],
    }
    return params | {"early_stopping_rounds": x["early_stopping_rounds"]}


def train_xgb(X, y, X_val, y_val, cfg: dict) -> XGBClassifier:
    """Early stop on validation, then refit at best_iteration + 1 with no eval set."""
    params = _xgb_params(cfg, y)
    early = XGBClassifier(**params)
    early.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
    n_best = int(early.best_iteration) + 1
    refit_params = params | {"n_estimators": n_best, "early_stopping_rounds": None}
    refit = XGBClassifier(**refit_params).fit(X, y, verbose=False)
    a = early.predict(X_val, output_margin=True, iteration_range=(0, n_best))
    b = refit.predict(X_val, output_margin=True)
    assert np.allclose(a, b, atol=1e-6), "XGB refit does not reproduce the early-stopped model"
    return refit


class PeriodicEmbedding(torch.nn.Module):
    """Periodic -> linear -> ReLU embedding of each numeric column (Gorishniy et al., 2022)."""

    def __init__(self, n: int, k: int, d: int, sigma: float):
        super().__init__()
        self.c = torch.nn.Parameter(torch.randn(n, k) * sigma)
        self.lin = torch.nn.Parameter(torch.randn(n, 2 * k, d) / math.sqrt(2 * k))
        self.b = torch.nn.Parameter(torch.zeros(n, d))

    def forward(self, x):  # (B, n) -> (B, n, d)
        v = 2 * math.pi * self.c[None] * x[..., None]
        v = torch.cat([torch.sin(v), torch.cos(v)], -1)
        return torch.relu(torch.einsum("bnk,nkd->bnd", v, self.lin) + self.b)


class PLRNet(torch.nn.Module):
    """MLP whose first `n_num` inputs (the scaled numeric columns) get periodic embeddings."""

    def __init__(self, input_dim: int, arch: dict):
        super().__init__()
        self.n_num = arch["n_num"]
        self.emb = PeriodicEmbedding(self.n_num, arch["k"], arch["d"], arch["sigma"])
        layers: list[torch.nn.Module] = []
        prev = self.n_num * arch["d"] + input_dim - self.n_num
        for width in arch["hidden"]:
            layers += [torch.nn.Linear(prev, width), torch.nn.ReLU()]
            layers.append(torch.nn.Dropout(arch["dropout"]))
            prev = width
        layers.append(torch.nn.Linear(prev, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):  # (B, input_dim) -> (B, 1) logit
        num = self.emb(x[:, : self.n_num]).flatten(1)
        return self.net(torch.cat([num, x[:, self.n_num :]], 1))


class PLREnsemble(torch.nn.Module):
    """Mean logit of independently trained PLRNets (one per seed)."""

    def __init__(self, input_dim: int, arch: dict):
        super().__init__()
        self.input_dim = input_dim
        self.members = torch.nn.ModuleList(PLRNet(input_dim, arch) for _ in range(arch["members"]))

    def forward(self, x):
        return torch.stack([m(x) for m in self.members]).mean(0)


def build_mlp(input_dim: int, arch: dict) -> torch.nn.Module:
    if arch.get("kind") == "plr_ensemble":
        return PLREnsemble(input_dim, arch)
    layers: list[torch.nn.Module] = []
    prev = input_dim
    for width in arch["hidden"]:
        layers += [torch.nn.Linear(prev, width), torch.nn.ReLU(), torch.nn.Dropout(arch["dropout"])]
        prev = width
    layers.append(torch.nn.Linear(prev, 1))
    return torch.nn.Sequential(*layers)


def train_mlp(
    X, y, X_val, y_val, cfg: dict, seed: int, pos_weight: float | None
) -> tuple[torch.nn.Module, dict]:
    m = cfg["mlp"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = build_mlp(X.shape[1], {"hidden": m["hidden"], "dropout": m["dropout"]})
    opt = torch.optim.AdamW(model.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    pw = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight else None
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(np.asarray(X, dtype=np.float32)),
        torch.from_numpy(np.asarray(y, dtype=np.float32)),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=m["batch_size"], shuffle=True, generator=gen
    )
    history = {"train_loss": [], "val_ap": [], "best_epoch": 0}
    best_ap, best_state, bad = -1.0, None, 0
    for epoch in range(m["max_epochs"]):
        model.train()
        total, count = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            count += len(xb)
        ap = float(average_precision_score(y_val, predict_logit(model, X_val)))
        history["train_loss"].append(total / count)
        history["val_ap"].append(ap)
        if ap > best_ap:
            best_ap, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history["best_epoch"] = epoch
        else:
            bad += 1
            if bad >= m["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def kd_arch(cfg: dict) -> dict:
    k = cfg["kd"]
    return {
        "kind": "plr_ensemble",
        "n_num": len(NUMERIC_RAW) + len(ENGINEERED),
        "k": k["k"],
        "d": k["d"],
        "sigma": k["sigma"],
        "hidden": list(k["hidden"]),
        "dropout": k["dropout"],
        "members": len(k["seeds"]),
    }


def load_teacher(cfg: dict) -> dict | None:
    """The teacher file named in cfg["kd"]["teacher_path"], or None when there is none."""
    kd = cfg.get("kd")
    if not kd:
        return None
    path = Path(kd["teacher_path"])
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def kd_targets(train_df, cfg: dict) -> tuple[np.ndarray, dict]:
    """Soft labels for E07: sigmoid(teacher logit); rows the teacher never scored keep 0/1.

    Raises TeacherError when fewer than cfg["kd"]["min_coverage"] of the rows have a teacher
    score (for example after a retrain merged many new customers): rerun
    scripts/distill_teacher.py.
    """
    teacher = load_teacher(cfg)
    if teacher is None:
        raise TeacherError("no teacher file: run scripts/distill_teacher.py (see its docstring)")
    logit_by_id = teacher["logit"]
    ids = train_df["customerID"].astype(str)
    t = ids.map(logit_by_id).to_numpy(dtype=float)
    known = ~np.isnan(t)
    coverage = float(known.mean())
    if coverage < cfg["kd"]["min_coverage"]:
        raise TeacherError(
            f"teacher scores cover {coverage:.1%} of the training rows "
            f"(< {cfg['kd']['min_coverage']:.0%}): rerun scripts/distill_teacher.py"
        )
    y = train_df["y"].to_numpy().astype(np.float32)
    soft = np.where(known, ev.sigmoid(np.nan_to_num(t)), y).astype(np.float32)
    info = {"teacher": teacher["teacher"], "license": teacher.get("license"), "coverage": coverage}
    return soft, info


def kd_available(train_df, cfg: dict) -> bool:
    try:
        kd_targets(train_df, cfg)
    except TeacherError:
        return False
    return True


def train_plr(X, soft, X_val, y_val, cfg: dict, seed: int) -> tuple[torch.nn.Module, dict]:
    """One MLP-PLR student: BCE against the teacher's probabilities, early stop on val AP."""
    k = cfg["kd"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = PLRNet(X.shape[1], kd_arch(cfg))
    opt = torch.optim.AdamW(model.parameters(), lr=k["lr"], weight_decay=k["weight_decay"])
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
    tt = torch.from_numpy(np.asarray(soft, dtype=np.float32))
    gen = torch.Generator().manual_seed(seed)
    history = {"train_loss": [], "val_ap": [], "best_epoch": 0}
    best_ap, best_state, bad = -1.0, None, 0
    for epoch in range(k["max_epochs"]):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        total = 0.0
        for i in range(0, len(Xt), k["batch_size"]):
            b = perm[i : i + k["batch_size"]]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(Xt[b]).squeeze(-1), tt[b]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        ap = float(average_precision_score(y_val, predict_logit(model, X_val)))
        history["train_loss"].append(total / len(Xt))
        history["val_ap"].append(ap)
        if ap > best_ap + 1e-4:
            best_ap, bad = ap, 0
            best_state = {n: v.detach().clone() for n, v in model.state_dict().items()}
            history["best_epoch"] = epoch
        else:
            bad += 1
            if bad >= k["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def train_kd(X, soft, X_val, y_val, cfg: dict) -> tuple[torch.nn.Module, dict]:
    """E07: one student per seed, served as the mean of their logits."""
    ensemble = PLREnsemble(X.shape[1], kd_arch(cfg))
    history = {}
    for slot, seed in zip(ensemble.members, cfg["kd"]["seeds"], strict=True):
        member, history[seed] = train_plr(X, soft, X_val, y_val, cfg, seed)
        slot.load_state_dict(member.state_dict())
    ensemble.eval()
    return ensemble, history


def predict_logit(model, X: np.ndarray) -> np.ndarray:
    """Raw log-odds, shape (n,), float64 — one code path for every model type."""
    X = np.asarray(X, dtype=np.float32)
    if isinstance(model, DummyClassifier):
        prior = float(model.class_prior_[1])
        return np.full(len(X), float(ev.logit(prior)), dtype=np.float64)
    if isinstance(model, LogisticRegression):
        return model.decision_function(X).astype(np.float64)
    if isinstance(model, XGBClassifier):
        return np.asarray(model.predict(X, output_margin=True), dtype=np.float64)
    if isinstance(model, torch.nn.Module):
        model.eval()
        with torch.inference_mode():
            return model(torch.from_numpy(X)).squeeze(-1).double().numpy()
    raise TypeError(f"unsupported model {type(model).__name__}")


# Experiments


def _evaluate(exp_id: str, logits: np.ndarray, y_val: np.ndarray, cfg: dict):
    """Ranking metrics on raw logits, then Platt + threshold on validation."""
    metrics = ev.ranking_metrics(y_val, logits)
    if exp_id == "E00":
        calibration = {"method": "none", "a": 1.0, "b": 0.0}
        p = ev.sigmoid(logits)
        threshold = None
        metrics |= {"precision": None, "recall": None, "f1": None}
    else:
        a, b = ev.fit_platt(logits, y_val)
        calibration = {"method": "platt", "a": a, "b": b}
        p = ev.apply_platt(logits, a, b)
        threshold = ev.select_threshold(
            y_val, p, cfg["threshold"]["min_recall"], cfg["threshold"]["min_precision"]
        )
        tm = ev.threshold_metrics(y_val, p, threshold["threshold"])
        metrics |= {k: tm[k] for k in ("precision", "recall", "f1")}
    bm = ev.brier_metrics(y_val, p)
    metrics |= {"brier_in_sample": bm["brier"], "brier_skill_in_sample": bm["brier_skill"]}
    return metrics, calibration, threshold, p


def run_experiments(
    train_df, val_df, cfg, schema, exp_ids: list[str]
) -> tuple[ColumnTransformer, dict[str, ExperimentResult]]:
    pre = build_preprocessor(schema).fit(to_model_frame(train_df))
    X = np.asarray(pre.transform(to_model_frame(train_df)), dtype=np.float32)
    X_val = np.asarray(pre.transform(to_model_frame(val_df)), dtype=np.float32)
    assert X.shape[1] == 45, f"input_dim {X.shape[1]} != 45"
    y = train_df["y"].to_numpy().astype(int)
    y_val = val_df["y"].to_numpy().astype(int)
    n_pos = int(y.sum())
    pos_weight = (len(y) - n_pos) / n_pos
    seed = cfg["seed"]

    results: dict[str, ExperimentResult] = {}
    for exp_id in exp_ids:
        model_type = EXPERIMENTS[exp_id]
        history: dict = {}
        export_seed = seed
        arch, extra = None, {}
        if exp_id == KD_EXP:
            soft, extra = kd_targets(train_df, cfg)
            ensemble, member_history = train_kd(X, soft, X_val, y_val, cfg)
            models = {seed: ensemble}
            arch = kd_arch(cfg)
            extra |= {"best_epochs": [h["best_epoch"] for h in member_history.values()]}
        elif model_type == "dummy":
            models = {seed: train_dummy(X, y)}
        elif model_type == "lr":
            models = {seed: train_lr(X, y, cfg)}
        elif model_type == "xgb":
            models = {seed: train_xgb(X, y, X_val, y_val, cfg)}
        else:
            export_seed = cfg["mlp"]["export_seed"]
            arch = {"hidden": list(cfg["mlp"]["hidden"]), "dropout": cfg["mlp"]["dropout"]}
            models = {}
            pw = pos_weight if exp_id == "E04" else None
            for s in cfg["mlp"]["seeds"]:
                models[s], history[s] = train_mlp(X, y, X_val, y_val, cfg, seed=s, pos_weight=pw)
            if export_seed not in models:
                models[export_seed], history[export_seed] = train_mlp(
                    X, y, X_val, y_val, cfg, seed=export_seed, pos_weight=pw
                )
        logits = {s: predict_logit(m, X_val) for s, m in models.items()}
        seed_eval = {}
        for s, lg in logits.items():
            m_s, cal_s, thr_s, _ = _evaluate(exp_id, lg, y_val, cfg)
            seed_eval[s] = {
                "ap": m_s["ap"],
                "metrics": m_s,
                "calibration": cal_s,
                "threshold": thr_s,
            }
        aps = [seed_eval[s]["ap"] for s in sorted(seed_eval)]
        metrics = seed_eval[export_seed]["metrics"]
        calibration = seed_eval[export_seed]["calibration"]
        threshold = seed_eval[export_seed]["threshold"]
        results[exp_id] = ExperimentResult(
            exp_id=exp_id,
            model_type=model_type,
            models=models,
            seeds=sorted(models),
            val_logits=logits,
            val_ap=float(np.mean(aps)),
            val_ap_std=float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0,
            metrics_val=metrics,
            calibration=calibration,
            threshold=threshold,
            history=history,
            export_seed=export_seed,
            seed_eval=seed_eval,
            arch=arch,
            extra=extra,
        )
        log.info("%s %s val AP %.4f", exp_id, model_type, results[exp_id].val_ap)
    return pre, results


def select_champion(
    results: dict, model: str = "auto", tie_margin: float = 0.01, production: str | None = None
) -> str:
    """Pick the experiment to export.

    `production` (configs: selection.production) names the experiment chosen by the 10-fold CV
    study (reports/distillation.md); with model="auto" it is exported whenever it was trained,
    and the others are baselines. Without it the rule is: best validation AP, simplest model
    within `tie_margin` wins. One 1,056-row validation split cannot rank models 0.01 AP apart,
    which is why the CV study decides and not this rule.
    """
    candidates = [e for e in CANDIDATES_BY_MODEL[model] if e in results]
    if not candidates:
        raise ValueError(f"no candidate experiments for model={model}")
    if model == "auto" and production in candidates:
        return production
    if model in ("lr", "xgb", "kd"):
        return candidates[0]
    best = max(results[e].val_ap for e in candidates)
    # Experiment ids are already ordered simplest first: LR < XGB < MLP, E03 before E04.
    for exp_id in sorted(candidates):
        if results[exp_id].val_ap >= best - tie_margin:
            return exp_id
    raise AssertionError("unreachable")


def feature_ablation(train_df, val_df, cfg, schema) -> dict:
    """LR and XGB with and without the 3 engineered features; paired bootstrap delta AP."""
    y = train_df["y"].to_numpy().astype(int)
    y_val = val_df["y"].to_numpy().astype(int)
    out = {}
    logits = {}
    for engineered in (True, False):
        pre = build_preprocessor(schema, engineered=engineered).fit(to_model_frame(train_df))
        X = np.asarray(pre.transform(to_model_frame(train_df)), dtype=np.float32)
        X_val = np.asarray(pre.transform(to_model_frame(val_df)), dtype=np.float32)
        logits[("lr", engineered)] = predict_logit(train_lr(X, y, cfg), X_val)
        logits[("xgb", engineered)] = predict_logit(train_xgb(X, y, X_val, y_val, cfg), X_val)
        out[f"input_dim_{'eng' if engineered else 'raw'}"] = X.shape[1]
    b = cfg["bootstrap"]
    for name in ("lr", "xgb"):
        point, lo, hi = ev.paired_bootstrap_delta(
            y_val,
            logits[(name, True)],
            logits[(name, False)],
            ev._ap,
            n_boot=b["n_boot"],
            seed=b["seed"],
        )
        out[name] = {
            "ap_engineered": ev._ap(y_val, logits[(name, True)]),
            "ap_raw": ev._ap(y_val, logits[(name, False)]),
            "delta": point,
            "lo": lo,
            "hi": hi,
            "measurable_gain": bool(lo > 0),
        }
    return out


# Bundle export


@dataclass
class TrainOutput:
    path: Path
    preprocessor: ColumnTransformer
    results: dict
    champion: str
    metadata: dict


def _golden(val_df: pd.DataFrame) -> list[dict]:
    rows = val_df.sort_values("customerID").head(5)
    golden = []
    for _, r in rows.iterrows():
        item = {c: r[c] for c in RAW_COLUMNS}
        item["tenure"] = int(item["tenure"])
        item["MonthlyCharges"] = float(item["MonthlyCharges"])
        item["TotalCharges"] = float(item["TotalCharges"])
        for c in CATEGORICAL:
            item[c] = str(item[c])
        golden.append(item)
    return golden


def _write_candidates(out_dir: Path, results: dict, cfg: dict) -> None:
    from churn.bundle import save_model

    for res in results.values():
        for seed in res.seeds:
            name = res.exp_id if len(res.seeds) == 1 else f"{res.exp_id}_seed{seed}"
            cdir = out_dir / "candidates" / name
            cdir.mkdir(parents=True, exist_ok=True)
            calibration = res.seed_eval[seed]["calibration"]
            threshold = res.seed_eval[seed]["threshold"]
            p = ev.apply_platt(res.val_logits[seed], calibration["a"], calibration["b"])
            t = threshold["threshold"] if threshold else None
            save_model(cdir, res.models[seed], res.model_type)
            arch = res.arch
            (cdir / "candidate.json").write_text(
                json.dumps(
                    {
                        "experiment_id": res.exp_id,
                        "model_type": res.model_type,
                        "seed": seed,
                        "arch": arch,
                        "calibration": calibration,
                        "threshold": t,
                        "threshold_high": ev.threshold_high(p, t) if t is not None else None,
                    },
                    indent=2,
                )
                + "\n"
            )


def train_and_package(
    train_df,
    val_df,
    cfg,
    schema,
    version: str,
    models_root: Path,
    model: str = "auto",
    force: bool = False,
    mlflow_run_id: str | None = None,
    keep_candidates: bool = False,
) -> TrainOutput:
    from churn.bundle import Bundle, predict_proba, save_bundle
    from churn.drift import build_reference

    out_dir = Path(models_root) / version
    if out_dir.exists() and not force:
        raise VersionExistsError(f"{out_dir} exists; pass --force to overwrite")
    exp_ids = list(EXP_IDS_BY_MODEL[model])
    if model == "auto":
        if kd_available(train_df, cfg):
            exp_ids.append(KD_EXP)
        elif cfg.get("kd"):
            log.warning("E07 skipped: teacher scores missing or stale (scripts/distill_teacher.py)")
    pre, results = run_experiments(train_df, val_df, cfg, schema, exp_ids)
    champ_id = select_champion(
        results, model, cfg["selection"]["tie_margin"], cfg["selection"].get("production")
    )
    champ = results[champ_id]
    ev.check_gate(champ.metrics_val, cfg)

    cal = champ.calibration
    p_val = ev.apply_platt(champ.logits, cal["a"], cal["b"])
    thr = champ.threshold
    X_train = np.asarray(pre.transform(to_model_frame(train_df)), dtype=np.float32)
    rng = np.random.default_rng(cfg["background"]["seed"])
    n_bg = min(cfg["background"]["n"], len(X_train))
    background = X_train[rng.choice(len(X_train), n_bg, replace=False)]
    feature_names = [str(n) for n in pre.get_feature_names_out()]
    arch = champ.arch
    metrics_keys = ["ap", "roc_auc", "brier_in_sample", "precision", "recall", "f1"]
    metrics_keys += ["recall_at_10", "lift_at_10"]
    p75 = float(np.quantile(train_df["MonthlyCharges"], 0.75))
    metadata = {
        "bundle_format": 1,
        "version": version,
        "model_type": champ.model_type,
        "experiment_id": champ_id,
        "feature_version": FEATURE_VERSION,
        "input_dim": len(feature_names),
        "raw_columns": list(RAW_COLUMNS),
        "model_columns": list(MODEL_COLUMNS),
        "feature_names": feature_names,
        "feature_groups": feature_groups(pre),
        "categories": {c: list(schema["categorical"][c]) for c in CATEGORICAL},
        "arch": arch,
        "calibration": cal,
        "threshold": thr["threshold"],
        "threshold_high": ev.threshold_high(p_val, thr["threshold"]),
        "threshold_rule": thr["rule"],
        "threshold_interval": (
            [thr["t_lo"], thr["t_hi"]] if thr["rule"] == "constrained_f1" else None
        ),
        "rule_params": {"monthly_charges_p75": p75},
        "metrics_val": {k: champ.metrics_val[k] for k in metrics_keys},
        "golden": [],
        "lib_versions": lib_versions(),
        "git_sha": git_sha(),
        "mlflow_run_id": mlflow_run_id,
        "split_id": cfg["split"]["id"],
        "seed": cfg["seed"],
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if champ.extra:
        metadata["distillation"] = champ.extra
    golden_inputs = _golden(val_df)
    tmp_bundle = Bundle(pre, champ.model, champ.model_type, metadata, background, version)
    scores = predict_proba(tmp_bundle, pd.DataFrame(golden_inputs))
    metadata["golden"] = [
        {"input": g, "churn_score": float(s)} for g, s in zip(golden_inputs, scores, strict=True)
    ]
    reference = build_reference(train_df, p_val, schema)
    path = save_bundle(out_dir, pre, champ.model, champ.model_type, metadata, background, reference)
    if keep_candidates:
        _write_candidates(path, results, cfg)
    return TrainOutput(path, pre, results, champ_id, metadata)


def build_bundle(
    train_df,
    val_df,
    cfg,
    schema,
    version: str,
    models_root: Path,
    model: str = "auto",
    force: bool = False,
    mlflow_run_id: str | None = None,
    keep_candidates: bool = False,
) -> Path:
    return train_and_package(
        train_df,
        val_df,
        cfg,
        schema,
        version,
        models_root,
        model,
        force,
        mlflow_run_id,
        keep_candidates,
    ).path


# Reports


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def write_reports(out: TrainOutput, train_df, val_df, cfg, schema, reports_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from churn.bundle import Bundle, predict_proba
    from churn.explain import global_importance

    reports_dir = Path(reports_dir)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    rows = []
    for res in out.results.values():
        m = res.metrics_val
        rows.append(
            {
                "experiment_id": res.exp_id,
                "model_type": res.model_type,
                "n_seeds": len(res.seeds),
                "ap": res.val_ap,
                "ap_std": res.val_ap_std,
                "ap_export_seed": m["ap"],
                "roc_auc": m["roc_auc"],
                "brier_in_sample": m["brier_in_sample"],
                "brier_skill_in_sample": m["brier_skill_in_sample"],
                "threshold": res.threshold["threshold"] if res.threshold else None,
                "threshold_rule": res.threshold["rule"] if res.threshold else None,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "recall_at_10": m["recall_at_10"],
                "lift_at_10": m["lift_at_10"],
                "champion": res.exp_id == out.champion,
            }
        )
    pd.DataFrame(rows).to_csv(reports_dir / "experiments.csv", index=False, float_format="%.6f")
    meta = out.metadata
    summary = {
        "split": "validation",
        "note": "Validation metrics; Brier is in-sample (Platt fitted on the same split).",
        "version": meta["version"],
        "champion": out.champion,
        "model_type": meta["model_type"],
        "threshold": meta["threshold"],
        "threshold_high": meta["threshold_high"],
        "threshold_rule": meta["threshold_rule"],
        "threshold_interval": meta["threshold_interval"],
        "calibration": meta["calibration"],
        "git_sha": meta["git_sha"],
        "experiments": {r["experiment_id"]: r for r in rows},
    }
    (reports_dir / "metrics_val.json").write_text(json.dumps(summary, indent=2) + "\n")

    abl = feature_ablation(train_df, val_df, cfg, schema)
    lines = [
        "# Feature ablation (validation)",
        "",
        "Engineered features (`total_services`, `support_services`, `charge_ratio`) vs raw only "
        f"({abl['input_dim_eng']} vs {abl['input_dim_raw']} inputs). Delta AP with a paired "
        f"bootstrap 95% CI (n_boot = {cfg['bootstrap']['n_boot']}). This is an ablation, not a "
        'proof; "no measurable gain" is an accepted result.',
        "",
        "| model | AP engineered | AP raw | delta AP | 95% CI | verdict |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in ("lr", "xgb"):
        a = abl[name]
        verdict = "measurable gain" if a["measurable_gain"] else "no measurable gain"
        lines.append(
            f"| {name} | {a['ap_engineered']:.4f} | {a['ap_raw']:.4f} | {a['delta']:+.4f} | "
            f"[{a['lo']:+.4f}, {a['hi']:+.4f}] | {verdict} |"
        )
    (reports_dir / "feature_ablation.md").write_text("\n".join(lines) + "\n")

    champ = out.results[out.champion]
    bundle = Bundle(
        out.preprocessor,
        champ.model,
        champ.model_type,
        meta,
        np.load(out.path / "background.npy"),
        meta["version"],
    )
    p_val = predict_proba(bundle, val_df)
    fair = ev.fairness_gaps(
        val_df["y"].to_numpy(),
        p_val,
        val_df[["gender", "SeniorCitizen"]],
        meta["threshold"],
        n_boot=cfg["bootstrap"]["n_boot"],
        seed=cfg["bootstrap"]["seed"],
    )
    (reports_dir / "fairness_val.md").write_text(
        ev.fairness_markdown(
            fair,
            "Fairness on validation (exploratory)",
            f"Champion {out.champion}, threshold {meta['threshold']:.4f}, n = {len(val_df)}. "
            "Gaps are first group minus second. Exploratory only: the pooled table is produced "
            "once with the test run.",
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for exp_id in ("E03", "E04"):
        res = out.results.get(exp_id)
        if not res:
            continue
        for seed, h in res.history.items():
            axes[0].plot(h["train_loss"], label=f"{exp_id} seed {seed}")
            axes[1].plot(h["val_ap"], label=f"{exp_id} seed {seed}")
    axes[0].set(title="MLP train loss", xlabel="epoch")
    axes[1].set(title="MLP validation AP", xlabel="epoch")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(reports_dir / "figures/mlp_learning_curve.png", dpi=120)
    plt.close(fig)

    imp = global_importance(bundle, val_df).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(imp.index, imp.to_numpy())
    ax.set(title=f"Mean |SHAP| (log-odds), {out.champion} on validation", xlabel="mean |SHAP|")
    fig.tight_layout()
    fig.savefig(reports_dir / "figures/shap_global.png", dpi=120)
    plt.close(fig)


# MLflow logging


def _log_mlflow(out: TrainOutput, cfg: dict, model: str) -> str | None:
    import mlflow

    mlflow.set_experiment("churn")
    common = {"split_id": cfg["split"]["id"], "git_sha": git_sha(), "model_arg": model}
    champion_run = None
    for res in out.results.values():
        for seed in res.seeds:
            name = res.exp_id if len(res.seeds) == 1 else f"{res.exp_id}_seed{seed}"
            with mlflow.start_run(run_name=name) as run:
                mlflow.log_params(
                    common | {"experiment_id": res.exp_id, "model_type": res.model_type}
                )
                mlflow.log_param("seed", seed)
                section = "kd" if res.exp_id == KD_EXP else res.model_type
                if section in cfg:
                    mlflow.log_params({f"{section}.{k}": v for k, v in cfg[section].items()})
                mlflow.log_metric("val_ap", res.seed_eval[seed]["ap"])
                if seed == res.export_seed:
                    mlflow.log_metrics(
                        {f"val_{k}": v for k, v in res.metrics_val.items() if v is not None}
                    )
                for epoch, (loss, vap) in enumerate(
                    zip(
                        res.history.get(seed, {}).get("train_loss", []),
                        res.history.get(seed, {}).get("val_ap", []),
                        strict=True,
                    )
                ):
                    mlflow.log_metrics({"train_loss": loss, "epoch_val_ap": vap}, step=epoch)
                if res.exp_id == out.champion and seed == res.export_seed:
                    champion_run = run.info.run_id
    with mlflow.start_run(run_name="summary"):
        mlflow.log_params(common | {"champion": out.champion})
        for res in out.results.values():
            mlflow.log_metrics(
                {
                    f"{res.exp_id}_val_ap_mean": res.val_ap,
                    f"{res.exp_id}_val_ap_std": res.val_ap_std,
                }
            )
    return champion_run


def _log_full_artifacts(run_id: str | None, bundle_dir: Path, val_df, reports_dir: Path) -> None:
    """Attach the model card, plots and reports to the champion run (see churn.artifacts)."""
    import tempfile

    from churn import artifacts
    from churn.config import REPO_ROOT

    if run_id is None:
        return
    manifest = REPO_ROOT / "data/manifest.json"
    sha = json.loads(manifest.read_text())["sha256"] if manifest.exists() else None
    with tempfile.TemporaryDirectory() as tmp:
        artifacts.stage(bundle_dir, Path(tmp), reports_dir=reports_dir, val_df=val_df)
        artifacts.log_to_run(run_id, Path(tmp), sha)


# Command line


def main(argv: list[str] | None = None) -> int:
    from churn.data import DataValidationError, clean, load_raw, load_split, make_split, validate

    parser = argparse.ArgumentParser(description="Train churn models and export a bundle")
    parser.add_argument("--config", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--model", default="auto", choices=["auto", "lr", "xgb", "mlp", "kd"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args(argv)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(message)s")

    cfg = load_config(Path(args.config))
    schema = load_schema()
    models_root = Path(os.environ.get("MODELS_ROOT", "models"))
    if (models_root / args.version).exists() and not args.force:
        print(f"{models_root / args.version} exists; pass --force", file=sys.stderr)
        return 4
    try:
        raw = load_raw(Path(cfg["data"]["csv"]))
        validate(raw, schema, strict=True)
    except DataValidationError as exc:
        print(exc, file=sys.stderr)
        return 2
    df = clean(raw)
    split_path = Path(cfg["split"]["path"])
    if not split_path.exists():
        make_split(df, seed=cfg["seed"], out=split_path)
        log.info("wrote %s", split_path)
    train_df, val_df, _ = load_split(df, split_path)

    try:
        out = train_and_package(
            train_df,
            val_df,
            cfg,
            schema,
            args.version,
            models_root,
            args.model,
            force=args.force,
            keep_candidates=(args.model == "auto"),
        )
    except ev.GateError as exc:
        print(exc, file=sys.stderr)
        return 3
    except VersionExistsError as exc:
        print(exc, file=sys.stderr)
        return 4
    except TeacherError as exc:
        print(exc, file=sys.stderr)
        return 2

    if args.model == "auto":  # before MLflow logging, so the reports go into the run
        write_reports(out, train_df, val_df, cfg, schema, Path(args.reports_dir))

    use_mlflow = bool(os.environ.get("MLFLOW_TRACKING_URI")) and not args.no_mlflow
    if use_mlflow:
        run_id = _log_mlflow(out, cfg, args.model)
        meta_path = out.path / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["mlflow_run_id"] = run_id
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        import mlflow

        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifacts(str(out.path), artifact_path="bundle")
        _log_full_artifacts(run_id, out.path, val_df, Path(args.reports_dir))
        from churn import registry

        mv = registry.register(out.path, run_id)
        registry.set_alias("challenger", mv.version, f"trained {args.version}")
        print(f"registered {registry.MODEL_NAME} version {mv.version} as challenger")

    for res in out.results.values():
        print(
            f"{res.exp_id} {res.model_type:5s} val AP {res.val_ap:.4f} "
            f"(+/- {res.val_ap_std:.4f}) ROC-AUC {res.metrics_val['roc_auc']:.4f}"
        )
    m = out.metadata
    print(
        f"champion {out.champion} ({m['model_type']}) threshold {m['threshold']:.4f} "
        f"({m['threshold_rule']}) high {m['threshold_high']:.4f} -> {out.path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
