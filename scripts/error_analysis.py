"""Why do all models stop near AP 0.67? Error overlap, segments, learning curves, call budgets.

Same 10 folds (2 x stratified 5-fold on train + validation) as scripts/distill_benchmark.py; the
locked test split is never loaded. Nothing here changes a model or a threshold.

    make error-analysis     # about 5 minutes on a laptop

Stages (run in this order by the make target):

    predict   logistic regression and tuned XGBoost per fold -> reports/error_analysis_oof.npz
              (per-customer scores; not committed)
    curves    AP against the share of training rows used -> reports/learning_curves.csv
    report    reports/error_analysis.md, the CSV tables and reports/figures/error_*.png

Scores for the other three models are read from caches written by earlier studies:
reports/supcon_kd_oof.npz (`kd` = the E07 method, `hard` = the same nets on 0/1 labels) and
reports/distillation_teacher_cv.npz (TabICL fit on the fold's training rows).

A model "flags" the customers it ranks highest in a fold, as many as the churn rate of that
fold's training rows predicts. Every model then flags the same number, so errors are comparable,
and no label of the scored fold is used to place the cut.
"""

# ruff: noqa: E501  (the report stage holds long lines of markdown text)
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
OOF = REPO / "reports/error_analysis_oof.npz"
SUPCON = REPO / "reports/supcon_kd_oof.npz"
TEACHER = REPO / "reports/distillation_teacher_cv.npz"
FIG = REPO / "reports/figures"

MODELS = {
    "lr": "Logistic regression",
    "xgb_tuned": "XGBoost, tuned",
    "hard": "MLP-PLR x5, 0/1 labels",
    "kd": "MLP-PLR x5, distilled (v5)",
    "tabicl": "TabICL (teacher)",
}
BUDGETS = [0.01, 0.05, 0.10, 0.15, 0.20, 0.30]
FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
CURVE_MODELS = {"lr": "Logistic regression", "xgb": "XGBoost", "mlp_plr": "MLP-PLR, 0/1 labels"}
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


# ------------------------------------------------------------------ data
def load_dev():
    """Train + validation rows in the order every benchmark uses, with the audit columns."""
    from churn.config import load_config, load_schema
    from churn.data import clean, load_raw, load_split
    from churn.features import to_model_frame

    cfg = load_config(REPO / "configs/train.yaml")
    schema = load_schema(REPO / "configs/schema.yaml")
    df = clean(load_raw(REPO / cfg["data"]["csv"]))
    tr, va, _test_unused = load_split(df, REPO / cfg["split"]["path"])
    dev = pd.concat([tr, va], ignore_index=True)
    return dev, to_model_frame(dev), dev["y"].to_numpy().astype(int), schema, cfg


# ------------------------------------------------------------------ stage: predict
def predict_fold(job):
    import dl_benchmark as base
    import xgboost  # noqa: F401  before torch (macOS OpenMP)
    from distill_benchmark import XGB_GRID
    from sklearn.metrics import average_precision_score
    from xgboost import XGBClassifier

    from churn.features import build_preprocessor

    rep, fold, _tr, te, fit_i, es_i, seed = job
    frame, y, schema, cfg, _cards = base.load_xy()
    pre = build_preprocessor(schema).fit(frame.iloc[fit_i])
    X, Xes, Xte = (
        np.asarray(pre.transform(frame.iloc[r]), dtype=np.float32) for r in (fit_i, es_i, te)
    )
    best_ap, best = -1.0, None
    for g in XGB_GRID:  # the tuned arm of distill_benchmark.py: picked on the early-stopping slice
        params = dict(cfg["xgb"]) | {"learning_rate": 0.02, "n_estimators": 2000} | g
        m = XGBClassifier(**params, scale_pos_weight=1.0, random_state=seed)
        m.fit(X, y[fit_i], eval_set=[(Xes, y[es_i])], verbose=False)
        ap = average_precision_score(y[es_i], m.predict(Xes, output_margin=True))
        if ap > best_ap:
            best_ap, best = ap, m.predict(Xte, output_margin=True).astype(float)
    key = f"r{rep}f{fold}"
    return {
        f"{key}_xgb_tuned": best,
        f"{key}_lr": base.fit_lr(X, y[fit_i], cfg)(Xte),
        f"{key}_rows": te,
    }


def stage_predict() -> None:
    from distill_benchmark import fold_indices

    _dev, _frame, y, *_ = load_dev()
    out = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for part in ex.map(predict_fold, list(fold_indices(y))):
            out |= part
    np.savez_compressed(OOF, **out)
    print(f"wrote {OOF}")


def load_scores(y):
    """One row per (rep, fold, customer) with every model's score."""
    from distill_benchmark import fold_indices

    mine, sup, tea = np.load(OOF), np.load(SUPCON), np.load(TEACHER)
    parts = []
    for rep, fold, tr, te, *_ in fold_indices(y):
        key = f"r{rep}f{fold}"
        if not (np.array_equal(mine[f"{key}_rows"], te) and np.array_equal(sup[f"{key}_y"], y[te])):
            sys.exit(f"{key}: cached predictions are not aligned with the folds; rerun the caches")
        part = pd.DataFrame({"rep": rep, "fold": fold, "row": te, "y": y[te]})
        part["lr"], part["xgb_tuned"] = mine[f"{key}_lr"], mine[f"{key}_xgb_tuned"]
        part["hard"], part["kd"], part["tabicl"] = (
            sup[f"{key}_hard"],
            sup[f"{key}_kd"],
            tea[f"{key}_te"],
        )
        part["n_flag"] = int(round(y[tr].mean() * len(te)))  # churn rate of the training rows
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ stage: curves
def curve_fold(job):
    import dl_benchmark as base
    import xgboost  # noqa: F401  before torch (macOS OpenMP)
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    from churn.features import build_preprocessor

    rep, fold, _tr, te, fit_i, es_i, seed = job
    frame, y, schema, cfg, cards = base.load_xy()
    rows = []
    for frac in FRACTIONS:
        sub = fit_i
        if frac < 1:
            sub, _ = train_test_split(fit_i, train_size=frac, stratify=y[fit_i], random_state=seed)
        pre = build_preprocessor(schema).fit(frame.iloc[sub])
        X, Xes, Xte = (
            np.asarray(pre.transform(frame.iloc[r]), dtype=np.float32) for r in (sub, es_i, te)
        )
        fits = {
            "lr": base.fit_lr(X, y[sub], cfg),
            "xgb": base.fit_xgb(X, y[sub], Xes, y[es_i], cfg, seed),
            "mlp_plr": base.fit_torch("mlp_plr", X, y[sub], Xes, y[es_i], cards, seed),
        }
        for name, f in fits.items():
            rows.append(
                {
                    "rep": rep,
                    "fold": fold,
                    "model": name,
                    "fraction": frac,
                    "n_train": len(sub),
                    "ap_train": average_precision_score(y[sub], f(X)),
                    "ap": average_precision_score(y[te], f(Xte)),
                    "auc": roc_auc_score(y[te], f(Xte)),
                }
            )
    return rows


def stage_curves() -> None:
    from distill_benchmark import fold_indices

    _dev, _frame, y, *_ = load_dev()
    with ProcessPoolExecutor(max_workers=10) as ex:
        df = pd.DataFrame(sum(ex.map(curve_fold, list(fold_indices(y))), []))
    df.to_csv(REPO / "reports/learning_curves.csv", index=False, float_format="%.6f")
    print(df.groupby(["model", "fraction"])[["ap_train", "ap"]].mean().round(4))


# ------------------------------------------------------------------ analysis
def flags(s: pd.DataFrame, model: str) -> pd.Series:
    """True for the n_flag highest-scored customers of each fold."""
    rank = s.groupby(["rep", "fold"])[model].rank(ascending=False, method="first")
    return rank <= s["n_flag"]


def top(s: pd.DataFrame, model: str, share: float) -> pd.Series:
    g = s.groupby(["rep", "fold"])[model]
    return g.rank(ascending=False, method="first") <= np.round(g.transform("size") * share)


def fold_metrics(s):
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    for (rep, fold), g in s.groupby(["rep", "fold"]):
        for m in MODELS:
            rows.append(
                {
                    "rep": rep,
                    "fold": fold,
                    "model": m,
                    "ap": average_precision_score(g["y"], g[m]),
                    "auc": roc_auc_score(g["y"], g[m]),
                }
            )
    return pd.DataFrame(rows)


def pair_table(s):
    """Per pair of models, averaged over the 10 folds."""
    from scipy.stats import spearmanr

    wrong = {m: flags(s, m) != (s["y"] == 1) for m in MODELS}
    top10 = {m: top(s, m, 0.10) for m in MODELS}
    names, rows = list(MODELS), []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            per = []
            for _, idx in s.groupby(["rep", "fold"]).groups.items():
                g = s.loc[idx]
                wa, wb, ta, tb = wrong[a][idx], wrong[b][idx], top10[a][idx], top10[b][idx]
                per.append(
                    {
                        "spearman": spearmanr(g[a], g[b]).statistic,
                        "top10_overlap": (ta & tb).sum() / ta.sum(),
                        "error_jaccard": (wa & wb).sum() / (wa | wb).sum(),
                        "both_wrong": (wa & wb).mean(),
                        "only_a_wrong": (wa & ~wb).mean(),
                        "only_b_wrong": (~wa & wb).mean(),
                        "both_right": (~wa & ~wb).mean(),
                    }
                )
            rows.append({"model_a": a, "model_b": b} | pd.DataFrame(per).mean().to_dict())
    return pd.DataFrame(rows)


def consensus(s):
    """How many customers are wrong for every model, and how many only for some."""
    wrong = pd.DataFrame({m: flags(s, m) != (s["y"] == 1) for m in MODELS})
    n_wrong = wrong.sum(axis=1)
    churn = s["y"] == 1
    best_single = min(wrong[m].mean() for m in MODELS)
    return {
        "all_wrong": (n_wrong == len(MODELS)).mean(),
        "none_wrong": (n_wrong == 0).mean(),
        "some_wrong": ((n_wrong > 0) & (n_wrong < len(MODELS))).mean(),
        "best_single_error": best_single,
        "churn_missed_by_all": (n_wrong[churn] == len(MODELS)).mean(),
        "churn_found_by_all": (n_wrong[churn] == 0).mean(),
        "stay_flagged_by_all": (n_wrong[~churn] == len(MODELS)).mean(),
        "n_wrong": n_wrong,
    }


def segment_table(s, dev):
    """Recall, precision and false-positive rate by segment, pooled over the 10 folds."""
    from sklearn.metrics import roc_auc_score

    d = dev.iloc[s["row"]].reset_index(drop=True)
    services = d[[c for c in dev.columns if c in SERVICE_COLS]].eq("Yes").sum(axis=1)
    seg = {
        "tenure": pd.cut(
            d["tenure"],
            [-1, 3, 6, 12, 24, 48, 72],
            labels=["0-3", "4-6", "7-12", "13-24", "25-48", "49-72"],
        ),
        "Contract": d["Contract"],
        "InternetService": d["InternetService"],
        "PaymentMethod": d["PaymentMethod"],
        "TechSupport": d["TechSupport"],
        "OnlineSecurity": d["OnlineSecurity"],
        "PaperlessBilling": d["PaperlessBilling"],
        "SeniorCitizen": d["SeniorCitizen"].map({0: "No", 1: "Yes"}),
        "MonthlyCharges quartile": pd.qcut(d["MonthlyCharges"], 4, labels=["Q1", "Q2", "Q3", "Q4"]),
        "services (Yes count)": pd.cut(
            services, [-1, 1, 3, 5, 9], labels=["0-1", "2-3", "4-5", "6+"]
        ),
    }
    y = s["y"].to_numpy() == 1
    rows = []
    for name, col in seg.items():
        levels = col.cat.categories if hasattr(col, "cat") else sorted(pd.unique(col.dropna()))
        for level in levels:
            mask = (col == level).to_numpy()
            row = {
                "segment": name,
                "level": str(level),
                "n": int(mask.sum() / 2),
                "churners": int((mask & y).sum() / 2),
                "churn_rate": y[mask].mean(),
            }
            for m in ("xgb_tuned", "kd"):
                f = flags(s, m).to_numpy()
                row[f"{m}_recall"] = (f & y & mask).sum() / max((y & mask).sum(), 1)
                row[f"{m}_precision"] = (f & y & mask).sum() / max((f & mask).sum(), 1)
                row[f"{m}_fpr"] = (f & ~y & mask).sum() / max((~y & mask).sum(), 1)
                both = 0 < y[mask].sum() < mask.sum()
                # scores of different folds are pooled: models differ slightly between folds
                row[f"{m}_auc"] = roc_auc_score(y[mask], s.loc[mask, m]) if both else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def duplicates(dev, frame):
    """Customers whose 17 input fields are identical, and how often their labels disagree."""
    cols = [c for c in dev.columns if c in INPUT_COLS]
    g = dev.groupby(cols, observed=True)["y"].agg(["size", "mean"])
    multi = g[g["size"] > 1]
    mixed = multi[(multi["mean"] > 0) & (multi["mean"] < 1)]
    return {
        "fields": len(cols),
        "rows": len(dev),
        "profiles": len(g),
        "rows_in_repeated": int(multi["size"].sum()),
        "repeated_profiles": len(multi),
        "rows_in_mixed": int(mixed["size"].sum()),
        "mixed_profiles": len(mixed),
    }


INPUT_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def hard_churners(s, dev):
    """Churners that every model ranks in the lower half of their fold, against other churners."""
    pct = pd.DataFrame({m: s.groupby(["rep", "fold"])[m].rank(pct=True) for m in MODELS})
    churn = s["y"] == 1
    low = churn & (pct.max(axis=1) < 0.5)
    d = dev.iloc[s["row"]].reset_index(drop=True)
    stay = ~churn

    def profile(mask):
        x = d[mask.to_numpy()]
        return {
            "n": int(mask.sum() / 2),
            "month_to_month": (x["Contract"] == "Month-to-month").mean(),
            "fiber": (x["InternetService"] == "Fiber optic").mean(),
            "tenure_median": x["tenure"].median(),
            "monthly_median": x["MonthlyCharges"].median(),
        }

    return {
        "share_of_churners": low.sum() / churn.sum(),
        "hidden": profile(low),
        "other_churners": profile(churn & ~low),
        "stayers": profile(stay),
    }


def budget_table(s):
    """Churners found when only the top share of each fold can be called; mean of the 10 folds."""
    from distill_benchmark import corrected

    rows, per_fold = [], {}
    for share in BUDGETS:
        for m in MODELS:
            t = top(s, m, share)
            g = (
                pd.DataFrame(
                    {
                        "rep": s["rep"],
                        "fold": s["fold"],
                        "t": t,
                        "hit": t & (s["y"] == 1),
                        "y": s["y"],
                    }
                )
                .groupby(["rep", "fold"])
                .sum()
            )
            per_fold[share, m] = g["hit"]
            rows.append(
                {
                    "budget": share,
                    "model": m,
                    "called": g["t"].mean(),
                    "churners_found": g["hit"].mean(),
                    "precision": (g["hit"] / g["t"]).mean(),
                    "recall": (g["hit"] / g["y"]).mean(),
                    "lift": (
                        (g["hit"] / g["t"]) / (g["y"] / s.groupby(["rep", "fold"]).size())
                    ).mean(),
                }
            )
    df = pd.DataFrame(rows)
    for share in BUDGETS:  # the v5 method against tuned XGBoost, same folds
        c = corrected(per_fold[share, "kd"] - per_fold[share, "xgb_tuned"])
        sel = (df["budget"] == share) & (df["model"] == "kd")
        df.loc[sel, ["vs_xgb", "vs_xgb_lo", "vs_xgb_hi", "vs_xgb_wins"]] = [
            c["mean"],
            c["lo"],
            c["hi"],
            c["wins"],
        ]
    return df


# ------------------------------------------------------------------ figures
def figures(pairs, cons, curves, budget) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    names = list(MODELS)
    short = ["LR", "XGBoost", "MLP 0/1", "v5 (KD)", "TabICL"]

    def matrix(col):
        a = np.eye(len(names))
        for r in pairs.itertuples():
            i, j = names.index(r.model_a), names.index(r.model_b)
            a[i, j] = a[j, i] = getattr(r, col)
        return a

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, col, title in zip(
        axes,
        ["spearman", "error_jaccard"],
        ["Rank correlation of scores (Spearman)", "Share of errors in common (Jaccard)"],
        strict=True,
    ):
        a = matrix(col)
        ax.imshow(a, cmap="Blues", vmin=0.5, vmax=1.0)
        ax.set_xticks(range(len(names)), short, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), short)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(
                    j,
                    i,
                    f"{a[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if a[i, j] > 0.8 else INK,
                    fontsize=9,
                )
        ax.set_title(title, loc="left", fontsize=11)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle(
        "The five models rank customers almost the same way", x=0.02, ha="left", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(FIG / "error_overlap.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    counts = cons["n_wrong"].value_counts(normalize=True).sort_index() * 100
    bars = ax.bar(counts.index, counts.values, color=[BLUE] + [MUTED] * 4 + [ORANGE], width=0.7)
    for b, v in zip(bars, counts.values, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xlabel("Number of models (of 5) that get the customer wrong")
    ax.set_ylabel("Share of customers (%)")
    ax.set_title("Most errors are shared by all five models", loc="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "error_consensus.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (name, label), color in zip(CURVE_MODELS.items(), [MUTED, BLUE, ORANGE], strict=True):
        m = curves[curves["model"] == name].groupby("fraction")[["n_train", "ap"]].mean()
        ax.plot(m["n_train"], m["ap"], marker="o", lw=2, color=color, label=label)
        ax.annotate(
            f"{m['ap'].iloc[-1]:.3f}",
            (m["n_train"].iloc[-1], m["ap"].iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xlabel("Training customers used")
    ax.set_ylabel("AP on the held-out fold (mean of 10)")
    ax.set_title(
        "Five times more data adds about 0.02 AP; gains shrink after 2,400", loc="left", fontsize=13
    )
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "error_learning_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, color, label in [
        ("lr", MUTED, "Logistic regression"),
        ("xgb_tuned", BLUE, "XGBoost, tuned"),
        ("kd", ORANGE, "v5 (distilled MLP-PLR)"),
    ]:
        b = budget[budget["model"] == name]
        ax.plot(b["budget"] * 100, b["recall"] * 100, marker="o", lw=2, color=color, label=label)
    ax.plot([0, 30], [0, 30], color="#bbbbbb", lw=1, ls="--", label="Calling at random")
    ax.set_xlabel("Share of customers called (%)")
    ax.set_ylabel("Share of churners reached (%)")
    ax.set_title(
        "With the same call budget, the models reach the same churners", loc="left", fontsize=13
    )
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "error_budget.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ stage: report
def stage_report() -> None:
    dev, frame, y, *_ = load_dev()
    s = load_scores(y)
    fm = fold_metrics(s)
    pairs, cons = pair_table(s), consensus(s)
    seg, dup, hidden, budget = (
        segment_table(s, dev),
        duplicates(dev, frame),
        hard_churners(s, dev),
        budget_table(s),
    )
    curves = pd.read_csv(REPO / "reports/learning_curves.csv")
    pairs.to_csv(REPO / "reports/model_error_overlap.csv", index=False, float_format="%.4f")
    seg.to_csv(REPO / "reports/segment_analysis.csv", index=False, float_format="%.4f")
    budget.to_csv(REPO / "reports/budget_simulation.csv", index=False, float_format="%.4f")
    figures(pairs, cons, curves, budget)

    L = ["# Error analysis: why every model stops near AP 0.67", ""]
    L += [
        "Generated by `make error-analysis` (`scripts/error_analysis.py`). 10 folds (2 x stratified 5-fold)",
        "on train + validation, 5,986 customers; the locked test split is not loaded. The numbers are",
        "descriptive: they describe these models on these folds and were not used to choose a model.",
        "",
    ]
    c60 = curves[curves["fraction"] == 0.6].groupby("model")["ap"].mean()
    c100 = curves[curves["fraction"] == 1.0].groupby("model")["ap"].mean()
    c20 = curves[curves["fraction"] == 0.2].groupby("model")["ap"].mean()
    kd_xgb = pairs[(pairs["model_a"] == "xgb_tuned") & (pairs["model_b"] == "kd")].iloc[0]
    one_two = seg[(seg["segment"] == "Contract") & (seg["level"] != "Month-to-month")]
    b10 = budget[(budget["budget"] == 0.10) & (budget["model"] == "kd")].iloc[0]
    L += [
        "## What it shows",
        "",
        f"1. **The models agree.** Tuned XGBoost and v5 rank customers with a correlation of {kd_xgb.spearman:.2f} and",
        f"   put {kd_xgb.top10_overlap:.0%} of the same customers in their top 10%. Different architectures learned the",
        "   same ranking.",
        f"2. **The errors are the same customers.** {cons['all_wrong']:.1%} of customers are wrong for all five models,",
        f"   against {cons['best_single_error']:.1%} for the best single model. Only {cons['some_wrong']:.1%} are wrong for",
        "   some models and right for others, which is why blending models added nothing.",
        f"3. **Some churners look like stayers.** {cons['churn_missed_by_all']:.0%} of churners are flagged by no model.",
        f"   Customers on one- or two-year contracts are almost never flagged, yet {int(one_two['churners'].sum())} of them",
        f"   churned (per repeat, of {int(seg[seg['segment'] == 'Contract']['churners'].sum())} churners).",
        "4. **More rows of the same kind help little.** From 20% to 100% of the training rows (5 times more), AP",
        f"   rises by {c100['lr'] - c20['lr']:.3f} (logistic regression), {c100['xgb'] - c20['xgb']:.3f} (XGBoost) and "
        f"{c100['mlp_plr'] - c20['mlp_plr']:.3f} (MLP-PLR);",
        f"   from 60% to 100% by {c100['lr'] - c60['lr']:+.3f}, {c100['xgb'] - c60['xgb']:+.3f} and "
        f"{c100['mlp_plr'] - c60['mlp_plr']:+.3f}.",
        f"5. **For a call list the model choice does not matter.** Calling the top 10%, v5 finds {b10['vs_xgb']:+.1f}",
        f"   churners per 120 calls compared with tuned XGBoost, interval [{b10['vs_xgb_lo']:+.1f}, {b10['vs_xgb_hi']:+.1f}].",
        "",
        "Together these point to the 17 input fields as the limit, more than to the model or the training",
        "method. This is an interpretation of the evidence above, not a proof of a ceiling: fields that",
        "the data does not have (usage, complaints, price changes, competitor offers) could move it.",
        "",
    ]
    L += ["## Models compared", "", "| Model | AP | ROC-AUC |", "| --- | --- | --- |"]
    agg = fm.groupby("model")[["ap", "auc"]].mean()
    for m, label in MODELS.items():
        L.append(f"| {label} | {agg.loc[m, 'ap']:.4f} | {agg.loc[m, 'auc']:.4f} |")
    L += [
        "",
        "The MLP-PLR and TabICL scores are read from the caches of the earlier studies; logistic",
        "regression and tuned XGBoost were refitted here with the code of `distill_benchmark.py`.",
        "",
    ]

    L += [
        "## 1. Do the models disagree?",
        "",
        "![overlap](figures/error_overlap.png)",
        "",
        "| Pair | Rank correlation | Same customers in the top 10% | Errors in common (Jaccard) |",
        "| --- | --- | --- | --- |",
    ]
    for r in pairs.itertuples():
        L.append(
            f"| {MODELS[r.model_a]} vs {MODELS[r.model_b]} | {r.spearman:.3f} | "
            f"{r.top10_overlap:.0%} | {r.error_jaccard:.2f} |"
        )
    L += [
        "",
        "A customer is an error when a model flags a stayer or does not flag a churner; each model",
        "flags the same number of customers per fold (the churn rate of the training rows).",
        "",
    ]

    L += [
        "## 2. Are the errors the same customers?",
        "",
        "![consensus](figures/error_consensus.png)",
        "",
        f"- Right for all five models: {cons['none_wrong']:.1%} of customers.",
        f"- Wrong for all five models: {cons['all_wrong']:.1%}.",
        f"- Wrong for some but not all: {cons['some_wrong']:.1%}.",
        f"- Error rate of the best single model: {cons['best_single_error']:.1%}. Errors shared by all five",
        f"  are {cons['all_wrong'] / cons['best_single_error']:.0%} of that.",
        f"- Churners that no model flags: {cons['churn_missed_by_all']:.1%} of churners; churners that every",
        f"  model flags: {cons['churn_found_by_all']:.1%}.",
        f"- Stayers that every model flags: {cons['stay_flagged_by_all']:.1%} of stayers.",
        "",
    ]

    h = hidden
    L += [
        "## 3. Churners that look like stayers",
        "",
        f"{h['share_of_churners']:.1%} of churners are ranked in the lower half of their fold by every model.",
        "",
        "| Group | Customers | Month-to-month | Fiber optic | Median tenure | Median monthly charge |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, key in [
        ("Churners ranked low by all models", "hidden"),
        ("Other churners", "other_churners"),
        ("Stayers", "stayers"),
    ]:
        p = h[key]
        L.append(
            f"| {label} | {p['n']} | {p['month_to_month']:.0%} | {p['fiber']:.0%} | "
            f"{p['tenure_median']:.0f} | ${p['monthly_median']:.0f} |"
        )
    L += ["", "Counts are per repeat (each customer is scored once per repeat).", ""]

    L += [
        "## 4. Identical profiles with different outcomes",
        "",
        f"On the {dup['fields']} input fields, the {dup['rows']} customers form {dup['profiles']} distinct profiles.",
        f"{dup['rows_in_repeated']} customers share a profile with someone else ({dup['repeated_profiles']} profiles);",
        f"{dup['rows_in_mixed']} of them are in {dup['mixed_profiles']} profiles where some churned and some stayed.",
        "No model can separate customers whose inputs are identical.",
        "",
    ]

    L += [
        "## 5. By segment (tuned XGBoost and v5)",
        "",
        "| Segment | Level | Customers | Churn rate | Recall XGB | Recall v5 | FPR XGB | FPR v5 | AUC XGB | AUC v5 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in seg.itertuples():
        small = " (small)" if r.churners < 50 else ""
        L.append(
            f"| {r.segment} | {r.level}{small} | {r.n} | {r.churn_rate:.0%} | {r.xgb_tuned_recall:.2f} | "
            f"{r.kd_recall:.2f} | {r.xgb_tuned_fpr:.2f} | {r.kd_fpr:.2f} | {r.xgb_tuned_auc:.2f} | "
            f"{r.kd_auc:.2f} |"
        )
    L += [
        "",
        'Pooled over the 10 folds; customer counts are per repeat. "(small)" marks levels with fewer',
        "than 50 churners, where the rates are unstable. AUC pools scores of different fold models and",
        "is indicative only. AP is not shown per segment: it depends on the churn rate of the segment.",
        "",
    ]

    L += [
        "## 6. Would more data help?",
        "",
        "![curves](figures/error_learning_curves.png)",
        "",
        "| Model | " + " | ".join(f"{int(f * 100)}%" for f in FRACTIONS) + " | Train AP at 100% |",
        "| --- |" + " --- |" * (len(FRACTIONS) + 1),
    ]
    cm = curves.groupby(["model", "fraction"])[["ap", "ap_train", "n_train"]].mean()
    for m, label in CURVE_MODELS.items():
        L.append(
            f"| {label} | "
            + " | ".join(f"{cm.loc[(m, f), 'ap']:.4f}" for f in FRACTIONS)
            + f" | {cm.loc[(m, 1.0), 'ap_train']:.3f} |"
        )
    n = [int(cm.loc[("xgb", f), "n_train"]) for f in FRACTIONS]
    L += [
        "",
        f"Training customers per column: {', '.join(map(str, n))}. The scored fold and the early-stopping",
        "slice are the same at every size. One seed per model. The distilled model is not in this table:",
        "its teacher scores were computed with all training rows, so a smaller student would still have",
        "been taught with more data.",
        "",
    ]

    L += [
        "## 7. Call budgets",
        "",
        "![budget](figures/error_budget.png)",
        "",
        "Per fold of about 1,197 customers (317 churners), mean of 10 folds.",
        "",
        "| Budget | Called | Found: LR | Found: XGBoost | Found: v5 | v5 − XGBoost [95% interval] | Precision v5 | Lift v5 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for share in BUDGETS:
        b = budget[budget["budget"] == share].set_index("model")
        k = b.loc["kd"]
        L.append(
            f"| Top {share:.0%} | {k['called']:.0f} | {b.loc['lr', 'churners_found']:.1f} | "
            f"{b.loc['xgb_tuned', 'churners_found']:.1f} | {k['churners_found']:.1f} | "
            f"{k['vs_xgb']:+.1f} [{k['vs_xgb_lo']:+.1f}, {k['vs_xgb_hi']:+.1f}] | {k['precision']:.0%} | "
            f"{k['lift']:.2f} |"
        )
    L += [
        "",
        "The interval is the corrected interval for repeated cross-validation used in the other reports.",
        '"Found" counts customers who churned in the data; it does not say a call would have kept them.',
        "",
    ]
    (REPO / "reports/error_analysis.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"predict": stage_predict, "curves": stage_curves, "report": stage_report}.get(
        stage, lambda: sys.exit(__doc__)
    )()
