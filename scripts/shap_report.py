"""Các biểu đồ SHAP cho báo cáo: summary, dependence và so sánh khách cao tuổi.

Chạy trên tập val (tập test đã khoá). SHAP ở thang log-odds đã calibrate, gộp về 20 cột của
model, giống hệt /explain.

Chạy: python scripts/shap_report.py [--version v1]
Kết quả: reports/shap_report.md và 3 ảnh trong reports/figures/
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from churn.bundle import encode, load_bundle
from churn.config import REPO_ROOT
from churn.data import clean, load_raw, load_split
from churn.explain import aggregate, build_explainer, shap_logit
from churn.features import add_features

FIGURES = REPO_ROOT / "reports/figures"

# Thứ tự để tô màu cột danh mục trong biểu đồ summary (thấp -> cao)
CATEGORY_ORDER = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "InternetService": ["No", "DSL", "Fiber optic"],
}


def shap_table(bundle, df):
    """SHAP từng khách, mỗi cột là một feature của model, và mức gốc (base value)."""
    explainer = build_explainer(bundle.model_type, bundle.model, bundle.background)
    phi, base = shap_logit(explainer, bundle.model_type, encode(bundle.preprocessor, df))
    a, b = bundle.metadata["calibration"]["a"], bundle.metadata["calibration"]["b"]
    return aggregate(a * phi, bundle.metadata["feature_groups"]), a * base + b


def color_values(features):
    """Giá trị để tô màu: cột số giữ nguyên, cột danh mục đổi sang số thứ tự."""
    out = pd.DataFrame(index=features.index)
    for col in features:
        values = features[col]
        if pd.api.types.is_numeric_dtype(values):
            out[col] = values.astype(float)
        else:
            order = CATEGORY_ORDER.get(col, sorted(values.unique()))
            out[col] = values.map({v: i for i, v in enumerate(order)}).astype(float)
    return out


def plot_summary(sv, base, features):
    explanation = shap.Explanation(
        sv.to_numpy(),
        base_values=np.full(len(sv), base),
        data=color_values(features).to_numpy(),
        feature_names=list(sv.columns),
    )
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    plt.title(f"SHAP summary – tập val, n = {len(sv)}")
    plt.tight_layout()
    plt.savefig(FIGURES / "shap_summary.png", dpi=120)
    plt.close("all")


def plot_dependence(sv, features):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges"], strict=True):
        ax.scatter(features[col], sv[col], s=8, alpha=0.5, color="#2a6fdb")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xlabel(col)
        ax.set_ylabel(f"SHAP của {col} (log-odds)")
    fig.suptitle("Rủi ro thay đổi theo thời gian dùng và cước tháng")
    fig.tight_layout()
    fig.savefig(FIGURES / "shap_dependence.png", dpi=120)
    plt.close(fig)


def first_safe_month(sv, features):
    """Tháng đầu tiên mà tenure trung bình không còn đẩy rủi ro lên."""
    by_month = sv["tenure"].groupby(features["tenure"]).mean()
    safe = by_month[by_month <= 0]
    return int(safe.index.min()) if len(safe) else None


def senior_gap(sv, val):
    """Chênh lệch SHAP trung bình giữa khách cao tuổi và còn lại, chỉ xét khách KHÔNG churn.

    Đây là nhóm bị gắn cờ nhầm, nên chênh lệch cho biết model "nghi" khách cao tuổi qua
    những feature nào (model không dùng cột tuổi).
    """
    stayed = (val["y"] == 0).to_numpy()
    senior = (val["SeniorCitizen"].astype(int) == 1).to_numpy()
    gap = sv[stayed & senior].mean() - sv[stayed & ~senior].mean()
    return gap.reindex(gap.abs().sort_values(ascending=False).index).head(8)


def plot_senior_gap(gap):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#d1495b" if v > 0 else "#2a6fdb" for v in gap]
    ax.barh(gap.index[::-1], gap.to_numpy()[::-1], color=colors[::-1])
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("SHAP trung bình: khách cao tuổi trừ khách còn lại")
    ax.set_title("Khách không churn: vì sao khách cao tuổi bị chấm rủi ro cao hơn")
    fig.tight_layout()
    fig.savefig(FIGURES / "shap_senior_gap.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()

    bundle = load_bundle(REPO_ROOT / "models" / args.version)
    df = clean(load_raw(REPO_ROOT / "data/raw/telco.csv"))
    _, val, _ = load_split(df, REPO_ROOT / "splits/split_v1.json")

    sv, base = shap_table(bundle, val)
    features = add_features(val)[sv.columns]

    plot_summary(sv, base, features)
    plot_dependence(sv, features)
    gap = senior_gap(sv, val)
    plot_senior_gap(gap)

    top = sv.abs().mean().sort_values(ascending=False).head(5)
    month = first_safe_month(sv, features)
    lines = [
        "# SHAP: model dựa vào đâu",
        "",
        f"Model {args.version}, tập val (n = {len(val)}). Đơn vị: log-odds đã calibrate.",
        "SHAP cho biết model dựa vào yếu tố nào, không phải nguyên nhân khách rời đi.",
        "",
        "## 5 yếu tố ảnh hưởng mạnh nhất (mean |SHAP|)",
        "",
        "| Yếu tố | mean \\|SHAP\\| |",
        "| --- | --- |",
        *[f"| {name} | {value:.3f} |" for name, value in top.items()],
        "",
        "![SHAP summary](figures/shap_summary.png)",
        "",
        "## Thời gian dùng và cước tháng",
        "",
        f"Từ tháng thứ {month} trở đi, tenure trung bình không còn đẩy rủi ro lên."
        if month is not None
        else "Tenure đẩy rủi ro lên ở mọi mức trong tập val.",
        "",
        "![SHAP dependence](figures/shap_dependence.png)",
        "",
        "## Khách cao tuổi",
        "",
        "Chỉ xét khách không churn. Số dương: feature đó đẩy điểm của khách cao tuổi lên nhiều",
        "hơn khách còn lại, tức là lý do họ bị gắn cờ nhầm nhiều hơn.",
        "",
        "| Yếu tố | Chênh lệch SHAP |",
        "| --- | --- |",
        *[f"| {name} | {value:+.3f} |" for name, value in gap.items()],
        "",
        "![Chênh lệch khách cao tuổi](figures/shap_senior_gap.png)",
    ]
    (REPO_ROOT / "reports/shap_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
