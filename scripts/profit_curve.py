"""Chọn ngưỡng theo lợi nhuận thay vì theo F1.

Ý tưởng: mỗi khách bị model gắn cờ sẽ được đội CSKH gọi và tặng ưu đãi.
- Gọi một khách tốn CONTACT_COST đô, cộng một ưu đãi bằng OFFER_MONTHS tháng cước
  (ai được gọi cũng nhận ưu đãi, kể cả khách không định rời đi).
- Nếu khách đó đúng là sắp rời đi, có SUCCESS_RATE khả năng giữ lại được,
  và giữ được thì công ty không mất MonthlyCharges x MONTHS_KEPT đô.
- Gọi nhầm khách không định rời đi thì mất tiền gọi và tiền ưu đãi.

Lợi nhuận được tính so với "không làm gì". Chạy trên tập val (tập test đã khoá).

Chạy: python scripts/profit_curve.py [--version v1]
Kết quả: reports/profit_curve.md và reports/figures/profit_curve.png
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from churn.bundle import load_bundle, predict_proba
from churn.config import REPO_ROOT
from churn.data import clean, load_raw, load_split

# Giả định kinh doanh, nhóm có thể đổi
CONTACT_COST = 10.0  # đô cho mỗi cuộc gọi của nhân viên CSKH
OFFER_MONTHS = 1  # ưu đãi: tặng 1 tháng cước cho khách được gọi
SUCCESS_RATE = 0.30  # tỉ lệ giữ chân thành công khi gọi đúng khách sắp rời
MONTHS_KEPT = 12  # giữ được khách thì coi như thêm 12 tháng doanh thu


def profit(p, y, monthly, threshold, success_rate=SUCCESS_RATE):
    """Lợi nhuận (đô) khi gọi mọi khách có xác suất churn >= threshold."""
    called = p >= threshold
    saved = called & (y == 1)
    revenue_saved = success_rate * (monthly[saved] * MONTHS_KEPT).sum()
    cost = (CONTACT_COST + OFFER_MONTHS * monthly[called]).sum()
    return revenue_saved - cost


def best_threshold(p, y, monthly, success_rate=SUCCESS_RATE):
    thresholds = np.arange(0.01, 1.0, 0.01)
    profits = [profit(p, y, monthly, t, success_rate) for t in thresholds]
    i = int(np.argmax(profits))
    return thresholds[i], profits[i], thresholds, profits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()

    bundle = load_bundle(REPO_ROOT / "models" / args.version)
    df = clean(load_raw(REPO_ROOT / "data/raw/telco.csv"))
    _, val, _ = load_split(df, REPO_ROOT / "splits/split_v1.json")

    p = predict_proba(bundle, val)
    y = val["y"].to_numpy()
    monthly = val["MonthlyCharges"].to_numpy()
    current_t = bundle.metadata["threshold"]

    best_t, best_profit, thresholds, profits = best_threshold(p, y, monthly)

    # So sánh vài cách làm
    rows = [
        ("Không gọi ai", None, 0.0, 0),
        ("Gọi tất cả", 0.0, profit(p, y, monthly, 0.0), len(y)),
        (
            "Ngưỡng hiện tại (theo F1)",
            current_t,
            profit(p, y, monthly, current_t),
            int((p >= current_t).sum()),
        ),
        ("Ngưỡng theo lợi nhuận", best_t, best_profit, int((p >= best_t).sum())),
    ]

    # Nếu giả định tỉ lệ giữ chân sai thì sao?
    sensitivity = []
    for rate in (0.2, 0.3, 0.4):
        t, pr, _, _ = best_threshold(p, y, monthly, rate)
        sensitivity.append((rate, t, pr, profit(p, y, monthly, current_t, rate)))

    # Biểu đồ
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, profits, color="#2a6fdb")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axvline(current_t, color="gray", linestyle="--", label=f"hiện tại {current_t:.2f}")
    ax.axvline(best_t, color="#d1495b", linestyle="--", label=f"lợi nhuận cao nhất {best_t:.2f}")
    ax.set_xlabel("Ngưỡng xác suất churn")
    ax.set_ylabel("Lợi nhuận so với không làm gì ($)")
    ax.set_title(f"Lợi nhuận theo ngưỡng – tập val, n = {len(y)}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "reports/figures/profit_curve.png", dpi=120)

    # Báo cáo
    lines = [
        "# Chọn ngưỡng theo lợi nhuận",
        "",
        f"Model {args.version}, tập val (n = {len(y)}, {int(y.sum())} khách churn).",
        f"Giả định: gọi một khách tốn ${CONTACT_COST:.0f} cộng ưu đãi {OFFER_MONTHS} tháng cước; "
        f"gọi đúng khách sắp rời thì giữ được {SUCCESS_RATE:.0%}; "
        f"giữ được thì thêm {MONTHS_KEPT} tháng MonthlyCharges.",
        "",
        "| Cách làm | Ngưỡng | Số khách gọi | Lợi nhuận ($) |",
        "| --- | --- | --- | --- |",
    ]
    for name, t, pr, n in rows:
        t_text = "-" if t is None else f"{t:.2f}"
        lines.append(f"| {name} | {t_text} | {n} | {pr:,.0f} |")
    lines += [
        "",
        "Độ nhạy theo tỉ lệ giữ chân:",
        "",
        "| Tỉ lệ giữ chân | Ngưỡng tốt nhất | Lợi nhuận tốt nhất ($) | Ở ngưỡng hiện tại ($) |",
        "| --- | --- | --- | --- |",
    ]
    for rate, t, pr, pr_current in sensitivity:
        lines.append(f"| {rate:.0%} | {t:.2f} | {pr:,.0f} | {pr_current:,.0f} |")
    lines += [
        "",
        "Lưu ý: ngưỡng và calibration đều được chọn trên chính tập val này, nên con số lợi nhuận "
        "hơi lạc quan. Các giả định chi phí là ví dụ, cần thay bằng số thật của doanh nghiệp.",
        "",
        "![Lợi nhuận theo ngưỡng](figures/profit_curve.png)",
    ]
    (REPO_ROOT / "reports/profit_curve.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
