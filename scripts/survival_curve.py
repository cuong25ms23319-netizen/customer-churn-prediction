"""Đường sống sót Kaplan–Meier: sau bao nhiêu tháng thì khách còn ở lại, theo loại hợp đồng.

tenure = số tháng đã dùng, Churn = Yes là sự kiện "rời đi". Khách chưa rời đi là dữ liệu bị cắt
(censored): ta chỉ biết họ ở lại ít nhất tenure tháng. Kaplan–Meier tính đúng cho trường hợp này,
nên không cần thêm thư viện.

Chỉ dùng tập train (tập test đã khoá).

Chạy: python scripts/survival_curve.py
Kết quả: reports/survival.md và reports/figures/survival_by_contract.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from churn.config import REPO_ROOT
from churn.data import clean, load_raw, load_split

CONTRACTS = ["Month-to-month", "One year", "Two year"]
COLORS = ["#d1495b", "#e09f3e", "#2a6fdb"]
CHECK_MONTHS = [6, 12, 24]


def kaplan_meier(months, churned):
    """Trả về (các mốc tháng, tỉ lệ còn ở lại tại mỗi mốc)."""
    months, churned = np.asarray(months), np.asarray(churned).astype(bool)
    times = np.unique(months[churned])
    survival, still_here = [], 1.0
    for t in times:
        at_risk = (months >= t).sum()  # khách còn ở lại tới tháng t
        left = (churned & (months == t)).sum()  # khách rời đi đúng tháng t
        still_here *= 1 - left / at_risk
        survival.append(still_here)
    return times, np.array(survival)


def survival_at(times, survival, month):
    """Tỉ lệ còn ở lại sau `month` tháng (bậc thang: lấy mốc gần nhất trước đó)."""
    before = times <= month
    return float(survival[before][-1]) if before.any() else 1.0


def main():
    df = clean(load_raw(REPO_ROOT / "data/raw/telco.csv"))
    train, _, _ = load_split(df, REPO_ROOT / "splits/split_v1.json")

    fig, ax = plt.subplots(figsize=(7, 4))
    rows = []
    for contract, color in zip(CONTRACTS, COLORS, strict=True):
        group = train[train["Contract"] == contract]
        times, survival = kaplan_meier(group["tenure"], group["y"])
        ax.step(np.r_[0, times], np.r_[1, survival], where="post", color=color, label=contract)
        rows.append((contract, len(group), [survival_at(times, survival, m) for m in CHECK_MONTHS]))

    ax.set_xlabel("Số tháng đã dùng")
    ax.set_ylabel("Tỉ lệ khách còn ở lại")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Kaplan–Meier theo loại hợp đồng – tập train, n = {len(train)}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "reports/figures/survival_by_contract.png", dpi=120)

    header = " | ".join(f"Sau {m} tháng" for m in CHECK_MONTHS)
    lines = [
        "# Khách ở lại bao lâu (Kaplan–Meier)",
        "",
        f"Tập train, n = {len(train)}. Tỉ lệ khách còn ở lại sau một số tháng, theo hợp đồng.",
        "",
        f"| Hợp đồng | Số khách | {header} |",
        "| --- | --- |" + " --- |" * len(CHECK_MONTHS),
    ]
    for contract, n, values in rows:
        lines.append(f"| {contract} | {n} | " + " | ".join(f"{v:.0%}" for v in values) + " |")
    lines += [
        "",
        "Dữ liệu là ảnh chụp một thời điểm: đây là mô tả, không phải dự báo cho khách mới.",
        "",
        "![Kaplan–Meier](figures/survival_by_contract.png)",
    ]
    (REPO_ROOT / "reports/survival.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
