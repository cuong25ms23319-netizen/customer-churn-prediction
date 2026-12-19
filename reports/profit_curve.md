# Chọn ngưỡng theo lợi nhuận

Model v5, tập val (n = 1056, 280 khách churn).
Giả định: gọi một khách tốn $10 cộng ưu đãi 1 tháng cước; gọi đúng khách sắp rời thì giữ được 30%; giữ được thì thêm 12 tháng MonthlyCharges.

| Cách làm | Ngưỡng | Số khách gọi | Lợi nhuận ($) |
| --- | --- | --- | --- |
| Không gọi ai | - | 0 | 0 |
| Gọi tất cả | 0.00 | 1056 | -6 |
| Ngưỡng hiện tại (theo F1) | 0.37 | 330 | 26,649 |
| Ngưỡng theo lợi nhuận | 0.27 | 452 | 26,774 |

Độ nhạy theo tỉ lệ giữ chân:

| Tỉ lệ giữ chân | Ngưỡng tốt nhất | Lợi nhuận tốt nhất ($) | Ở ngưỡng hiện tại ($) |
| --- | --- | --- | --- |
| 20% | 0.45 | 9,883 | 8,429 |
| 30% | 0.27 | 26,774 | 26,649 |
| 40% | 0.17 | 48,643 | 44,870 |

Lưu ý: ngưỡng và calibration đều được chọn trên chính tập val này, nên con số lợi nhuận hơi lạc quan. Các giả định chi phí là ví dụ, cần thay bằng số thật của doanh nghiệp.

![Lợi nhuận theo ngưỡng](figures/profit_curve.png)
