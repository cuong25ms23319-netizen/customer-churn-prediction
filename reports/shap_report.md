# SHAP: model dựa vào đâu

Model v1, tập val (n = 1056). Đơn vị: log-odds đã calibrate.
SHAP cho biết model dựa vào yếu tố nào, không phải nguyên nhân khách rời đi.

## 5 yếu tố ảnh hưởng mạnh nhất (mean |SHAP|)

| Yếu tố | mean \|SHAP\| |
| --- | --- |
| Contract | 0.804 |
| tenure | 0.434 |
| InternetService | 0.213 |
| TechSupport | 0.200 |
| MonthlyCharges | 0.197 |

![SHAP summary](figures/shap_summary.png)

## Thời gian dùng và cước tháng

Từ tháng thứ 18 trở đi, tenure trung bình không còn đẩy rủi ro lên.

![SHAP dependence](figures/shap_dependence.png)

## Khách cao tuổi

Chỉ xét khách không churn. Số dương: feature đó đẩy điểm của khách cao tuổi lên nhiều
hơn khách còn lại, tức là lý do họ bị gắn cờ nhầm nhiều hơn.

| Yếu tố | Chênh lệch SHAP |
| --- | --- |
| Contract | +0.275 |
| InternetService | +0.137 |
| TechSupport | +0.128 |
| tenure | -0.119 |
| OnlineSecurity | +0.102 |
| MonthlyCharges | +0.084 |
| PaymentMethod | +0.073 |
| PaperlessBilling | +0.046 |

![Chênh lệch khách cao tuổi](figures/shap_senior_gap.png)
