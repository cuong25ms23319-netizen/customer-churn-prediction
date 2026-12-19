# SHAP: model dựa vào đâu

Model v5, tập val (n = 1056). Đơn vị: log-odds đã calibrate.
SHAP cho biết model dựa vào yếu tố nào, không phải nguyên nhân khách rời đi.

## 5 yếu tố ảnh hưởng mạnh nhất (mean |SHAP|)

| Yếu tố | mean \|SHAP\| |
| --- | --- |
| Contract | 0.620 |
| tenure | 0.433 |
| InternetService | 0.254 |
| TotalCharges | 0.220 |
| MonthlyCharges | 0.189 |

![SHAP summary](figures/shap_summary.png)

## Thời gian dùng và cước tháng

Từ tháng thứ 26 trở đi, tenure trung bình không còn đẩy rủi ro lên.

![SHAP dependence](figures/shap_dependence.png)

## Khách cao tuổi

Chỉ xét khách không churn. Số dương: feature đó đẩy điểm của khách cao tuổi lên nhiều
hơn khách còn lại, tức là lý do họ bị gắn cờ nhầm nhiều hơn.

| Yếu tố | Chênh lệch SHAP |
| --- | --- |
| Contract | +0.194 |
| InternetService | +0.152 |
| MonthlyCharges | +0.114 |
| TotalCharges | -0.102 |
| tenure | -0.099 |
| TechSupport | +0.088 |
| PaperlessBilling | +0.086 |
| OnlineSecurity | +0.079 |

![Chênh lệch khách cao tuổi](figures/shap_senior_gap.png)
