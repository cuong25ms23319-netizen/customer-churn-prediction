# Churn như điểm bất thường: không dùng được

Tập val, n = 1056, tỉ lệ churn 0.265 (= AP của đoán ngẫu nhiên).
Các model một lớp chỉ học từ khách không churn của tập train.

| Cách | AP | ROC-AUC |
| --- | --- | --- |
| XGBoost có giám sát (v1) | 0.668 | 0.846 |
| One-Class SVM | 0.282 | 0.506 |
| Isolation Forest | 0.216 | 0.406 |
| Autoencoder (lỗi tái tạo) | 0.283 | 0.502 |

Vì sao: khách churn không phải khách "lạ". Hợp đồng theo tháng, mới dùng vài tháng là
kiểu khách rất phổ biến, nhưng lại hay rời đi. Có đủ nhãn thì học có giám sát tốt hơn.
