# E05 Autoencoder và E06 One-Class SVM: churn như điểm bất thường

Tập val, n = 1056, tỉ lệ churn 0.265 (= AP của đoán ngẫu nhiên).
E05 và E06 chỉ học từ khách không churn của tập train. Tập test không dùng.

| Experiment | Model | Phương pháp | AP | ROC-AUC | Lift@10% |
| --- | --- | --- | --- | --- | --- |
| E02 | XGBoost (v1) | Scale Positive Weight | 0.668 | 0.846 | 2.70 |
| E05 | Autoencoder | Reconstruction Learning | 0.283 | 0.502 | 1.00 |
| E06 | One-Class SVM | One-Class Learning | 0.282 | 0.506 | 1.21 |
| - | Isolation Forest | Isolation (so sánh thêm) | 0.216 | 0.406 | 0.64 |

Kết luận: E05 và E06 chỉ ngang đoán ngẫu nhiên. Khách churn không phải khách
"lạ": hợp đồng theo tháng, mới dùng vài tháng là kiểu khách rất phổ biến nhưng lại
hay rời đi. Có đủ nhãn thì học có giám sát (E02) tốt hơn hẳn, nên hệ thống giữ
XGBoost v1.
