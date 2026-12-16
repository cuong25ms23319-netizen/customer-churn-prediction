# Chuẩn bị hỏi đáp (DDM501, Topic 3)

Mỗi câu có câu trả lời ngắn để nói, cộng chỗ để chỉ ra nếu được hỏi sâu. Số liệu lấy từ
`reports/` và `docs/MODEL_CARD.md`.

## Dữ liệu và chia tập

**1. Dữ liệu lấy ở đâu, có gì?**
IBM Telco Customer Churn, 7.043 khách, 20 thông tin (hợp đồng, số tháng đã dùng, dịch vụ, cước,
cách thanh toán...). 26,5% khách đã rời đi. Nguồn và giấy phép ghi trong README, mục Dataset
attribution.

**2. Chia tập thế nào, sao không cross-validation?**
70/15/15, phân tầng theo nhãn, file chia cố định `splits/split_v1.json`. Val dùng để chọn model,
ngưỡng và hiệu chỉnh; test khoá và chỉ đánh giá một lần (05/12/2026). Cross-validation sẽ tốt hơn
về độ ổn định, nhưng nhóm chọn một tập val cố định cho đơn giản và tái lập được; khoảng tin cậy
bootstrap trên test bù lại phần nào. Đây là hạn chế đã ghi trong README.

**3. Có bị rò rỉ dữ liệu (leakage) không?**
Tiền xử lý chỉ fit trên train. Không oversampling. `TotalCharges` gần bằng `tenure × MonthlyCharges`
nên nhóm đã kiểm tra bằng `reports/feature_ablation.md`. Có 71 khách trùng thông tin rơi vào các
tập khác nhau, đã ghi trong `data/manifest.json` và phần hạn chế.

**4. Có xáo trộn (shuffle) dữ liệu không?**
Có, khi chia tập (ngẫu nhiên có phân tầng, seed cố định). Dữ liệu là một lần chụp, không có thời
gian, nên không cần chia theo thời gian.

## Mất cân bằng và thước đo

**5. Dữ liệu lệch 26/74, sao không dùng SMOTE?**
SMOTE sinh khách giả, làm xác suất của model bị lệch lên, và nếu làm trước khi chia tập thì rò rỉ.
Nhóm cần xác suất thật để tính tiền và chia mức rủi ro, nên dùng trọng số lớp trong lúc học
(class weight, scale_pos_weight, BCE có trọng số), rồi hiệu chỉnh Platt và chọn ngưỡng trên val.

**6. Sao dùng AP mà không phải accuracy hay ROC-AUC?**
Accuracy 73,5% chỉ cần đoán "không ai rời đi". ROC-AUC dễ trông đẹp khi dữ liệu lệch. AP tập trung
vào lớp churn; đoán ngẫu nhiên có AP = 0,265, model đạt 0,668 trên val và 0,659 trên test.

**7. Ngưỡng 0,32 ở đâu ra?**
F1 có ràng buộc trên val (`constrained_f1`). Sau đó kiểm tra bằng lợi nhuận: ngưỡng 0,32 lãi
$26.266, ngưỡng lãi nhất 0,40 lãi $26.514, chỉ hơn 1%. Đường lợi nhuận phẳng từ 0,25 đến 0,42
(`reports/profit_curve.md`).

**8. Hiệu chỉnh Platt để làm gì?**
Để điểm số là xác suất thật: 0,3 nghĩa là khoảng 30% khách như vậy rời đi. Brier test 0,139, đạt
mục tiêu ≤ 0,145. Cần cho tính tiền và cho ngưỡng có ý nghĩa.

## Model và experiment

**9. Có bao nhiêu experiment, khác nhau thế nào?**

| Exp | Model | Cách xử lý mất cân bằng | AP val |
| --- | --- | --- | --- |
| E00 | Mốc so sánh | Đoán theo tỉ lệ churn | 0,265 |
| E01 | Logistic Regression | Class weight | 0,641 |
| E02 | XGBoost | Scale positive weight | 0,668 |
| E03 | MLP | BCE thường | 0,656 |
| E04 | MLP | BCE có trọng số | 0,650 |
| E05 | Autoencoder (nghiên cứu) | Học tái tạo khách không churn | 0,283 |
| E06 | One-Class SVM (nghiên cứu) | Học một lớp | 0,282 |

E00 trong code là `DummyClassifier(strategy="prior")`: luôn trả tỉ lệ churn, tương đương "đoán lớp
đa số" về khả năng xếp hạng.

**10. Sao chọn XGBoost?**
Luật chọn đặt trước: AP val cao nhất, chênh dưới 0,01 thì lấy model đơn giản hơn. E02 cao nhất
(0,668) và đơn giản hơn MLP. Trên test, khoảng tin cậy của các model chồng nhau, nên test không
phân biệt được chúng; nhóm không đổi lựa chọn sau khi xem test.

**11. Deep learning có lợi gì không?**
Mạng tự huấn luyện thì không: MLP, TabM, FT-Transformer chỉ ngang hoặc kém XGBoost, vì khoảng 6.000
khách là quá ít. Transformer đã học sẵn thì có: TabPFN v2 và TabICL thắng XGBoost cả 10 fold, hơn
khoảng 0,016–0,017 AP (cross-validation trên train + val, `reports/dl_research.md`). API vẫn giữ
XGBoost vì nhanh và có SHAP chính xác; TabPFN v2 được đề xuất cho chấm điểm hằng đêm. MLP E03 được
giữ làm `v2` để demo đổi model và rollback.

**12. Sao thử autoencoder và One-Class SVM (E05, E06)?**
Để kiểm tra ý tưởng "khách sắp rời là khách khác thường". Cả hai chỉ học khách không churn. Kết
quả ROC-AUC 0,502 và 0,506, gần đoán ngẫu nhiên. Lý do: khách churn không lạ; khách mới, hợp đồng
theo tháng là kiểu khách rất phổ biến. Có nhãn thì học có giám sát tốt hơn hẳn. Hai experiment này
chỉ chấm trên val, không chạm tập test (`reports/anomaly_baselines.md`).

**13. Kết quả có tốt không so với người khác?**
Các công bố trên cùng bộ dữ liệu, chia sạch, thường đạt ROC-AUC 0,84–0,85; nhóm đạt 0,846 trên val,
0,837 trên test. Con số trên 0,9 thường do SMOTE trước khi chia hoặc rò rỉ.

**14. Có tuning siêu tham số không?**
Không làm tìm kiếm rộng (đã ghi là ngoài phạm vi). Dùng tham số hợp lý cố định trong
`configs/train.yaml` và early stopping cho XGBoost và MLP. Với chênh lệch nhỏ giữa các model, tuning
khó thay đổi kết luận.

## Giải thích và hành động

**15. SHAP là gì, dùng loại nào?**
SHAP chia điểm của một khách thành đóng góp của từng thông tin. TreeExplainer cho XGBoost,
LinearExplainer cho Logistic, PermutationExplainer cho MLP. Giá trị đã nhân hệ số Platt nên cộng
lại đúng bằng logit của xác suất.

**16. Yếu tố nào quan trọng nhất?**
Loại hợp đồng, số tháng đã dùng, loại Internet, hỗ trợ kỹ thuật, cước tháng. Rủi ro giảm dần tới
khoảng tháng 18; cước trên khoảng $95 làm rủi ro tăng (`reports/shap_report.md`).

**17. Hành động gợi ý được chọn thế nào? Có chứng minh hiệu quả không?**
API lấy lý do SHAP mạnh nhất làm tăng rủi ro mà công ty can thiệp được, đổi ra hành động (ví dụ
Contract → đề nghị hợp đồng dài hơn), thêm hành động thứ hai nếu có lý do thứ hai. Chưa chứng minh
hiệu quả: SHAP mô tả model, không phải nhân quả. Muốn biết thật cần thử A/B rồi làm model uplift.

**18. Kaplan–Meier dùng để làm gì?**
Xem khách ở lại bao lâu theo loại hợp đồng: theo tháng còn 69% sau 12 tháng, 57% sau 24; hợp đồng
1–2 năm gần như ở lại hết. Ủng hộ hành động chính "đề nghị hợp đồng dài hơn". Chỉ là mô tả vì dữ
liệu là một lần chụp.

## Giá trị kinh doanh

**19. Model mang lại bao nhiêu tiền?**
Theo giả định minh hoạ (gọi $10 + một tháng cước ưu đãi, 30% khách ở lại, giữ được = 12 tháng
cước): khoảng $26K trên 1.056 khách của tập val. Trên 7.043 khách, cùng công thức cho lợi nhuận kỳ
vọng khoảng $173K nếu gọi 2.593 khách từ mức trung bình trở lên. Con số phụ thuộc giả định; công ty cần thay bằng chi phí thật.

**20. Nếu tỉ lệ giữ chân chỉ 20% thì sao?**
Ngưỡng tốt nhất dời lên 0,42, lãi $9.495 so với $6.487 ở ngưỡng 0,32. Đổi giả định trong
`src/churn/campaign.py` rồi chạy `make profit`.

## Công bằng

**21. Model có thiên lệch không?**
Khách cao tuổi không churn bị gắn cờ nhầm nhiều hơn: chênh FPR +0,16 [0,09; 0,23]. Model không dùng
tuổi; SHAP cho thấy lệch đến từ hợp đồng theo tháng, cáp quang, không có hỗ trợ kỹ thuật, những thứ
nhóm khách này hay có. Giới tính: không có chênh lệch rõ.

**22. Sao không sửa thiên lệch đó?**
Nhóm chọn ghi nhận trong Model Card và đề nghị xem xét ưu đãi cho nhóm này bằng tay. Bị gắn cờ nhầm
ở đây nghĩa là được gọi chăm sóc thêm, không bị từ chối dịch vụ, nên thiệt hại thấp. Có thể dùng
ngưỡng riêng theo nhóm, nhưng sẽ dùng thông tin tuổi trong quyết định, cần chính sách rõ ràng.

## Hệ thống và MLOps

**23. Kiến trúc gồm những gì?**
Docker Compose: api (FastAPI), mlflow, prometheus, grafana, retrainer, ops-exporter. Image API build
trên GitHub Actions, đẩy lên GHCR. Model là bundle nạp theo `MODEL_VERSION` trong `.env`, không nằm
trong image.

**24. Đổi model và rollback thế nào?**
`make switch VERSION=v2`: kiểm tra bundle, sửa `.env`, khởi động lại api, kiểm tra `/ready` báo đúng
version, ghi một dòng vào `docs/RELEASES.md`. Rollback là `make switch VERSION=v1`, mất vài giây.
Rollback code: đổi `IMAGE_TAG` về SHA cũ.

**25. Bundle bị hỏng thì sao?**
Khi nạp, API kiểm tra metadata, file và các "golden rows" (dòng mẫu phải ra đúng điểm). Sai thì từ
chối và trả 503 trên `/ready`, `/predict`, chứ không phục vụ model sai.

**26. Giám sát những gì?**
Độ trễ, lỗi, số request; số khách theo mức rủi ro, hợp đồng; hành động gợi ý; drift (PSI) của input
và điểm số; trạng thái retrain và deploy. Sáu cảnh báo: ApiDown, HighErrorRate,
FeatureDrift, ScoreDrift, RetrainFailed, DeployFailed.

**27. Phát hiện drift thế nào? Có đo được độ chính xác sau khi triển khai không?**
Mỗi bundle lưu phân phối của tập train. API đếm request vào cùng các khoảng, Prometheus tính PSI;
PSI > 0,2 thì cảnh báo. Độ chính xác sau triển khai thì không đo được vì không có nhãn quay về; đây
là hạn chế.

**28. Retrain tự động có an toàn không?**
Retrainer chạy thứ Hai 02:00 UTC (9 giờ sáng Việt Nam), chỉ khi có dữ liệu mới. Model mới phải qua cổng: AP không kém champion
quá 0,01, không làm chênh FPR khách cao tuổi tệ hơn quá 0,05, qua golden rows. Qua thì thành
`challenger`; người duyệt mới promote thành `champion`. Tập test vẫn khoá.

**29. Deploy tự động thế nào?**
GitOps kiểu kéo: `deploy/production.env` trên `main` là trạng thái mong muốn. Sau mỗi release, CI
diễn tập deploy image mới trên runner, pass rồi mới mở PR deploy. Agent trên máy chủ mỗi 5 phút áp
dụng, smoke test lỗi thì tự rollback.

**30. API có nhanh không?**
Load test 10 client, 60 giây: p95 83 ms, 132 request/giây, không lỗi (mục tiêu p95 < 100 ms). SHAP
cho mỗi request chỉ tốn khoảng 0,15 ms.

**31. Bảo mật, dữ liệu cá nhân?**
Không có xác thực và TLS (đã ghi là hạn chế, không cần cho demo nội bộ). Metrics không bao giờ chứa
mã khách hàng, chỉ chứa nhóm. API khách hàng không trả giới tính, tuổi, nhãn churn.

## Quy trình làm việc

**32. Kiểm thử thế nào?**
Unit và integration test chạy offline bằng dữ liệu giả, coverage 93% (`make test`); ruff cho lint.
CI chạy test, lint, build image, smoke test container.

**33. Nếu làm lại, nhóm sẽ làm khác gì?**
Dùng cross-validation; đo chi phí thật của công ty để chọn ngưỡng; thiết kế thử A/B ngay từ đầu để
đo hiệu quả hành động; thu nhãn sau triển khai để theo dõi độ chính xác.

**34. Câu hỏi dự phòng cho demo: nếu demo lỗi?**
Có ảnh chụp từng bước trong `docs/evidence/` và các file kết quả trong `reports/`.
