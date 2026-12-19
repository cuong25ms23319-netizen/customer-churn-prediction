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
ngưỡng và hiệu chỉnh; test khoá và chỉ đánh giá một lần (05/12/2026). Model đang chạy được chọn trên
một tập val cố định cho đơn giản và tái lập được. Riêng phần nghiên cứu deep learning có dùng
cross-validation 2 × 5 fold trên train + val, vì chênh lệch nhỏ cần phép đo ổn định hơn.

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
Nhóm cần xác suất thật để tính tiền và chia mức rủi ro, nên xử lý lệch lớp bằng thước đo AP,
hiệu chỉnh Platt và chọn ngưỡng trên val. Các baseline E01, E02, E04 có dùng trọng số lớp; E07 học
từ nhãn mềm bằng BCE thường.

**5b. Nhóm có thử SMOTE và các cách khác không?**
Có, trên cùng mạng MLP-PLR và 10 fold (`reports/imbalance.md`, `make imbalance`). Trọng số, focal
loss, oversampling, undersampling và SMOTE đều không làm AP tăng: tất cả nằm trong ±0,005 so với
không xử lý (0,666), SMOTE thấp nhất (0,661). Chúng chỉ đẩy xác suất lên (trung bình 0,40 so với tỉ
lệ thật 0,265), nên recall ở ngưỡng 0,5 tăng từ 53% lên 76–80% và precision giảm. Sau khi chọn
ngưỡng trên dữ liệu chưa dùng để học, F1 của mọi cách bằng nhau (0,63). Brier chưa hiệu chỉnh xấu
đi từ 0,134 lên 0,156–0,176.

**5c. Sao nhiều bài báo trên Telco đạt trên 0,9?**
Nhóm đã tái hiện lỗi đó: SMOTE trước khi chia dữ liệu thì cùng mạng báo AP 0,895 và F1 0,835; làm
đúng (SMOTE chỉ trong phần train) thì AP 0,661 và F1 0,631. Số cao là do khách giả nằm ở cả hai
phía của phép chia và tập chấm đã bị cân bằng 50/50.

**5d. Đã có bài báo nào chỉ ra lỗi này chưa?**
Có. Roy (arXiv:2610.00118, tháng 9/2026) kiểm tra chính bộ Telco và thấy SMOTE trước khi chia làm
F1 tăng 13 điểm. Kết quả của nhóm trùng với bài đó, nên nhóm coi đây là tái hiện độc lập, không
phải phát hiện mới. Danh sách bài liên quan ở `docs/RELATED_WORK.md`.

**5e. Nếu dùng ROC-AUC thay cho AP thì sao?**
Kết luận không đổi. E07 đạt ROC-AUC 0,852, model thầy 0,853, XGBoost đã tune 0,850. Các bài chia dữ
liệu đúng trên Telco thường ở mức 0,84–0,85. Nhóm báo cả hai: ROC-AUC để so với tài liệu, AP vì dữ
liệu lệch (đoán bừa được 0,265).

**5f. Nhóm có thử contrastive learning kết hợp distillation không?**
Có, 7 biến thể SupCon trên cùng 10 fold (`reports/supcon_kd.md`), kể cả bản dùng điểm của model thầy
để cân trọng số cặp dương. Tất cả nằm trong ±0,002 AP so với E07 (0,672); không bản nào đạt 0,680.
Phần tạo ra khác biệt là distillation (+0,008 so với nhãn cứng, thắng 9/10 fold), không phải SupCon.

**5g. Cách của nhóm có mới không?**
Không mới về thuật toán. Chưng cất foundation model dạng bảng vào model nhỏ đã có (Tanna và cộng
sự, arXiv:2605.18654, tháng 5/2026; Fakoor và cộng sự, NeurIPS 2020). Điểm riêng của nhóm là MLP trò
giữ được chất lượng của thầy trên bộ này, bốn kết quả âm tính có đối chứng, và cả hệ thống chạy thật.

**6. Sao dùng AP mà không phải accuracy hay ROC-AUC?**
Accuracy 73,5% chỉ cần đoán "không ai rời đi". ROC-AUC dễ trông đẹp khi dữ liệu lệch. AP tập trung
vào lớp churn; đoán ngẫu nhiên có AP = 0,265. Model production E07 đạt 0,669 trên val (0,672 khi
cross-validation); XGBoost v1 đạt 0,668 trên val và 0,659 trên test.

**7. Ngưỡng 0,37 ở đâu ra?**
F1 có ràng buộc trên val (`constrained_f1`), tính cho model E07 (v5). Sau đó kiểm tra bằng lợi
nhuận: ngưỡng 0,37 lãi $26.649, ngưỡng lãi nhất 0,27 lãi $26.774, hơn chưa tới 1%. Đường lợi nhuận
gần như phẳng trong khoảng đó (`reports/profit_curve.md`). XGBoost v1 dùng ngưỡng 0,32.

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
| E07 | MLP-PLR × 5, học từ TabICL (production) | Học theo điểm của model thầy | 0,669 |
| E05 | Autoencoder (nghiên cứu) | Học tái tạo khách không churn | 0,283 |
| E06 | One-Class SVM (nghiên cứu) | Học một lớp | 0,282 |

E00 trong code là `DummyClassifier(strategy="prior")`: luôn trả tỉ lệ churn, tương đương "đoán lớp
đa số" về khả năng xếp hạng.

**10. Model production là gì, sao chọn?**
E07: năm mạng MLP có embedding tuần hoàn cho cột số (MLP-PLR), học theo điểm của TabICL, rồi lấy
trung bình. Lý do chọn:

- Môn học yêu cầu deep learning. Cả thầy (TabICL, transformer học sẵn) và trò (MLP-PLR) đều là
  mạng nơ-ron.
- Trên 10 fold cross-validation, E07 có AP cao nhất trong các model phục vụ được (0,672) và
  ROC-AUC 0,852.
- Phục vụ nhanh: load test p95 khoảng 92 ms, đạt mục tiêu dưới 100 ms.

XGBoost (E02, v1) được giữ làm baseline và bản rollback. Trên một tập val, hai model chỉ chênh
0,001 AP, nên bằng chứng là cross-validation chứ không phải tập val.

**11. Deep learning có tốt hơn XGBoost không?**
Ngang, và nhỉnh hơn một chút về trung bình. Nhóm không khẳng định là tốt hơn. Số đo trên 10 fold
(train + val, không chạm test; `reports/distillation.md`):

| Model | AP | ROC-AUC | E07 hơn model này |
| --- | --- | --- | --- |
| TabICL chạy trực tiếp (model thầy) | 0,673 | 0,853 | −0,001 |
| **E07: MLP-PLR × 5 học từ TabICL** | **0,672** | **0,852** | |
| XGBoost đã tune (18 cấu hình) | 0,668 | 0,850 | +0,005 [−0,007; +0,017] |
| MLP-PLR × 5 học từ nhãn 0/1 | 0,667 | 0,849 | +0,006 [−0,003; +0,014] |
| XGBoost cấu hình cũ, trung bình 5 seed | 0,665 | 0,849 | +0,008 [−0,002; +0,017] |
| XGBoost cấu hình cũ, 1 seed | 0,657 | 0,847 | +0,015 [−0,003; +0,034] |
| FT-Transformer tự huấn luyện | 0,653 | 0,846 | (đo ở `reports/dl_research.md`) |

- **Cách đọc:** AP là điểm xếp hạng, không phải tỉ lệ đoán đúng; xếp ngẫu nhiên được khoảng 0,265.
  Khoảng trong ngoặc là khoảng tin cậy 95% đã hiệu chỉnh Nadeau-Bengio, vì các fold dùng chung dữ
  liệu train. Khoảng nào cũng chứa 0, nên chưa thể nói E07 hơn XGBoost.
- **Vì sao trước đây nhóm nói "thắng 10/10 fold"?** Con số đó so với XGBoost chạy 1 seed, chưa
  tune. Khi cho XGBoost cùng điều kiện (5 seed hoặc tune) thì mức hơn còn khoảng một nửa
  (5 seed) đến một phần ba (đã tune), và
  E07 chỉ thắng 5 đến 7 trên 10 fold. Nhóm đã sửa lại kết luận.
- **Distillation đóng góp bao nhiêu?** Khoảng +0,006 AP so với cùng mạng đó học từ nhãn 0/1.
- **Có cần mạng nơ-ron mới được như vậy không?** Không. Một XGBoost học theo điểm của TabICL cũng
  đạt 0,672. Phần hơn đến từ nhãn mềm của model thầy. Nhóm chọn mạng nơ-ron vì yêu cầu môn học.
- **FT-Transformer tự huấn luyện sao lại thua?** Mỗi fold chỉ có khoảng 4.000 khách để học, quá
  ít cho attention. TabICL cùng họ kiến trúc nhưng đã học trước trên rất nhiều bảng dữ liệu giả lập.
- **Sao không phục vụ thẳng TabICL?** Mỗi lần dự đoán nó phải đọc lại cả tập train, mất hàng giây
  trên CPU.
- **Đã chấm E07 trên test chưa?** Chưa. Test đã dùng một lần cho E00–E04 và đang khoá. Với 1.057
  khách, khoảng tin cậy AP trên test rộng khoảng ±0,06, không đủ để xác nhận mức hơn 0,005.

**11b. Knowledge distillation là gì, làm thế nào?**
Một model lớn (thầy) chấm điểm dữ liệu train; model nhỏ (trò) học theo điểm đó thay vì nhãn 0/1.
Điểm 0,8 và 0,55 mang nhiều thông tin hơn hai nhãn "1" giống nhau. Ở đây TabICL chấm 4.930 khách
của tập train theo kiểu out-of-fold: chia 5 phần, mỗi phần được chấm bởi model không thấy nhãn của
phần đó (`scripts/distill_teacher.py`). Kết quả lưu trong `splits/teacher_tabicl_split_v1.json`,
nên `make train` không cần cài TabICL. Tập val và test không đưa cho model thầy.

**12. Sao thử autoencoder và One-Class SVM (E05, E06)?**
Để kiểm tra ý tưởng "khách sắp rời là khách khác thường". Cả hai chỉ học khách không churn. Kết
quả ROC-AUC 0,502 và 0,506, gần đoán ngẫu nhiên. Lý do: khách churn không lạ; khách mới, hợp đồng
theo tháng là kiểu khách rất phổ biến. Có nhãn thì học có giám sát tốt hơn hẳn. Hai experiment này
chỉ chấm trên val, không chạm tập test (`reports/anomaly_baselines.md`).

**12b. Thêm Contrastive Learning vào One-Class thì sao? (chống Representation Collapse)**
Nhóm đã thử: cùng 10 fold CV như phần deep learning, không chạm tập test
(`make oneclass-cl`, `reports/oneclass_contrastive.md`).

| Cách làm | Dùng nhãn churn? | AP |
| --- | --- | --- |
| Deep SVDD (chỉ L_OC) | Không | 0,263 |
| L_OC + λ·L_CL, bản tốt nhất trong 6 bản (λ = 1, nhiễu nhỏ ở cột số) | Không | 0,313 |
| Contrastive trước, One-Class SVM sau (Sohn và cộng sự, ICLR 2021) | Không | 0,276–0,284 |
| Deep SAD (one-class có thêm nhãn churn) | Có | 0,651 |
| MLP + Supervised Contrastive | Có | 0,651–0,654 |
| XGBoost | Có | 0,657 |

- **Contrastive có chống được collapse:** độ trải của các điểm tăng khoảng 100 lần so với chỉ
  dùng L_OC.
- **Nhưng không giúp tìm khách churn,** vì hai lý do:
  - Khách churn không phải điểm bất thường. Trong nhóm hợp đồng theo tháng, dùng không quá 12
    tháng, có 873 khách rời và 813 khách ở lại: hai bên trông giống nhau.
  - Hai loss kéo ngược nhau: L_OC gom các điểm lại, contrastive trải chúng ra. Khả năng nhận
    ra khách "không có thật" (các cột bị xáo trộn) giảm từ ROC-AUC khoảng 1,0 xuống khoảng 0,5.
- **Contrastive chỉ có ích khi có ít nhãn:** với 100–200 khách có nhãn, học trước bằng
  contrastive tăng AP khoảng +0,01. Từ 500 nhãn trở lên thì không còn tác dụng.
- **Nhóm có khoảng 4.000 khách có nhãn mỗi fold, nên chọn học có giám sát.**

**13. Kết quả có tốt không so với người khác?**
Các công bố trên cùng bộ dữ liệu, chia sạch, thường đạt ROC-AUC 0,84–0,85; nhóm đạt 0,846 trên val,
0,837 trên test. Con số trên 0,9 thường do SMOTE trước khi chia hoặc rò rỉ.

**14. Có tuning siêu tham số không?**
Không làm tìm kiếm rộng (đã ghi là ngoài phạm vi). Dùng tham số hợp lý cố định trong
`configs/train.yaml` và early stopping cho XGBoost và MLP. Với chênh lệch nhỏ giữa các model, tuning
khó thay đổi kết luận.

## Giải thích và hành động

**15. SHAP là gì, dùng loại nào?**
SHAP chia điểm của một khách thành đóng góp của từng thông tin. Model production E07 là mạng
nơ-ron nên dùng PermutationExplainer; TreeExplainer cho XGBoost, LinearExplainer cho Logistic. Giá trị đã nhân hệ số Platt nên cộng
lại đúng bằng logit của xác suất.

**16. Yếu tố nào quan trọng nhất?**
Loại hợp đồng, số tháng đã dùng, loại Internet, tổng cước, cước tháng. Số tháng đã dùng thôi đẩy
rủi ro lên từ khoảng tháng 26 (`reports/shap_report.md`, model v5). XGBoost v1 cho cùng ba yếu tố
đứng đầu.

**17. Hành động gợi ý được chọn thế nào? Có chứng minh hiệu quả không?**
Có hai cách, tuỳ loại model. Với model cây (XGBoost v1), API lấy lý do SHAP mạnh nhất làm tăng
rủi ro mà công ty can thiệp được, đổi ra hành động (ví dụ Contract → đề nghị hợp đồng dài hơn),
thêm hành động thứ hai nếu có. Với model nơ-ron đang chạy (E07), SHAP mất khoảng 0,1 giây mỗi
khách nên `/predict` chọn hành động theo luật cố định trong `src/churn/rules.py` (hợp đồng theo
tháng → đề nghị hợp đồng dài hơn, và tương tự); SHAP vẫn hiện trên trang `/ui`. Chưa chứng minh
hiệu quả: SHAP mô tả model, không phải nhân quả. Muốn biết thật cần thử A/B rồi làm model uplift.

**18. Kaplan–Meier dùng để làm gì?**
Xem khách ở lại bao lâu theo loại hợp đồng: theo tháng còn 69% sau 12 tháng, 57% sau 24; hợp đồng
1–2 năm gần như ở lại hết. Ủng hộ hành động chính "đề nghị hợp đồng dài hơn". Chỉ là mô tả vì dữ
liệu là một lần chụp.

## Giá trị kinh doanh

**19. Model mang lại bao nhiêu tiền?**
Theo giả định minh hoạ (gọi $10 + một tháng cước ưu đãi, 30% khách ở lại, giữ được = 12 tháng
cước): khoảng $26,6K trên 1.056 khách của tập val. Trên 7.043 khách, cùng công thức cho lợi nhuận kỳ
vọng khoảng $173K nếu gọi 2.271 khách từ mức trung bình trở lên (đo với model v5 qua
`scripts/score_portfolio.py`). Con số phụ thuộc giả định; công ty cần thay bằng chi phí thật.

**20. Nếu tỉ lệ giữ chân chỉ 20% thì sao?**
Ngưỡng tốt nhất dời lên 0,45, lãi $9.883 so với $8.429 ở ngưỡng 0,37. Đổi giả định trong
`src/churn/campaign.py` rồi chạy `make profit`.

## Công bằng

**21. Model có thiên lệch không?**
Khách cao tuổi không churn bị gắn cờ nhầm nhiều hơn. Với E07 trên val, chênh FPR là +0,18
[0,09; 0,28]; với XGBoost v1 trên val + test là +0,16 [0,09; 0,23]. Đổi model không làm thay đổi
điều này. Model không dùng tuổi; SHAP cho thấy lệch đến từ hợp đồng theo tháng, cáp quang và cước
cao, những thứ nhóm khách này hay có. Giới tính: không có chênh lệch rõ.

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
`make switch VERSION=<bản>`: kiểm tra bundle, sửa `.env`, khởi động lại api, kiểm tra `/ready` báo
đúng version, ghi một dòng vào `docs/RELEASES.md`. Rollback từ E07 về XGBoost là
`make switch VERSION=v1`, mất vài giây; quay lại là `make switch VERSION=v5`.
Rollback code: đổi `IMAGE_TAG` về SHA cũ.

**25. Bundle bị hỏng thì sao?**
Khi nạp, API kiểm tra metadata, file và các "golden rows" (dòng mẫu phải ra đúng điểm). Sai thì từ
chối và trả 503 trên `/ready`, `/predict`, chứ không phục vụ model sai.

**26. Giám sát những gì? Cảnh báo kêu thì làm gì?**
Độ trễ, lỗi, số request; số khách theo mức rủi ro, hợp đồng; hành động gợi ý; drift (PSI) của input
và điểm số; trạng thái retrain và deploy. Sáu cảnh báo:

| Cảnh báo | Việc cần làm |
| --- | --- |
| ApiDown | Xem log, bật lại API |
| HighErrorRate | Xem log; lỗi sau khi đổi model thì quay về model cũ |
| FeatureDrift, ScoreDrift | Tìm cột bị lệch; lỗi dữ liệu thì sửa nguồn, thay đổi thật thì huấn luyện lại |
| RetrainFailed | Đọc lý do, sửa dữ liệu, chạy lại; model cũ vẫn phục vụ |
| DeployFailed | Agent đã tự thử quay về bản cũ; kiểm tra API rồi sửa image hoặc model |

Cảnh báo chỉ hiện trên Prometheus và Grafana, chưa gửi email hay tin nhắn (chưa có Alertmanager). Chi
tiết: `docs/ALERT_RUNBOOK.md`.

**27. Phát hiện drift thế nào? Có đo được độ chính xác sau khi triển khai không?**
Mỗi bundle lưu phân phối của tập train. API đếm request vào cùng các khoảng, Prometheus tính PSI;
PSI > 0,2 thì cảnh báo. Độ chính xác sau triển khai thì không đo được vì không có nhãn quay về; đây
là hạn chế.

**28. Retrain tự động có an toàn không?**
Retrainer chạy thứ Hai 02:00 UTC (9 giờ sáng Việt Nam), chỉ khi có dữ liệu mới. Model mới phải qua cổng: AP không kém champion
quá 0,01, không làm chênh FPR khách cao tuổi tệ hơn quá 0,05, qua golden rows. Qua thì thành
`challenger`; người duyệt mới promote thành `champion`. Tập test vẫn khoá.
Lưu ý với E07: model này cần điểm của TabICL cho dữ liệu train. Điểm đó được tính bằng tay
(`scripts/distill_teacher.py`, khoảng 5 phút trên CPU) chứ chưa nằm trong job hằng tuần. Khi dữ liệu
mới làm hơn 10% khách train chưa có điểm, job bỏ qua E07 và chỉ đưa ra ứng viên từ E01–E04.

**29. Deploy tự động thế nào?**
GitOps kiểu kéo: `deploy/production.env` trên `main` là trạng thái mong muốn. Sau mỗi release, CI
diễn tập deploy image mới trên runner, pass rồi mới mở PR deploy. Agent trên máy chủ mỗi 5 phút áp
dụng, smoke test lỗi thì tự rollback.

**30. API có nhanh không?**
Load test 10 client, 60 giây với v5: p95 92 ms, 126 request/giây, không lỗi (mục tiêu p95 < 100 ms).
Với XGBoost v1 là 83 ms. SHAP cho mạng nơ-ron mất khoảng 0,1 giây mỗi khách, nên `/predict` không
tính SHAP mà chọn hành động theo luật; `/explain` và trang `/ui` vẫn trả SHAP.

**31. Bảo mật, dữ liệu cá nhân?**
Không có xác thực và TLS (đã ghi là hạn chế, không cần cho demo nội bộ). Metrics không bao giờ chứa
mã khách hàng, chỉ chứa nhóm. API khách hàng không trả giới tính, tuổi, nhãn churn.

## Quy trình làm việc

**32. Kiểm thử thế nào?**
Unit và integration test chạy offline bằng dữ liệu giả, coverage 93% (`make test`); ruff cho lint.
CI chạy test, lint, build image, smoke test container.

**33. Nếu làm lại, nhóm sẽ làm khác gì?**
Dùng cross-validation để chọn model ngay từ đầu; đo chi phí thật của công ty để chọn ngưỡng; thiết kế thử A/B ngay từ đầu để
đo hiệu quả hành động; thu nhãn sau triển khai để theo dõi độ chính xác.

**34. Câu hỏi dự phòng cho demo: nếu demo lỗi?**
Có ảnh chụp trang `/ui` và Grafana trong `docs/evidence/` và các file kết quả trong `reports/`.
