# Customer Churn Prediction & Retention: giải pháp cuối cùng

DDM501 – AI in Production, Topic 3. Cập nhật 2026-12-19. Tài liệu này tự đọc được, không cần mở
file khác. Mọi con số lấy từ `README.md`, `docs/MODEL_CARD.md` và thư mục `reports/`. File này
thay cho bản đề xuất ban đầu (29/11/2026, còn trong lịch sử git).

## 1. Tóm tắt

Hệ thống nhận hồ sơ một khách hàng viễn thông và trả về điểm rủi ro rời đi (churn), mức rủi ro,
lý do model đưa ra và một hành động gợi ý cho nhân viên chăm sóc. Nó chạy trên một máy bằng Docker
Compose, có giám sát, cảnh báo, CI/CD, huấn luyện lại định kỳ và quay về bản cũ.

- **Model production (v5):** 5 mạng neuron MLP-PLR học lại từ TabICL (knowledge distillation).
- **Chất lượng:** ROC-AUC 0,852 và AP 0,672 trên 10 fold cross-validation, ngang XGBoost đã tune
  (0,850 và 0,668). Chênh lệch nằm trong sai số, nên kết luận là "ngang", không phải "hơn".
- **Bản dự phòng:** XGBoost v1, đổi về bằng một lệnh.
- **Chưa làm:** v5 chưa được chấm trên tập test; hiệu quả giữ chân khách chưa được đo.

## 2. Bài toán

Nhà mạng muốn biết khách nào sắp rời đi để đội chăm sóc gọi đúng người trước, thay vì gọi dàn
trải. Hệ thống chỉ gợi ý; con người quyết định. Nó không tự gửi ưu đãi và không ngăn khách huỷ.

| Người dùng | Dùng để làm gì |
| --- | --- |
| Nhân viên chăm sóc | Xem danh sách khách theo điểm rủi ro, lý do và hành động gợi ý (trang `/ui`) |
| ML engineer | Huấn luyện, so sánh model, theo dõi thí nghiệm trên MLflow |
| Người vận hành | Xem dashboard, nhận cảnh báo, đổi hoặc quay về phiên bản model |

### Chỉ tiêu đề ra ban đầu và kết quả

| Chỉ tiêu đề ra | Kết quả |
| --- | --- |
| AP ≥ 0,60 | 0,672 (v5, cross-validation) |
| ROC-AUC ≥ 0,82 | 0,852 (v5, cross-validation) |
| Recall ≥ 0,70 với precision ≥ 0,50 | 0,700 và 0,594 (v5, validation) |
| Lift ở 10% khách điểm cao nhất ≥ 2,5 | 2,74 (v5, validation); 2,96 (XGBoost v1, test) |
| Brier ≤ 0,14 sau hiệu chỉnh | 0,139 (XGBoost v1, test); v5 chưa chấm trên test |
| `/predict` p95 < 100 ms | Khoảng 92 ms (v5) |
| Đầu vào sai trả 422 | Có, có test |
| 2 cảnh báo demo được | 6 cảnh báo; `ApiDown` đã demo có tin nhắn |

So với kế hoạch ban đầu, nhóm làm thêm: model deep learning làm production (kế hoạch chỉ so sánh
rồi chọn theo số liệu), huấn luyện lại định kỳ, theo dõi drift, cảnh báo gửi qua Telegram và trang `/ui`.

## 3. Dữ liệu

IBM Telco Customer Churn: 7.043 khách, 21 cột, 1.869 khách churn (26,5%).

- **Kiểm tra dữ liệu:** 7 luật (đủ cột, kiểu số, ID không trùng, giá trị hợp lệ, khoảng giá trị,
  `TotalCharges` rỗng chỉ khi `tenure` = 0, ghi SHA-256 của file). Sai thì dừng pipeline.
- **Chia tập:** 70/15/15 có phân tầng theo nhãn, seed 42, ID từng tập lưu ở `splits/split_v1.json`.
  Train 4.930, validation 1.056, test 1.057.
- **Đặc trưng:** 17 trường đầu vào (6 số sau khi thêm đặc trưng, 14 phân loại). Ba đặc trưng
  thêm: `total_services`, `support_services`, `charge_ratio`.
- **Không đưa vào model:** `customerID`, `gender`, `SeniorCitizen`. Hai cột sau chỉ dùng để kiểm
  tra công bằng.

## 4. Model

### 4.1 Cách làm của v5

1. **Thầy:** TabICL, một transformer đã huấn luyện sẵn cho dữ liệu bảng, chấm điểm churn cho từng
   khách trong tập train. Điểm lấy theo kiểu out-of-fold: mỗi khách được chấm bởi bản TabICL chưa
   thấy khách đó, nên nhãn không rò rỉ.
2. **Trò:** 5 mạng MLP-PLR học bắt chước điểm của thầy thay cho nhãn 0/1. Mỗi mạng có 2 lớp ẩn
   256 nút, các cột số được mã hoá bằng hàm tuần hoàn (PLR). Năm mạng chỉ khác seed
   (42, 123, 2026, 7, 99). Kết quả là trung bình logit của cả năm.
3. **Hiệu chỉnh:** Platt calibration trên validation để điểm là xác suất, rồi gắn cờ khách có điểm
   từ 0,37 trở lên.

TabICL không được đưa lên chạy thật vì nó cần cả tập train lúc dự đoán và mất vài giây trên CPU.
Năm mạng nhỏ giữ được gần hết chất lượng với p95 khoảng 92 ms.

### 4.2 Kết quả

Cross-validation 2 × 5 fold trên train + validation (5.986 khách), không dùng tập test:

| Model | ROC-AUC | AP |
| --- | --- | --- |
| TabICL dùng trực tiếp (thầy) | 0,853 | 0,673 |
| **v5: 5 MLP-PLR học từ TabICL** | **0,852** | **0,672** |
| XGBoost đã tune (18 cấu hình) | 0,850 | 0,668 |
| 5 MLP-PLR học nhãn 0/1 | 0,849 | 0,665–0,667 |
| XGBoost cấu hình gốc, 1 seed | 0,847 | 0,657 |

AP của đoán ngẫu nhiên là 0,265.

- v5 so với XGBoost đã tune: AP +0,005, khoảng tin cậy 95% [−0,007; +0,017], thắng 5/10 fold.
  Không phân biệt được.
- v5 so với MLP học nhãn thường: ROC-AUC +0,003, thắng 9/10 fold, khoảng tin cậy
  [+0,0001; +0,0068]. Học từ thầy có giúp.
- Một XGBoost học cùng điểm của thầy cũng đạt AP 0,672, tức là phần cải thiện đến từ nhãn mềm của
  thầy chứ không phải từ kiến trúc mạng.

Validation (1.056 khách), v5: AP 0,669, ROC-AUC 0,848, precision 0,594, recall 0,700, lift ở 10%
khách điểm cao nhất là 2,74.

Tập test (1.057 khách) chỉ được chấm một lần, ngày 2026-12-05, cho các model có trước v5. XGBoost
v1: AP 0,659 [0,601; 0,714], ROC-AUC 0,837, recall 0,736, precision 0,528, lift@10% 2,96, Brier
0,139. v5 làm sau lần chấm đó nên chưa có số trên test.

### 4.3 Các hướng đã thử và không hơn

| Hướng | Kết quả |
| --- | --- |
| Logistic regression, MLP thường | AP validation 0,641 và 0,656 |
| FT-Transformer, TabM, TabPFN v2 | AP cross-validation 0,653, 0,663, 0,673 |
| Fine-tune TabICL | Không hơn TabICL dùng nguyên bản |
| Autoencoder, One-Class SVM, Deep SVDD | AP 0,26–0,31, gần như đoán ngẫu nhiên |
| Supervised contrastive + distillation (9 biến thể) | AP tốt nhất 0,672, bằng v5; mục tiêu 0,680 không đạt |
| Thêm mạng vào nhóm | 1 mạng 0,6716; 2 mạng 0,6724; 5 mạng 0,6722. Sau 2 mạng không tăng nữa |

### 4.4 Vì sao mọi model dừng quanh AP 0,67

Phân tích trên cùng 10 fold, 5 model (`make error-analysis`, `reports/error_analysis.md`):

- **Các model xếp hạng khách gần như giống nhau.** XGBoost đã tune và v5 có tương quan xếp hạng
  0,99 và trùng 89% khách trong top 10%.
- **Các model sai trên cùng những khách.** 15,9% khách bị cả 5 model đoán sai, trong khi model tốt
  nhất sai 19,6%. Chỉ 8,2% khách là model này sai mà model kia đúng, nên trộn model không giúp gì.
- **Có khách churn trông giống khách ở lại.** 32% khách churn không model nào gắn cờ. Khách hợp
  đồng 1–2 năm gần như không bao giờ được gắn cờ, dù 174 trong 1.589 khách churn thuộc nhóm này.
- **Thêm dữ liệu cùng loại giúp ít.** Tăng dữ liệu train gấp 5 (813 lên 4.069 khách), AP chỉ tăng
  0,017–0,026. Từ 60% lên 100% dữ liệu, AP đổi +0,004 (logistic regression), −0,001 (XGBoost),
  +0,006 (MLP-PLR).
- **Với danh sách gọi, chọn model nào cũng vậy.** Gọi top 10% (120 khách mỗi fold), v5 tìm được
  91,5 khách churn, XGBoost 91,4, logistic regression 90,6. Chênh lệch v5 so với XGBoost là
  +0,1 [−5,2; +5,4].

Các kết quả này cho thấy giới hạn nằm ở 17 trường đầu vào nhiều hơn là ở model. Đây là diễn giải
từ bằng chứng, không phải chứng minh có trần: dữ liệu về lượng dùng, khiếu nại hay thay đổi giá
có thể thay đổi kết luận.

### 4.5 Lệch lớp (26,5% churn)

Thí nghiệm trên 10 fold, MLP-PLR × 3 seed (`reports/imbalance.md`):

| Cách xử lý | AP |
| --- | --- |
| Không xử lý | 0,666 |
| Class weight | 0,666 |
| Focal loss | 0,664 |
| Oversample / undersample | 0,665 / 0,663 |
| SMOTE (làm đúng, trong từng fold) | 0,661 |
| Nhãn mềm từ thầy | 0,673 |

- Các cách cân bằng lớp không cải thiện xếp hạng. Chúng chỉ đẩy điểm lên: recall ở ngưỡng 0,5
  tăng từ 53% lên 76–80%, precision giảm từ 66% xuống 52–54%, Brier xấu đi từ 0,134 lên
  0,156–0,176. Sau khi chọn lại ngưỡng, F1 của mọi cách đều khoảng 0,63.
- SMOTE làm trước khi chia dữ liệu cho F1 0,835 và AP 0,895. Làm đúng thì F1 0,631 và AP 0,661.
  Con số đẹp là do rò rỉ dữ liệu.
- Cách nhóm dùng: chia tập có phân tầng, đo bằng AP và ROC-AUC, chọn ngưỡng trên validation,
  hiệu chỉnh xác suất. Không SMOTE.

## 5. Hệ thống

| Thành phần | Cổng | Vai trò |
| --- | --- | --- |
| API (FastAPI) | 8000 | `/predict`, `/explain`, `/customers`, `/ui`, `/health`, `/ready`, `/metrics` |
| MLflow | 5001 | Lưu thí nghiệm và registry model (alias `champion`, `challenger`) |
| Prometheus | 9090 | Thu số liệu mỗi 15 giây, tính drift, đánh giá 6 luật cảnh báo |
| Grafana | 3000 | Một dashboard "Churn API" |
| ops-exporter | 9101 | Xuất trạng thái lần huấn luyện lại và lần deploy gần nhất |
| Alertmanager | 9093 | Nhận cảnh báo từ Prometheus, gửi tin vào nhóm Telegram |
| trainer, retrainer | – | Huấn luyện theo lệnh và theo lịch, cùng image với API |

- **Gói model:** thư mục `models/<phiên bản>/` chứa bộ tiền xử lý, model và `metadata.json`. API
  chọn phiên bản bằng biến `MODEL_VERSION` và không gọi MLflow lúc chạy, nên MLflow tắt thì API
  vẫn phục vụ và vẫn quay về bản cũ được.
- **`/predict`** trả `churn_score` (xác suất đã hiệu chỉnh), `risk_level`, `threshold`,
  `model_version`, `suggested_action`. Đầu vào sai trả 422.
- **`/explain`** trả các đóng góp SHAP trên thang log-odds.
- **Hành động gợi ý** lấy từ bảng luật cố định (`src/churn/rules.py`), ví dụ hợp đồng theo tháng
  thì đề nghị hợp đồng dài hơn. Không dùng giới tính hay tuổi.
- **Trang `/ui`:** danh sách 7.043 khách xếp theo điểm, lọc và tìm kiếm, thẻ gợi ý hành động,
  biểu đồ SHAP, thử kịch bản "nếu đổi hợp đồng thì sao". Hiện có 811 khách rủi ro cao, 1.460
  trung bình, 4.772 thấp.
- **Tốc độ:** `/predict` p95 khoảng 92 ms với v5 (XGBoost v1 khoảng 83 ms), mục tiêu dưới 100 ms.

## 6. MLOps

### 6.1 Giám sát và cảnh báo

- **Số liệu:** lượng request, độ trễ, tỉ lệ lỗi, phân bố điểm, số dự đoán theo mức rủi ro, phiên
  bản model, drift (PSI) của từng cột đầu vào và của điểm.
- **Sáu cảnh báo:** `ApiDown`, `HighErrorRate`, `FeatureDrift`, `ScoreDrift`, `RetrainFailed`,
  `DeployFailed`. Hai cảnh báo drift kêu khi PSI trên 0,2.
- **Tin nhắn:** Prometheus gửi cảnh báo tới Alertmanager, Alertmanager gửi tin vào một nhóm
  Telegram: một tin khi cảnh báo bắt đầu và một tin khi hết, kèm việc cần làm. Token của bot nằm
  trong `.env`, không lên git; khi chưa đặt token, cảnh báo chỉ hiện ở cổng 9093. Đã thử: tắt API
  thì cảnh báo `ApiDown` tới Alertmanager sau khoảng 20 giây (giá trị demo: Prometheus đợi 15 giây).
- Cảnh báo chỉ báo. Người vận hành xử lý theo `docs/ALERT_RUNBOOK.md`.

### 6.2 CI/CD

| Workflow | Chạy khi | Làm gì |
| --- | --- | --- |
| `ci.yml` | PR và push | Lint, test với model giả tạo ngay trong CI, kiểm tra cấu hình Prometheus, build image |
| `release.yml` | Push lên main | Build và đẩy image lên GHCR |
| `deploy.yml` | Bấm tay | Diễn tập deploy |
| `retrain.yml` | Bấm tay hoặc thứ Hai 02:00 UTC | Huấn luyện lại trên self-hosted runner |

Test gồm 5 nhóm: unit, data, model, integration, ops. Chạy cục bộ toàn bộ đều qua.

### 6.3 Huấn luyện lại (continuous training)

1. Dữ liệu mới có nhãn được đặt vào `data/incoming/`.
2. Job chạy theo lịch hoặc bằng `make retrain`, huấn luyện lại trên dữ liệu cũ cộng mới. Job chỉ
   huấn luyện v5 (E07): thầy TabICL chấm điểm các khách mới, dùng các khách đã có điểm làm ngữ
   cảnh, rồi năm mạng trò học lại từ đầu. Khoảng 50 giây, trong đó thầy khoảng 30 giây.
3. Model mới phải qua cổng chất lượng so với model đang chạy, trên cùng tập validation mới: AP
   không thấp hơn quá một biên cho phép, chênh lệch tỉ lệ báo nhầm giữa khách cao tuổi và khách
   khác không tăng quá biên cho phép, và các dòng mẫu cố định cho kết quả đúng.
4. Qua cổng thì được gắn alias `challenger` trên MLflow. **Không tự lên production**; một người
   chạy `make promote` để duyệt.
5. Hỏng hoặc không qua cổng thì cảnh báo `RetrainFailed` kêu, model đang chạy giữ nguyên.

Workflow `retrain.yml` đã chạy trên GitHub qua self-hosted runner (máy của nhóm) và ra challenger.
Giới hạn: khách cũ giữ điểm thầy chấm lúc đầu, chỉ khách mới được chấm lại; dữ liệu demo là khách
mô phỏng từ tập train.

### 6.4 Quay về bản cũ

Đổi `MODEL_VERSION` trong `.env` (hoặc `make switch VERSION=v1`), tạo lại container API, kiểm tra
`/ready`. Mất khoảng một phút. Khi deploy tự động lỗi, deploy agent tự thử quay về bản trước rồi
mới báo.

## 7. Responsible AI

- **Công bằng:** với khách cao tuổi không churn, model báo nhầm nhiều hơn. Chênh lệch tỉ lệ báo
  nhầm là +0,18 [+0,09; +0,28] với v5 trên validation, và +0,16 [+0,09; +0,23] với XGBoost v1
  trên validation + test. Đổi model không làm thay đổi điều này. Chênh lệch theo giới tính không
  kết luận được. Nhóm chỉ báo cáo, không đặt ngưỡng riêng theo nhóm; ưu đãi cho khách cao tuổi
  nên được xem lại bằng tay.
- **Giải thích:** SHAP cho biết model dựa vào đâu, trên thang log-odds. Đó không phải nguyên nhân
  khách rời đi.
- **Riêng tư:** không có ID khách trong đặc trưng hay nhãn số liệu; trang `/ui` không trả giới
  tính, tuổi hay nhãn churn.
- **Con người quyết định:** hệ thống chỉ gợi ý.
- **Chi tiết riêng tư và đạo đức:** `docs/MODEL_CARD.md`, mục *Data privacy* và *Ethical
  considerations* (tối thiểu hoá dữ liệu, các khoảng trống như thiếu đăng nhập và HTTPS, Luật Bảo vệ
  dữ liệu cá nhân có hiệu lực từ 01/01/2026).

## 8. Giá trị kinh doanh (dựa trên giả định)

Giả định: một cuộc gọi tốn 10 USD cộng một tháng cước làm ưu đãi, 30% khách churn được gọi sẽ ở
lại, một khách giữ được đáng 12 tháng cước. Trên validation, ngưỡng 0,37 cho lợi nhuận khoảng
26.649 USD so với không làm gì; ngưỡng tốt nhất (0,27) cho 26.774 USD, tức đường cong gần như
phẳng. Nếu chỉ 20% ở lại thì còn khoảng 8.429 USD. Các con số chi phí là minh hoạ.

## 9. Điểm mới và bài báo liên quan

Hai ý chính đã có người công bố năm 2026, nên nhóm trình bày đây là kiểm chứng độc lập kèm một hệ
thống triển khai đầy đủ, không phải phát hiện mới.

- Tanna và cộng sự, "Pocket Foundation Models" (arXiv:2605.18654): chưng cất foundation model dữ
  liệu bảng sang model nhỏ chạy CPU, trên 153 bộ dữ liệu.
- Roy, "The Hidden Costs of 99% Accuracy" (arXiv:2610.00118): SMOTE trước khi chia dữ liệu làm F1
  trên chính bộ Telco tăng giả 13,1 điểm phần trăm.

Nhóm chỉ đọc phần tóm tắt và trang HTML của hai bài, chưa đọc toàn văn.

## 10. Giới hạn

- v5 chưa có kết quả trên tập test, và không được chứng minh là hơn XGBoost.
- Dữ liệu là ảnh chụp một thời điểm, không phải dự báo 30 ngày. Chỉ 7.043 dòng nên khoảng tin cậy
  rộng (AP khoảng ±0,06 trên test).
- Hiệu quả của hành động gợi ý chưa được đo; cần thử nghiệm A/B thật.
- Hệ thống theo dõi drift của đầu vào và của điểm, nhưng không theo dõi độ chính xác sau triển
  khai vì chưa có nhãn thật quay về.
- Huấn luyện lại v5 cần tính lại điểm TabICL bằng tay.
- Mọi thứ chạy trên một máy; không có đăng nhập, TLS hay khả năng chịu lỗi.

## 11. Cách chạy

```bash
cp .env.example .env
make setup data train up smoke
```

Không muốn huấn luyện lại thì tải hai file `churn-model-v5.tar.gz` và `churn-model-v1.tar.gz` từ
GitHub release `models-v5` vào thư mục `dist/`, rồi chạy `make model-install` (kiểm tra mã SHA-256
và giải nén vào `models/`) và `make up`.

API và trang `/ui` ở `localhost:8000`, MLflow `:5001`, Prometheus `:9090`, Grafana `:3000`, Alertmanager
`:9093`. Lệnh khác: `make test`, `make retrain FORCE=1`, `make switch VERSION=v1`,
`make promote MV=<n>`.
