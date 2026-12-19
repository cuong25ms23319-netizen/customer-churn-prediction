# Customer Churn Prediction & Retention – Giải pháp đề xuất (bản đơn giản)

Nov 29, 2026 · @cuong

> Đây là bản đề xuất ban đầu, giữ lại để đối chiếu. Giải pháp cuối cùng: [SOLUTION.md](SOLUTION.md).

DDM501 – AI in Production · Topic 3 · 4 tuần · 3–4 thành viên · Trạng thái: bản đề xuất ban đầu (đã triển khai, kết quả thực tế xem README.md). Từ 2026-12-19 model production là E07, mạng MLP-PLR học từ TabICL; XGBoost là baseline và bản rollback

## Tóm tắt

Hệ thống nhận hồ sơ một khách hàng viễn thông và trả về điểm rủi ro churn, mức rủi ro, các yếu tố ảnh hưởng và một gợi ý hành động cho nhân viên chăm sóc. Toàn bộ chạy trên một máy bằng Docker Compose với 4 service: API, MLflow, Prometheus, Grafana.

Bản này đã được review chéo theo hai vai trò Data Scientist và MLOps; các thay đổi và lý do nằm ở mục "Kết quả review". Sáu quyết định chính:

- Model: so sánh Logistic Regression, XGBoost và một MLP nhỏ (PyTorch). Chọn model theo số liệu trên validation, không mặc định chọn Deep Learning.
- Lệch lớp (26,5% churn): class weight, tune threshold trên validation, calibration. Không SMOTE.
- Serving: FastAPI đọc model từ thư mục `models/<version>/`; đổi version bằng một biến môi trường. API không gọi MLflow lúc chạy.
- Monitoring: 5 metric, 6 panel Grafana, 2 alert demo bằng lỗi thật.
- CI/CD: GitHub Actions chạy test với một fixture model nhỏ tạo ngay trong CI; rollback 4 bước trong 1 phút.
- Tiến độ: "walking skeleton" — hết tuần 1 hệ thống đã chạy end-to-end, ba tuần sau chỉ thay stub bằng thật.

## Bài toán & phạm vi

Nhà mạng muốn biết khách nào sắp rời đi để nhân viên chăm sóc ưu tiên liên hệ thay vì gọi dàn trải. Hệ thống chỉ gợi ý; không tự gửi ưu đãi, không ngăn khách hủy dịch vụ.

Ví dụ: một khách hàng mới dùng 2 tháng, hợp đồng theo tháng, phí cao. Hệ thống trả điểm rủi ro, nêu các yếu tố làm tăng điểm và gợi ý nhân viên xem lại gói cước. Đây là ví dụ minh họa, không phải kết quả của model đã huấn luyện.

| Ai dùng | Làm gì |
| --- | --- |
| Nhân viên chăm sóc | Nhập hồ sơ khách, nhận điểm rủi ro, mức rủi ro, top yếu tố và gợi ý hành động |
| ML engineer | Train, so sánh, chọn model; theo dõi thí nghiệm trên MLflow |
| Operator | Xem dashboard, nhận alert, đổi hoặc rollback version model |

Chỉ tiêu thành công (mục tiêu đề ra, chưa đo):

| Cấp | Chỉ tiêu |
| --- | --- |
| Business | Top 10% khách có điểm cao nhất chứa nhiều churn gấp ≥ 2,5 lần chọn ngẫu nhiên (lift@10%); báo cáo trade-off precision/recall |
| Model | AP ≥ 0,60 (prevalence 0,265); ROC-AUC ≥ 0,82; recall ≥ 0,70 tại precision ≥ 0,50; Brier ≤ 0,14 sau calibration |
| System | `/predict` p95 < 100 ms (10 user đồng thời, 60 s, sau warm-up); `/explain` < 2 s; input sai trả 422; 2 alert demo được |

### Phạm vi để tránh overkill

Core: 1 dataset, 3 challenge (lệch lớp, feature engineering, explainability), 4 experiment, 1 API, 1 Docker Compose stack, 1 CI/CD pipeline và 1 monitoring dashboard. Làm đúng, đủ và hoàn chỉnh theo rubric; không cần hệ thống enterprise hay Deep Learning phức tạp.

Nếu còn thời gian ở tuần 4: Streamlit (chỉ gọi API), batch prediction, mô phỏng data drift.

Không làm: Postgres, drift worker, auto-retraining, Kubernetes, Kafka, Spark, uplift/A-B test, Autoencoder, One-Class SVM, Survival Analysis, dự báo 30 ngày thật (dataset là snapshot).

## Dữ liệu & xử lý

Dùng IBM Telco Customer Churn ([Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), [IBM GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)): 7.043 khách, 21 cột; 5.174 No Churn (73,5%) và 1.869 Churn (26,5%), kiểm tra lại sau khi tải. Pipeline: validate → split → fit preprocessing trên train → lưu cùng model. `customerID`, `gender`, `SeniorCitizen` không vào model; hai cột sau chỉ dùng để audit fairness.

### Validation (fail thì dừng pipeline và in báo cáo, không drop âm thầm)

1. Đủ 21 cột đúng tên; `tenure`, `MonthlyCharges`, `TotalCharges` parse được sang số.
2. `customerID` unique, không null.
3. `Churn` chỉ có Yes/No; tỷ lệ churn nằm trong [0,20; 0,35].
4. Mỗi cột categorical chỉ chứa giá trị khai báo trong `configs/schema.yaml`.
5. `tenure` trong [0, 72]; `MonthlyCharges` trong (0, 150]; `TotalCharges` ≥ 0.
6. `TotalCharges` rỗng chỉ chấp nhận khi `tenure` = 0 → gán 0 (khách mới chưa có hóa đơn; kỳ vọng 11 dòng). Không impute median cho trường hợp này.
7. Ghi SHA-256 của file, số dòng, tỷ lệ churn vào `data/manifest.json`.

### Split

Stratified theo `Churn`, tỷ lệ 70/15/15 (train ≈ 4.930, validation ≈ 1.056, test ≈ 1.057), seed 42. Lưu `customerID` từng tập vào `splits/split_v1.json`. Validation dùng cho bốn việc: early stopping, chọn model, fit calibration, chọn threshold. Test chạy đúng một lần cuối, không tuning gì sau đó. Chọn một tập validation thay vì out-of-fold vì đơn giản và dễ giải thích; bias lạc quan nhỏ được ghi vào limitations.

### Preprocessing

Một `ColumnTransformer`, fit trên train, lưu bằng joblib cùng model. Numeric (3 cột gốc + 3 feature mới) → impute median + `StandardScaler`. Categorical (14 cột) → impute most_frequent + `OneHotEncoder(handle_unknown='ignore')`. Sau encode khoảng 45 chiều, float32. XGBoost dùng cùng pipeline cho đồng nhất.

### Ba feature mới

| Feature | Công thức | Ý nghĩa |
| --- | --- | --- |
| `total_services` | Số dịch vụ đang dùng trong 9 cột dịch vụ (giá trị khác No / No internet service / No phone service), 0–9 | Khách dùng nhiều dịch vụ thường gắn bó hơn |
| `support_services` | Số cột = Yes trong OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, 0–4 | Dịch vụ hỗ trợ thường giảm churn |
| `charge_ratio` | `MonthlyCharges / (TotalCharges / max(tenure, 1))`; tenure = 0 → 1,0; clip [0,5; 2,0] | > 1 nghĩa là giá hiện tại cao hơn trung bình lịch sử (tín hiệu tăng giá) |

Chứng minh feature có ích: chạy LR và XGBoost hai lần trên cùng split (feature gốc vs gốc + 3 feature mới), một bảng 2×2 AP/ROC-AUC trên validation. Không cần chạy lại MLP cho phép so sánh này.

## Model & đánh giá

Bốn thí nghiệm trên cùng split và preprocessing; chọn model theo AP trên validation. Chênh dưới 0,01 coi là tương đương và chọn model đơn giản hơn. Mọi run log lên MLflow: params, metrics, seed, split id, git SHA.

| ID | Model | Cấu hình khởi điểm |
| --- | --- | --- |
| E00 | Dummy (prior) | Mốc tối thiểu |
| E01 | Logistic Regression | C = 1,0; `class_weight='balanced'`; max_iter 1000 |
| E02 | XGBoost | 400 cây; learning rate 0,05; depth 4; subsample 0,8; colsample 0,8; `scale_pos_weight` ≈ 2,77; early stopping 50 vòng theo aucpr trên validation |
| E03 | MLP (PyTorch) | d → 64 → ReLU → Dropout 0,2 → 32 → ReLU → Dropout 0,2 → 1 logit; AdamW lr 1e-3, weight decay 1e-4; batch 64; tối đa 100 epoch; early stopping patience 10 theo AP validation; `BCEWithLogitsLoss` không weight; 3 seed (42, 123, 2026), báo mean ± std |
| E04 | MLP weighted | Như E03 với `pos_weight = n_neg / n_pos` tính trên train |

### Xử lý lệch lớp (26,5% churn)

Quy trình: stratified split → so sánh model bằng AP/ROC-AUC (không phụ thuộc threshold) → class weight → tune threshold trên validation → Platt calibration trên validation cho model được chọn. Không SMOTE, không resample validation/test, không focal loss. Class weight áp cho cả ba model để so sánh công bằng.

Dự đoán trước cho E03 so với E04, ghi sẵn để không diễn giải sai: AP và ROC-AUC chênh dưới 0,01; Brier của E04 xấu hơn trước calibration vì score bị đẩy lên; recall tại ngưỡng 0,5 của E04 cao hơn nhiều, precision thấp hơn. Kết luận mong đợi: weight không đổi xếp hạng, chỉ dịch score; threshold mới là đòn bẩy chính.

### Threshold và metric

Threshold = giá trị nhỏ nhất đạt recall ≥ 0,70 với precision ≥ 0,50 trên validation; không có thì lấy max F1 và báo trade-off. Khóa threshold trước khi chạy test. Metric chính là AP; phụ là ROC-AUC, Brier sau calibration, recall/precision/F1 tại threshold đã chọn, confusion matrix, Recall@10% và lift@10%, CPU latency. Test cuối chạy bootstrap 1.000 lần để có CI 95%.

| Model | AP val | ROC-AUC val | Recall / Precision @ threshold | Brier (sau calib.) | AP test (CI 95%) |
| --- | --- | --- | --- | --- | --- |
| E00 Dummy | TBD | TBD | TBD | TBD | TBD |
| E01 LR | TBD | TBD | TBD | TBD | TBD |
| E02 XGBoost | TBD | TBD | TBD | TBD | TBD |
| E03 MLP (3 seed) | TBD ± | TBD ± | TBD | TBD | TBD |
| E04 MLP weighted | TBD ± | TBD ± | TBD | TBD | TBD |

Mục tiêu thực tế cho dataset này (không phải kết quả): ROC-AUC ≥ 0,82 (thường thấy 0,84–0,86), AP ≥ 0,60 (thường 0,62–0,68), recall ≥ 0,70 tại precision ≥ 0,50, F1 ≥ 0,58, Brier ≤ 0,14, lift@10% ≥ 2,5.

### SHAP

| Model | Explainer | Ghi chú |
| --- | --- | --- |
| LR | `LinearExplainer` | Chính xác, tức thì |
| XGBoost | `TreeExplainer`, output log-odds | Chính xác |
| MLP | `GradientExplainer` với background 100 dòng train (seed 42), trên logit | Dự phòng: `PermutationExplainer` nếu lỗi version; pin shap ở tuần 2 |

Gộp các cột one-hot về feature gốc bằng tổng SHAP cùng prefix (`Contract_*` → `Contract`). Global = trung bình |SHAP| trên 500 dòng validation; local = top 5 yếu tố ± cho một khách. Đơn vị là log-odds, không phải % xác suất; không dùng từ "nguyên nhân".

## Kiến trúc hệ thống

Hiểu đơn giản: dữ liệu được kiểm tra, chia tập, xử lý rồi huấn luyện. Nhóm chọn model theo validation, đánh giá test một lần, rồi đóng gói model cùng preprocessing vào thư mục `models/v1/`.

FastAPI chỉ đọc thư mục đó theo `MODEL_VERSION`, nên MLflow có thể tắt mà serving và rollback vẫn chạy. Prometheus thu thập `/metrics` của API, Grafana hiển thị dashboard và đánh giá 2 alert; GitHub Actions chạy test và build image.

| Công nghệ | Dùng để làm gì | Vì sao chọn / đánh đổi |
| --- | --- | --- |
| Pandas, scikit-learn | Xử lý dữ liệu, preprocessing, Logistic Regression | Đơn giản; một pipeline dùng chung cho mọi model |
| XGBoost | Model mạnh cho dữ liệu bảng | Mốc so sánh cho MLP |
| PyTorch | MLP nhỏ (Deep Learning) | Chạy CPU; dataset nhỏ có thể nghiêng về ML cổ điển |
| MLflow | Lưu kết quả các lần train | SQLite, chỉ dùng offline; không cần Postgres |
| Thư mục model bundle | Preprocessor + model + metadata theo version | API độc lập với MLflow; rollback = đổi một biến môi trường |
| FastAPI, Pydantic, SHAP | API, kiểm tra input, giải thích | Có Swagger sẵn để demo, không cần frontend riêng |
| Docker Compose | Chạy 4 service cùng nhau | Demo một máy; không chịu lỗi như hệ phân tán, Kubernetes là future work |
| Prometheus, Grafana | Giám sát và cảnh báo | Alert đánh giá trong Prometheus; không cần Alertmanager |
| Pytest, GitHub Actions | Kiểm thử và CI/CD | Deploy thủ công nếu không có host |

## API & gợi ý giữ chân

FastAPI với 6 endpoint. `/predict` trả điểm, mức rủi ro, version và một gợi ý; `/explain` tách riêng để không làm chậm `/predict`.

| Method | Endpoint | Trả về |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/ready` | `{"status": "ready", "model_version": "v1"}`; 503 nếu bundle không load được |
| POST | `/predict` | `churn_score`, `risk_level`, `threshold`, `model_version`, `suggested_action` |
| POST | `/explain` | Top yếu tố ± (log-odds) cho cùng input |
| GET | `/metrics` | Prometheus |
| GET | `/docs` | Swagger |

Request gồm 17 trường (không có `customerID`, `gender`, `SeniorCitizen`). Pydantic kiểm tra kiểu và category hợp lệ; sai trả 422. Ví dụ response (minh họa, không phải kết quả thật):

```json
{"churn_score": 0.78, "risk_level": "high", "threshold": 0.45, "model_version": "v1", "suggested_action": "Review contract and service plan"}
```

`churn_score` là xác suất đã calibrate. Nếu bỏ calibration thì đổi tên thành `risk_score` và ghi rõ không phải xác suất. Mức rủi ro minh họa: low < 0,35; medium 0,35–0,65; high ≥ 0,65 (chốt lại theo validation).

| Điều kiện | Gợi ý cho nhân viên |
| --- | --- |
| high + Contract = Month-to-month | Trao đổi gói hợp đồng dài hạn |
| high + MonthlyCharges thuộc top 25% | Rà soát gói cước phù hợp hơn |
| tenure ≤ 6 | Kiểm tra trải nghiệm onboarding |
| TechSupport = No | Tư vấn dịch vụ hỗ trợ |
| low | Chăm sóc định kỳ |

Gợi ý là giả thuyết để nhân viên xem xét, không phải can thiệp đã chứng minh. Không dùng gender hay tuổi trong rule.

## MLOps: bundle, MLflow, Docker Compose, monitoring, CI/CD, rollback

Serving chỉ phụ thuộc một thư mục model trên volume; MLflow chỉ dùng offline; 4 service; đổi version model bằng một biến môi trường. Training và serving dùng cùng một Docker image để không lệch dependency.

### Model bundle

Một thư mục `models/<version>/` gồm 3 file: `preprocessor.joblib` (ColumnTransformer đã fit), `model.pt` hoặc `model.joblib`, và `metadata.json` (model_type, version, input_dim, threshold, danh sách feature + category hợp lệ, metrics validation, git_sha, mlflow_run_id, created_at). API đọc `MODEL_DIR=/models/${MODEL_VERSION}` khi khởi động; load lỗi thì `/ready` trả 503 và container unhealthy. API không gọi MLflow lúc chạy nên rollback không cần MLflow sống.

### MLflow

Chỉ tracking và lưu artifact offline. SQLite trên volume, không cần Postgres. Chạy với `--serve-artifacts` để trainer chỉ cần `MLFLOW_TRACKING_URI=http://mlflow:5000`, không phải mount chung thư mục artifact. Mỗi run log params, metrics, plot và copy bundle; `metadata.json` ghi `mlflow_run_id` để truy ngược. Model Registry là tùy chọn.

### Docker Compose: 4 service + 1 profile

| Service | Port | Volume | Ghi chú |
| --- | --- | --- | --- |
| api | 8000 | `./models:/models:ro` | healthcheck `/ready`; uvicorn 1 worker |
| mlflow | 5000 | `mlflow-data:/mlflow` | SQLite + artifacts |
| prometheus | 9090 | `./monitoring/prometheus` (ro), `prom-data` | scrape `api:8000/metrics` mỗi 15 s; đọc `alerts.yml` |
| grafana | 3000 | provisioning, dashboards, `grafana-data` | dashboard từ file JSON trong repo |
| trainer (profile `train`) | – | `./models`, `./data` | cùng image với api, command khác |

`.env.example`: `MODEL_VERSION=v1`, `IMAGE_TAG=local`, `GF_SECURITY_ADMIN_PASSWORD=admin`, `MLFLOW_TRACKING_URI=http://mlflow:5000`. Không cần Postgres, drift worker, Streamlit, Alertmanager, nginx.

### Metrics (prometheus_client, middleware ~30 dòng)

| Metric | Type | Labels |
| --- | --- | --- |
| `http_requests_total` | Counter | route, method, status |
| `http_request_duration_seconds` | Histogram (bucket mặc định) | route |
| `churn_score` | Histogram (bucket 0,1 … 1,0) | model_version |
| `churn_predictions_total` | Counter | risk_level, model_version |
| `model_info` | Gauge = 1 khi đã load | model_version |

`route` là path template (`/predict`), không bao giờ là customer ID. Uvicorn 1 worker để không cần multiprocess mode.

### Grafana: 6 panel

1. Requests/s theo route: `sum by (route) (rate(http_requests_total[1m]))`
2. Error rate %: `(sum(rate(http_requests_total{status=~"5.."}[5m])) or vector(0)) / clamp_min(sum(rate(http_requests_total[5m])), 0.001) * 100`
3. p95 `/predict`: `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{route="/predict"}[5m])))`
4. Phân bố `churn_score` (bar gauge): `sum by (le) (increase(churn_score_bucket[1h]))`
5. Tỷ lệ high-risk: `sum(rate(churn_predictions_total{risk_level="high"}[15m])) / sum(rate(churn_predictions_total[15m]))`
6. Model version (stat từ `model_info`) và alert đang firing (table từ `ALERTS{alertstate="firing"}`)

Provisioning từ file: datasource trỏ `http://prometheus:9090`, dashboard export thành `churn-api.json` commit vào repo. `docker compose up` là có dashboard, không click tay.

### Alert: 2 rule (Prometheus tự đánh giá, không cần Alertmanager)

```yaml
- alert: ApiDown
  expr: up{job="churn-api"} == 0
  for: 1m
- alert: HighErrorRate
  expr: (sum(rate(http_requests_total{job="churn-api",status=~"5.."}[5m])) or vector(0))
        / clamp_min(sum(rate(http_requests_total{job="churn-api"}[5m])), 0.001) > 0.01
  for: 2m
```

`or vector(0)` để biểu thức trả 0 thay vì "no data" khi chưa có lỗi nào. Demo: `docker compose stop api` → sau 1 phút ApiDown firing → `start` → resolved. Demo lỗi thật: đặt `MODEL_VERSION=v9` (không tồn tại) → `/predict` trả 503 → gửi 50 request → HighErrorRate firing → sửa về `v1` → resolved. Chụp Prometheus `/alerts`, panel Grafana và log container làm bằng chứng.

### CI/CD (GitHub Actions)

| Workflow | Khi nào | Làm gì |
| --- | --- | --- |
| `ci.yml` | PR và push main | ruff → pytest unit + data → tạo fixture bundle từ 300 dòng synthetic (~2 s) → pytest integration + model bằng TestClient với `MODEL_VERSION=test-fixture` → docker build → `docker compose config`. Dưới 5 phút, không dựng Compose |
| `release.yml` | push main | build và push `ghcr.io/<org>/churn-api:<git-sha>` + `latest` |
| `deploy.yml` | `workflow_dispatch` (image_tag, model_version) | có self-hosted runner: `compose pull` → `up -d api` → `curl -f /ready`; không có: workflow vẫn tồn tại, README ghi rõ deploy thủ công, không claim auto-deploy |

Tách release: code release = `IMAGE_TAG` (git SHA), model release = `MODEL_VERSION`. File `.env` chính là release manifest, ghi lại trong `docs/RELEASES.md`.

### Rollback: 4 bước, khoảng 1 phút

1. Sửa `MODEL_VERSION=v2` thành `v1` trong `.env`.
2. `docker compose up -d api` (recreate container).
3. `curl localhost:8000/ready` thấy `model_version: v1`; gửi 1 request `/predict`.
4. Panel `model_info` trên Grafana đổi sang v1; chụp màn hình.

Tuần 3 cố tình tạo v1 (champion) và v2 (MLP) để demo v1 → v2 → v1, thấy cả promote lẫn rollback. Rollback code làm tương tự với `IMAGE_TAG`.

### Repo và runbook

```text
src/churn/{data,features,train,evaluate,bundle,explain,rules}.py
api/{main,schemas,metrics}.py
tests/{unit,data,model,integration}/
scripts/{make_fixture_bundle.py,load_test.py,smoke.sh}
configs/{train.yaml,schema.yaml}   models/   data/raw/   examples/customer.json
monitoring/prometheus/{prometheus.yml,alerts.yml}
monitoring/grafana/{provisioning/,dashboards/churn-api.json}
.github/workflows/{ci,release,deploy}.yml
Dockerfile  docker-compose.yml  requirements.txt  .env.example
README.md  ARCHITECTURE.md  CONTRIBUTING.md  docs/{SOLUTION_PROPOSAL,RELEASES}.md
```

```bash
cp .env.example .env                      # MODEL_VERSION=v1
# copy Telco CSV vào data/raw/
docker compose up -d mlflow
docker compose --profile train run --rm trainer \
  python -m churn.train --config configs/train.yaml --version v1   # log MLflow, ghi models/v1/
docker compose up -d api prometheus grafana
curl -f localhost:8000/ready
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @examples/customer.json
# MLflow :5000 · Prometheus :9090/alerts · Grafana :3000
pytest -q && bash scripts/smoke.sh && python scripts/load_test.py
```

## Testing

Bốn nhóm test. CI chạy với fixture model nhỏ tạo trong CI; test trên bundle thật và load test chạy thủ công, kết quả ghi vào README.

| File | Kiểm tra gì | Chạy ở |
| --- | --- | --- |
| `tests/unit/test_features.py` | `total_services`, `support_services`, `charge_ratio` đúng trên vài dòng tự tạo | CI |
| `tests/unit/test_rules.py` | Rule trả đúng gợi ý; score sát ngưỡng ra đúng risk_level | CI |
| `tests/data/test_validation.py` | Thiếu cột, target lạ, duplicate ID, TotalCharges không phải số → bị từ chối | CI |
| `tests/model/test_bundle.py` | Bundle load được; input_dim khớp preprocessor; output trong [0, 1]; cùng input ra cùng output | CI (fixture) + thủ công (bundle thật) |
| `tests/model/test_gate.py` | AP validation ≥ gate trong config; không đạt thì chặn export | Bước trainer |
| `tests/integration/test_api.py` | `/predict` hợp lệ → 200 đúng schema; thiếu field hoặc category lạ → 422; `/ready` 503 khi version sai; `/explain` trả contributions; `/metrics` có `http_requests_total` | CI (fixture) |
| `scripts/smoke.sh`, `scripts/load_test.py` | curl `/ready` + `/predict` trên Compose thật; 10 user × 60 s sau warm-up, in p95 và tỷ lệ 5xx | Thủ công, ghi README |

Bằng chứng nộp: screenshot GitHub Actions xanh, output pytest và coverage, bảng p95 / tỷ lệ 5xx từ load test kèm cấu hình máy.

## Responsible AI

`gender` và `SeniorCitizen` không vào model. Fairness đo theo equalized odds trên validation + test gộp, có khoảng tin cậy; không kết luận khi cỡ mẫu không đủ.

| Chủ đề | Cách làm |
| --- | --- |
| Fairness | Gap TPR và FPR giữa nhóm (gender; SeniorCitizen) tại cùng threshold toàn cục. Tính trên validation + test gộp (~2.100 dòng, ~340 senior, ~140 senior churn), bootstrap 1.000 lần → CI 95% cho từng gap, kèm số lượng mỗi nhóm |
| Khi nào cần xem xét | CI của gap không chứa 0 và \|gap\| > 0,10. CI chứa 0 → ghi "không kết luận được với cỡ mẫu này", không bịa kết luận |
| Selection rate | Báo cáo nhưng không coi là lỗi: senior churn ~42% so với ~24%, nên model đúng sẽ gắn cờ senior nhiều hơn. Gender dự kiến không có gap |
| Nếu có gap | Ablation có/không sensitive attribute, xem lại dữ liệu và lỗi model. Không tự đặt threshold riêng theo nhóm; đó là quyết định chính sách cần phê duyệt |
| Privacy | Không customerID trong feature hay metric label; không credential trong Git; log tối thiểu; dữ liệu mẫu công khai |
| Explainability | SHAP là đóng góp của model trên thang log-odds, không phải nguyên nhân; ghi rõ trong UI và model card |
| Human oversight | Nhân viên quyết định; không ngăn khách hủy; không ưu đãi phân biệt theo gender/tuổi |
| Giới hạn | Dataset là snapshot, không phải dự báo 30 ngày; 7.043 dòng nên CI rộng; hiệu quả giữ chân chưa chứng minh (cần A/B test thật) |

## Kế hoạch 4 tuần & phân công

Hết tuần 1 hệ thống đã chạy end-to-end với API stub (walking skeleton); ba tuần sau chỉ thay stub bằng thật và thêm bằng chứng. Rủi ro tích hợp được giải quyết sớm thay vì dồn vào tuần 3.

| Tuần | Việc | Hết tuần phải có |
| --- | --- | --- |
| 1 | Repo + CI (ruff, unit test placeholder); data validation, split, preprocessing; LR + XGBoost baseline log MLflow; Dockerfile + Compose với API stub đọc fixture bundle; Prometheus scrape; Grafana 1 panel | `docker compose up` chạy trên máy mọi thành viên; CI xanh; MLflow có ≥ 2 run |
| 2 | MLP E03/E04 (3 seed); so sánh feature; chọn threshold + calibration; SHAP; bảng fairness; export `models/v1`; API serve model thật; integration test với fixture trong CI | `/predict` và `/explain` chạy model thật; v1 đóng băng; bảng metric validation |
| 3 | Dashboard 6 panel; 2 alert + demo; `release.yml`, `deploy.yml`; bundle v2; rollback runbook; data/model test; README + ARCHITECTURE nháp | Screenshot alert firing/resolved; rollback v1 → v2 → v1 đã tập; CI chạy đủ 4 nhóm test |
| 4 | Chạy test set một lần (bootstrap CI); load test p95; hoàn thiện docs + limitations; slides; tập demo 2 lần; backup screenshot | Checklist tick hết |

| Thành viên | Phụ trách chính | Review chéo |
| --- | --- | --- |
| M1 Data & tests | data, features, `tests/data` + `tests/unit`, script fixture | integration test |
| M2 Modeling | train / evaluate / explain, MLflow, export bundle, fairness | model test, model card |
| M3 API & integration | `api/`, rules, integration test, smoke, load test | README |
| M4 Platform | Dockerfile, Compose, monitoring, CI/CD, rollback, runbook | ARCHITECTURE |

Nhóm 3 người: gộp M3 + M4 thành "API & platform"; M1 nhận thêm integration test. Mọi thành viên có commit có ý nghĩa và có phần trong demo.

Bài trình bày 19 phút: bài toán (2) · kiến trúc (3) · so sánh model và xử lý lệch lớp (4) · Responsible AI (2) · demo live: predict, explain, alert, rollback (6) · kết quả và giới hạn (2); sau đó 10 phút Q&A.

## Rủi ro & cách xử lý

| Rủi ro | Cách xử lý |
| --- | --- |
| MLP thua XGBoost | Là kết quả hợp lệ; champion chọn theo AP; MLP làm v2 để demo promote và rollback |
| shap không tương thích PyTorch | Pin version tuần 2; `GradientExplainer` chính, `PermutationExplainer` dự phòng |
| Tuần 3 quá tải | Walking skeleton từ tuần 1; không làm Streamlit, batch, Postgres |
| Lệch dependency giữa train và serve | Cùng một Docker image; pin `requirements.txt` |
| Không có host để deploy | `release.yml` push image; deploy thủ công bằng Compose; ghi rõ giới hạn, không claim auto-deploy |
| Kết quả nhiễu vì 7.043 dòng | 3 seed + bootstrap CI; chênh < 0,01 coi là tương đương |
| Fairness không kết luận được | Gộp validation + test; báo CI; viết "không kết luận" thay vì bịa |
| Demo trục trặc | Backup screenshot và log; tập demo 2 lần ở tuần 4; phân biệt backup với live |

## Kết quả review

Review chéo (Data Scientist, MLOps) tìm ra 16 điểm cần sửa; 14 thay đổi đã được đưa vào bản này (AP-based targets, class weight cho mọi model, `charge_ratio` thay `tenure_group`, MLP 3 seed + bootstrap CI, Platt calibration bắt buộc, fairness trên val+test gộp, 7 check validation, SHAP explainer chốt theo model, model bundle theo `MODEL_VERSION`, `/ready` trả version + gauge `model_info`, thêm metric model và alert `HighErrorRate`, fixture bundle synthetic trong CI, service `trainer` cùng image, walking skeleton + p95 < 100 ms + runbook rollback).

Bỏ hoặc hoãn: hyperparameter search, SMOTE, embedding, autoencoder/one-class, isotonic calibration, Postgres, drift worker, Streamlit, batch endpoint, Alertmanager, auto-retraining, auth/TLS (ghi vào limitations).

## Checklist nộp bài theo rubric DDM501

- [ ] A. Problem Definition (10%)
- [ ] B. System Design (15%)
- [ ] C. Implementation (40%)
- [ ] D. Testing & CI/CD (15%)
- [ ] E. Responsible AI (10%)
- [ ] F. Documentation (10%)
- [ ] Repo public hoặc đã thêm giảng viên; commit có ý nghĩa từ mọi thành viên
- [ ] Bảng metric thật kèm CI 95%; bảng so sánh feature; learning curve MLP
- [ ] Load test p95 kèm cấu hình máy; screenshot alert firing và resolved; screenshot rollback
- [ ] Slides 15–20 phút, demo live, 10 phút Q&A; backup screenshot đã chuẩn bị
