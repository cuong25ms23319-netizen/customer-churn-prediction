# Plan: tự động hoá 4 phần MLOps còn thiếu

> **Trạng thái 2026-12-05: đã triển khai cả 4 phase** và đã kiểm tra trên Docker (số đo trong
> `docs/DEMO_SCRIPT.md`). Những chỗ khác với plan ban đầu:
> - Registry đăng ký thẳng thư mục bundle (`runs:/<id>/bundle`), không bọc pyfunc. Cách này đơn
>   giản hơn, và MLflow 3.18 vẫn quản lý version, alias và cho tải về.
> - Bộ hẹn giờ retrain là vòng lặp Python (`python -m churn.retrain schedule`), không dùng
>   `supercronic`, để image không phải thêm binary.
> - `make promote` chỉ đổi alias. `docs/RELEASES.md` vẫn chỉ ghi lần đổi model đang phục vụ
>   (do `make switch` hoặc deploy agent ghi).
> - Dữ liệu demo cho retrain sinh bằng `scripts/make_incoming_sample.py`, chỉ lấy từ tập train,
>   để không rò rỉ tập test.
> - Panel drift chỉ hiện 8 trường lệch nhiều nhất; PSI chỉ tính khi có ít nhất 100 request trong
>   15 phút.

Mục tiêu: lấp 4 giới hạn đang ghi trong README: deploy production làm tay, chưa có phát hiện
drift, chưa có model registry, train lại phải chạy tay. Không thêm dịch vụ nặng (Kubernetes,
Airflow, Alertmanager); dùng lại MLflow, Prometheus, Grafana, Docker Compose, GitHub Actions
đã có.

Thứ tự làm theo phụ thuộc: **Registry → Drift → Retrain theo lịch → Deploy tự động**. Registry
là nền: retrain đăng ký model mới vào đó, deploy đọc alias `champion` từ đó.

```
 dữ liệu mới / lịch / cảnh báo drift
            │
            ▼
   [3] retrain job ──► MLflow Registry (alias challenger) ──► người duyệt: alias champion
                                                                     │
   [2] drift (Prometheus) ◄── /metrics ◄── API ◄── [4] deploy agent ◄┘  (+ image tag từ release.yml)
```

## Phase 1. Model registry (MLflow Model Registry)

MLflow server hiện có (SQLite) đã hỗ trợ registry; chỉ chưa dùng.

**Làm gì**
- `src/churn/registry.py`:
  - Đóng gói bundle thành MLflow pyfunc `ChurnBundleModel`: lớp mỏng gọi `load_bundle` và
    `predict_proba`, với `artifacts={"bundle": <thư mục bundle>}`. Bundle vẫn giữ nguyên định
    dạng; registry chỉ là nơi lưu và đánh phiên bản.
  - `register(bundle_dir, run_id)`: đăng ký vào registered model `churn-model`. Gắn tag
    `bundle_version`, `model_type`, `val_ap`, `git_sha`, `split_id`, `fairness_flag`.
  - `set_alias(version, "champion" | "challenger")`, `resolve(alias)`.
- `churn.train`: sau khi lưu bundle và log MLflow, gọi `register()` và gán alias `challenger`.
  Không bao giờ tự gán `champion`.
- `scripts/fetch_model.py --alias champion`: tải bundle từ registry về `models/<bundle_version>/`
  (ghi vào thư mục tạm rồi rename, như `save_bundle`), sau đó chạy `load_bundle` để kiểm tra
  5 dòng golden. Sai thì xoá và báo lỗi.
- `make promote VERSION=<n>`: chuyển alias `champion`, ghi lý do và người duyệt vào tag, thêm
  một dòng vào `docs/RELEASES.md`.
- Backfill: đăng ký `v1` (alias `champion`) và `v2` (alias `challenger`) từ run hiện có.

**Kiểm thử**
- Unit test với MLflow file store tạm (`tmp_path`), không cần server: đăng ký, gán alias,
  resolve, tải về rồi qua golden. Bundle hỏng phải bị từ chối.
- Giữ nguyên các test hiện có. API vẫn đọc thư mục `models/`, nên không đổi đường chạy chính.

**Xong khi**
- MLflow UI có `churn-model` gồm version 1 (v1, champion) và version 2 (v2, challenger).
- `make promote VERSION=2` rồi `make promote VERSION=1` chạy được, mỗi lần ghi vào
  `RELEASES.md`.

## Phase 2. Phát hiện drift (Prometheus, PSI)

Chưa có nhãn thật sau khi dự đoán, nên chỉ đo được **data drift** (đầu vào) và **prediction
drift** (phân bố điểm), không đo được độ chính xác thật. Ghi rõ giới hạn này.

**Làm gì**
- Lúc train, `churn.train` ghi `reference.json` vào bundle:
  - Cột số `tenure`, `MonthlyCharges`, `TotalCharges`: 10 bin theo phân vị của tập train.
  - 14 cột phân loại: tần suất từng giá trị.
  - Điểm churn trên validation: dùng cùng mốc bucket như histogram `churn_score`.
  - Đây là thông tin tổng hợp, không có dòng khách nào.
  - `bundle_format` tăng 1. Bundle cũ không có file này thì API tắt drift cho bundle đó, không
    lỗi.
- API (`api/metrics.py`):
  - Counter `churn_feature_bin_total{feature,bin,model_version}`, tăng ở mỗi `/predict`.
  - Gauge `churn_feature_reference{feature,bin,model_version}`, set khi nạp bundle.
  - Khoảng 80 series, chỉ là nhãn danh mục, không có ID khách.
- Prometheus recording rule `churn:feature_psi:1h`, tính PSI theo từng feature:
  `sum by (feature) ((p - q) * ln(clamp_min(p, 1e-4) / clamp_min(q, 1e-4)))`, trong đó `p` là
  tỷ lệ bin của 1 giờ gần nhất và `q` là reference. Tương tự `churn:score_psi:1h`.
- Alert `FeatureDrift`: PSI > 0,2 với ít nhất 200 dự đoán trong cửa sổ, kéo dài 15 phút. Demo
  dùng cửa sổ ngắn hơn, giống cách hiện tại.
- Grafana:
  - Ops: panel "Drift by feature" (bảng PSI, ngưỡng 0,1 vàng, 0,2 đỏ) và "Score drift".
  - Executive: thẻ "Dữ liệu còn giống lúc train không?" bằng lời thường.
- `scripts/demo_traffic.sh --drift`: gửi dữ liệu lệch (toàn hợp đồng tháng, cước cao) để demo
  cảnh báo bật.

**Kiểm thử**
- Unit test: tính PSI ở Python khớp công thức (0 khi giống hệt, > 0,2 khi lệch rõ). Bin của
  giá trị ngoài khoảng train.
- `promtool test rules` cho recording rule và alert, dùng chuỗi giả lập.
- Integration: sau N lần `/predict` thì counter tăng đúng bin; bundle không có
  `reference.json` thì không lỗi.

**Xong khi**
- Traffic bình thường cho PSI < 0,1. `--drift` làm `FeatureDrift` bật trong khoảng thời gian đo
  được, rồi tắt khi traffic về bình thường. Thời gian được ghi vào `DEMO_SCRIPT.md`.

## Phase 3. Train lại theo lịch

Dữ liệu IBM là bản tĩnh, nên train lại trên cùng dữ liệu ra cùng model. Job phải **bỏ qua khi
dữ liệu không đổi**, và chỉ train khi có dữ liệu mới hoặc khi bị gọi tay.

**Làm gì**
- `scripts/retrain.sh`, chạy trong container trainer:
  1. Kiểm tra `data/incoming/*.csv` (thư mục nhận dữ liệu mới). Gộp, validate schema, tính
     SHA-256. Hash trùng lần train trước thì thoát, mã 0, log "no new data".
  2. Train với version kế tiếp (`v3`, `v4`...).
  3. **Cổng chất lượng**: AP val ≥ AP của champion − 0,01; 5 dòng golden đạt; chênh FPR theo
     nhóm không tệ hơn champion quá 0,05. Không đạt thì không đăng ký, và ghi lý do.
  4. Đạt thì đăng ký vào registry với alias `challenger`. **Không tự promote**: người duyệt
     chạy `make promote`.
- Lịch: service `retrainer` trong Compose (profile `ops`), dùng `supercronic` với crontab
  `0 2 * * 1` (2 giờ sáng thứ Hai). Chỉ ghi vào `models/` và MLflow, không cần quyền Docker.
- `make retrain` để chạy tay hoặc chạy khi `FeatureDrift` bật. Runbook trong annotation của
  alert chỉ tới lệnh này.
- Trạng thái mỗi lần chạy ghi ra `ops/status/retrain.json`. Service nhỏ `ops-exporter`
  (profile `ops`, `prometheus_client`) đọc thư mục này và phát `churn_retrain_last_run_timestamp`,
  `churn_retrain_last_status` cho Prometheus scrape. Prometheus không tự đọc textfile khi không
  có node_exporter, nên cần exporter này. Grafana có panel "Lần train gần nhất".
- Test set vẫn khoá: retrain chỉ dùng train/validation, không đụng split test.

**Kiểm thử**
- Unit test cho cổng chất lượng: đạt, trượt AP, trượt fairness, trượt golden.
- Test "không có dữ liệu mới thì không làm gì".
- Chạy thử thật bằng một CSV mẫu đặt vào `data/incoming/`.

**Xong khi**
- Đặt file mới vào `data/incoming/` rồi chạy `make retrain`: có `v3` alias `challenger` trong
  MLflow.
- Chạy lại lần nữa thì log "no new data".

## Phase 4. Deploy production tự động (GitOps, kéo về)

Không có server production riêng, nên deploy tới **máy demo/host** đang chạy Compose. Không mở
cổng vào và không dùng self-hosted runner, vì repo public sẽ cho phép code lạ chạy trên máy.
Thay vào đó máy host **tự kéo** trạng thái mong muốn.

**Làm gì**
- `deploy/production.env`, commit trong repo, là **trạng thái mong muốn**: `IMAGE_TAG=<sha>`,
  `MODEL_ALIAS=champion`. Muốn deploy thì mở PR sửa file này. CI xanh và 1 review là gate;
  merge vào `main` là deploy.
- `release.yml` (đã có) đẩy image. Thêm bước mở PR tự động cập nhật `IMAGE_TAG` trong
  `deploy/production.env`. Người duyệt merge.
- GitHub Environment `production` có required reviewer cho `deploy.yml` (bản diễn tập), để lần
  duyệt hiện trên GitHub.
- `scripts/deploy_agent.sh`, chạy trên host bằng cron hoặc launchd, mỗi 5 phút:
  1. `git fetch` rồi đọc `deploy/production.env` trên `origin/main`.
  2. Resolve `MODEL_ALIAS` qua registry (MLflow ở `localhost:5001`) rồi `fetch_model.py`
     (kiểm golden).
  3. So với đang chạy. Giống thì thoát.
  4. Khác: ghi `.env` mới, `docker compose pull api`, `up -d --wait api`, assert `/ready` đúng
     version, chạy `smoke.sh`.
  5. **Tự rollback**: nếu bước 4 lỗi thì khôi phục `.env` cũ, `up` lại, rồi ghi cả hai sự kiện
     vào `RELEASES.md`.
  6. Ghi `ops/status/deploy.json`. `ops-exporter` phát `churn_deploy_last_status`. Alert
     `DeployFailed`.
- `make deploy-once` để chạy agent một lần (demo).

**Kiểm thử**
- Test agent bằng bats hoặc pytest với `docker` và `curl` giả: không đổi thì no-op; đổi thì
  deploy; smoke lỗi thì rollback.
- Diễn tập thật:
  - Merge PR đổi alias hoặc tag → agent deploy trong ≤ 5 phút.
  - Cố ý đặt một image tag hỏng → agent tự rollback.

**Xong khi**
- Đổi `champion` sang version 2 bằng PR → API phục vụ v2 mà không ai gõ lệnh trên máy.
- Có ảnh minh chứng cả rollback tự động.

## Ước lượng, rủi ro, thứ tự

| Phase | Công sức | Rủi ro chính | Cách giảm |
| --- | --- | --- | --- |
| 1 Registry | 0,5–1 ngày | Định dạng pyfunc khác version MLflow | Ghim MLflow 3.18 như hiện tại; test với file store |
| 2 Drift | 1–1,5 ngày | PromQL PSI khó đọc, nhiễu khi ít traffic | `promtool test rules`; ngưỡng tối thiểu 200 dự đoán |
| 3 Retrain | 1 ngày | Dữ liệu tĩnh nên khó demo | Thư mục `data/incoming/` + CSV mẫu; cổng chất lượng rõ ràng |
| 4 Deploy | 1–1,5 ngày | Agent trên máy cá nhân; xung đột với `make switch` | Kéo về, không cổng vào; `make switch` giữ cho demo tay, agent tắt mặc định |

Tổng khoảng 4–5 ngày cho 1 người. Ba phase đầu độc lập về file, có thể chia cho 3 thành viên
(mỗi người một nhánh và PR, cũng là commit có ý nghĩa cho phần chấm nhóm). Phase 4 làm sau
cùng.

Không làm trong plan này: Kubernetes, Alertmanager webhook để tự gọi retrain, canary/A-B traffic
split, đo độ chính xác online (cần nhãn thật).

Sau khi xong: cập nhật README (bỏ 4 dòng ở mục Limitations), `ARCHITECTURE.md` (sơ đồ mới),
`DEMO_SCRIPT.md` (thêm bước drift và auto-deploy), model card (giới hạn của drift).
