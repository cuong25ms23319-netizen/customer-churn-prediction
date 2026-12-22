# Xử lý cảnh báo

Cảnh báo chỉ báo, người vận hành xử lý. Ngoại lệ duy nhất: khi deploy lỗi, deploy agent tự thử quay về
bản cũ trước rồi mới báo. Luật nằm ở `monitoring/prometheus/alerts.yml`, xem trạng thái tại
`http://localhost:9090/alerts`.

Prometheus gửi cảnh báo tới **Alertmanager** (`http://localhost:9093`, cấu hình ở
`monitoring/alertmanager/`). Alertmanager gửi một tin vào nhóm Telegram khi cảnh báo bắt đầu kêu và
một tin khi hết, kèm việc cần làm lấy từ bảng dưới đây. Trang `/ui` có nút "Cảnh báo" dẫn tới
Alertmanager và hiện số cảnh báo đang kêu.

## Cài Telegram (một lần, khoảng 5 phút)

1. Trong Telegram, chat với `@BotFather`, gõ `/newbot`, đặt tên. BotFather trả về một token.
2. Tạo một nhóm (ví dụ "Churn alerts"), thêm bot vào nhóm, gửi một tin bất kỳ trong nhóm.
3. Ghi token vào file `.env` (file này không lên git): `TELEGRAM_BOT_TOKEN=<token>`.
4. Chạy `make telegram-chat-id`, chép dòng `TELEGRAM_CHAT_ID=...` của nhóm vào `.env`.
5. Chạy `docker compose up -d alertmanager`, rồi `make alert-test`. Trong vài giây nhóm nhận một
   tin "ĐANG KÊU · TIN THỬ", khoảng 90 giây sau nhận tin "ĐÃ HẾT".

Xem tin trên web ở `https://web.telegram.org`. Khi hai biến trên để trống, Alertmanager vẫn chạy
và hiện cảnh báo ở cổng 9093 nhưng không gửi tin. Token là bí mật: không đưa vào git, slide hay
ảnh chụp màn hình.

| Cảnh báo | Kêu khi nào | Máy tự làm | Người cần làm |
| --- | --- | --- | --- |
| `ApiDown` (critical) | Prometheus không lấy được số liệu từ API trong 15 giây | Không | Xem log, bật lại API |
| `HighErrorRate` (warning) | Hơn 1% request `/predict` và `/explain` lỗi 5xx, kéo dài 1 phút | Không | Xem log; nếu lỗi bắt đầu sau khi đổi model thì quay về model cũ |
| `FeatureDrift` (warning) | PSI của một cột đầu vào > 0,2 trong 2 phút | Không | Tìm cột bị lệch ở bảng Drift. Lỗi nhập liệu thì sửa nguồn; thay đổi thật thì thu thập dữ liệu có nhãn rồi huấn luyện lại |
| `ScoreDrift` (warning) | PSI của điểm churn so với tập val > 0,2 trong 2 phút | Không | Xem `FeatureDrift` có kêu cùng không và model có vừa đổi không; tạm xem lại danh sách khách rủi ro cao bằng tay |
| `RetrainFailed` (warning) | Lần huấn luyện lại gần nhất lỗi hoặc không qua cổng chất lượng | Giữ model đang chạy; bỏ model không đạt | Đọc lý do trong cảnh báo, sửa dữ liệu, chạy lại |
| `DeployFailed` (critical) | Lần tự động deploy gần nhất lỗi | Thử quay về bản cũ | Kiểm tra API trước, rồi sửa image hoặc model |

Hai cảnh báo drift chỉ tính khi có ít nhất 100 lượt dự đoán trong 15 phút.

## Lệnh thường dùng

```bash
docker compose logs --tail 100 api   # xem log
docker compose start api             # bật lại API đã dừng
curl -s localhost:8000/ready         # API sẵn sàng chưa, đang chạy model nào
make switch VERSION=v1               # quay về XGBoost v1 (model đang chạy là v5, E07)
make retrain                         # huấn luyện lại từ data/incoming/*.csv (cần cột Churn)
make registry                        # xem các model đã đăng ký
make promote MV=<n> REASON="..."     # duyệt model làm champion
make deploy-once                     # chạy lại deploy agent một lần
```

## Dễ nhầm

- **`make switch` chỉ là cách chữa nhanh.** Nếu deploy agent chạy theo cron, trong vòng 5 phút nó đưa API
  về lại model mang nhãn `champion`. Muốn quay về hẳn thì `make promote` lại model cũ.
- **`DeployFailed` không có nghĩa chắc chắn là đã quay về bản cũ.** Nó cũng kêu khi không đọc được model
  từ MLflow (lúc đó chưa có gì thay đổi) hoặc khi việc quay về cũng thất bại.
- **Drift không tự huấn luyện lại.** Drift có thể do dữ liệu lỗi; huấn luyện trên dữ liệu lỗi còn tệ hơn.
- **Model qua cổng chỉ là `challenger`.** Người duyệt mới là người đưa nó lên `champion`.

## Ví dụ: FeatureDrift

1. Cảnh báo kêu vì dữ liệu gửi vào lệch so với lúc huấn luyện.
2. Người vận hành mở Grafana, giả sử thấy cước tháng lệch nhiều nhất.
3. Họ xác nhận công ty vừa tăng giá, tức là thay đổi thật.
4. Họ thêm dữ liệu mới có nhãn vào `data/incoming/` và chạy `make retrain`.
5. Model mới qua cổng thì thành `challenger`; một người duyệt bằng `make promote`.

## Giới hạn

- Tin Telegram cần mạng ra ngoài; mất mạng thì cảnh báo vẫn hiện ở cổng 9093. Thời gian gộp nhóm
  (5 giây, 30 giây) là giá trị demo.
- Chưa có cảnh báo độ trễ.
- Cửa sổ 15 giây (ApiDown), 1 phút và 15 phút là giá trị demo. Chạy thật nên dùng 1–5 phút cho API và từ 1 giờ cho drift.
