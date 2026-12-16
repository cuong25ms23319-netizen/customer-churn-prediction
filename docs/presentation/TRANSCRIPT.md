# Lời thoại thuyết trình (churn_ddm501.pptx)

Phần **Nói** là lời đọc, cũng nằm trong Notes của từng slide. Phần **Nếu được hỏi** chỉ để chuẩn bị, không đọc.

Thời lượng ước tính ở tốc độ khoảng 180 tiếng mỗi phút: nói khoảng 13 phút, cộng 6 phút demo, vừa khung 19 phút. Hãy đọc thử có bấm giờ để chỉnh.

Nếu thiếu giờ, nói ngắn lại ở các slide 9 (E05, E06), 13 (khách ở lại bao lâu) và 16 (luồng MLflow).

## Slide 1. Dự đoán khách hàng rời mạng và gợi ý giữ chân

*Khoảng 25 giây*

**Nói**

Kính chào thầy cô và các bạn. Nhóm em trình bày đề tài dự đoán khách hàng rời mạng và gợi ý giữ chân.

Nói gọn trong một câu: hệ thống của nhóm chấm điểm từng khách, cho biết khách nào sắp rời đi, vì sao, và đội chăm sóc nên làm gì. Toàn bộ chạy như một dịch vụ thật, có giám sát và có thể quay lại bản cũ khi gặp lỗi.

## Slide 2. Bài toán: biết sớm ai sắp rời đi để giữ lại

*Khoảng 35 giây*

**Nói**

Bộ dữ liệu là IBM Telco, gồm 7.043 khách. Trong đó 26,5% đã rời đi, tức là cứ bốn khách thì mất hơn một.

Công ty không thể gọi cho tất cả mọi người, nên câu hỏi thật sự là: nên gọi ai trước, và nói gì với họ.

Vì vậy nhóm đặt ba mục tiêu. Một, xác suất phải đáng tin. Hai, 10% khách có điểm cao nhất phải có tỉ lệ rời đi gấp ít nhất 2,5 lần trung bình. Ba, mỗi dự đoán phải kèm lý do và hành động. Về kỹ thuật, 95% request phải trả lời dưới 100 mili giây.

**Nếu được hỏi**

- **Brier là gì?** Trung bình bình phương sai số giữa xác suất dự đoán và kết quả thật (0 hoặc 1). Càng thấp càng tốt. Brier skill so với cách luôn đoán 26,5%: 0 là không hơn gì, 1 là hoàn hảo.

## Slide 3. Giải pháp: từ dữ liệu đến dịch vụ có giám sát

*Khoảng 30 giây*

**Nói**

Giải pháp có sáu khối, và các slide sau sẽ đi vào từng khối.

Data pipeline kiểm tra và làm sạch dữ liệu. Huấn luyện so sánh nhiều model rồi chọn một. API và giao diện đưa model đến tay đội chăm sóc. Giám sát theo dõi hệ thống và phát hiện dữ liệu thay đổi. CI/CD tự kiểm tra và triển khai code. Cuối cùng là CT, huấn luyện lại khi có dữ liệu mới.

Điểm em muốn nhấn mạnh: máy làm phần lặp lại, còn đưa model mới lên production thì luôn có người duyệt.

**Nếu được hỏi**

- **CI, CD, CT khác nhau thế nào?** CI kiểm tra code mỗi lần push. CD đưa bản đã kiểm tra lên máy chủ. CT huấn luyện lại model khi có dữ liệu mới. CI/CD có ở mọi phần mềm, CT là phần riêng của machine learning.

## Slide 4. EDA: ai là người hay rời đi?

*Khoảng 45 giây*

**Nói**

Trước khi làm model, nhóm nhìn vào dữ liệu. Mỗi cột ở đây là tỉ lệ khách rời đi trong một nhóm. Màu cam nghĩa là cao hơn mức chung 26,5%.

Biểu đồ thứ nhất: khách ký hợp đồng theo tháng rời đi 43%, còn hợp đồng hai năm chỉ 3%.

Biểu đồ thứ hai: nửa năm đầu là lúc nguy hiểm nhất, hơn một nửa rời đi. Ở càng lâu, tỉ lệ càng giảm.

Biểu đồ thứ ba: khách dùng cáp quang rời đi 42%, hơn gấp đôi DSL.

Ghép ba dấu hiệu lại, tức là hợp đồng theo tháng, dùng cáp quang và chưa quá một năm, thì 70% rời đi. Nhóm này chỉ chiếm 13% số khách nhưng chiếm đến 34% số người rời đi. Ngược lại, giới tính gần như không tạo khác biệt.

**Nếu được hỏi**

- **Cáp quang có làm khách rời đi không?** Chưa kết luận được. Đây là tương quan. Khách cáp quang cũng thường trả cước cao hơn và hay dùng hợp đồng theo tháng, nên cần thử nghiệm mới biết nguyên nhân.
- **Con số này tính trên tập nào?** Toàn bộ 7.043 khách, chỉ để mô tả dữ liệu. Việc chọn model và ngưỡng chỉ dùng train và val.
- **Còn yếu tố nào khác?** Thanh toán bằng electronic check: 45% rời đi, so với 15–19% ở các cách khác. Không có hỗ trợ kỹ thuật: 42%, so với 15% khi có. Khách cao tuổi: 42%, so với 24%.

## Slide 5. Data pipeline: năm bước trước khi model được học

*Khoảng 45 giây*

**Nói**

Dữ liệu đi qua năm bước trước khi model được học.

Đầu tiên, file tải về phải khớp mã SHA-256 đã lưu, để mọi người trong nhóm dùng đúng một bản dữ liệu. Tiếp theo là bảy nhóm luật kiểm tra; sai thì dừng và báo mọi lỗi một lượt. Khi làm sạch, có 11 khách bị trống tổng cước. Cả 11 đều là khách mới, chưa có hoá đơn, nên điền 0 là hợp lý.

Sau đó chia tập theo tỉ lệ 70, 15, 15. Train để học, val để chọn model và ngưỡng, còn test được khoá lại và chỉ chấm đúng một lần.

Cuối cùng là tạo feature. Bộ tiền xử lý chỉ học từ tập train rồi được đóng gói cùng model, nên lúc phục vụ dữ liệu được xử lý giống hệt lúc huấn luyện.

**Nếu được hỏi**

- **Làm sao biết không bị rò rỉ dữ liệu?** Scaler và bộ điền giá trị thiếu chỉ fit trên train. Không sinh thêm mẫu. Test chỉ chạy một lần ngày 05/12/2026.
- **Ba feature tự tạo là gì?** Tổng số dịch vụ, số dịch vụ hỗ trợ, và tỉ lệ cước hiện tại so với cước trung bình trước đây. Cộng 17 trường gốc thành 20, mã hoá ra 45 cột.

## Slide 6. Mất cân bằng: trọng số, hiệu chỉnh và chọn ngưỡng

*Khoảng 45 giây*

**Nói**

Số khách rời đi ít hơn hẳn số khách ở lại. Cách hay gặp là SMOTE, tức sinh thêm khách giả. Nhóm không dùng, vì nó làm lệch xác suất, mà nhóm cần xác suất thật để tính tiền.

Thay vào đó, nhóm tăng trọng số cho khách rời đi khi huấn luyện. Cách này giúp model chú ý hơn đến họ nhưng đẩy điểm lên cao, nên cần bước hiệu chỉnh Platt để kéo về đúng. Sau bước này, điểm 0,3 nghĩa là trong 100 khách như vậy có khoảng 30 người rời đi.

Cuối cùng là chọn ngưỡng 0,32. Từ mức này trở lên, khách được đưa vào danh sách cần gọi.

Thước đo chính là Average Precision. Đoán bừa được 0,265, nên đó là mốc để so.

**Nếu được hỏi**

- **Sao không dùng accuracy?** Chỉ cần đoán không ai rời đi là đã đúng 73,5%, nhưng không tìm được khách nào. AP chỉ quan tâm việc xếp đúng khách sắp rời lên đầu.
- **Ngưỡng 0,32 chọn thế nào?** Lấy F1 cao nhất trên val, với điều kiện recall ít nhất 0,70 và precision ít nhất 0,50.

## Slide 7. Bảy experiment: XGBoost có AP cao nhất trên val

*Khoảng 30 giây*

**Nói**

Nhóm chạy bảy experiment, từ E00 đến E06, và ghi lại bằng MLflow.

E00 là mốc đoán bừa. E01 là logistic regression. E02 là XGBoost. E03 và E04 là mạng nơ-ron. Hai cột vàng, E05 và E06, là hướng phát hiện bất thường, em sẽ nói ở phần sau.

XGBoost cao nhất với AP 0,668. Nhưng các model có giám sát khá sát nhau, nên nhóm đặt luật từ trước: lấy AP cao nhất trên val, nếu chênh không quá 0,01 thì chọn model đơn giản hơn. Theo luật đó, XGBoost được chọn.

**Nếu được hỏi**

- **Chênh nhau ít vậy có ý nghĩa không?** Trên một tập val 1.056 khách thì chưa đủ chắc. Vì vậy nhóm đo lại bằng cross-validation 10 lần, kết quả ở slide nghiên cứu deep learning.

## Slide 8. Kết quả trên tập test: đạt cả ba mục tiêu

*Khoảng 25 giây*

**Nói**

Đây là kết quả trên tập test, chạy đúng một lần. Các số trong ngoặc vuông là khoảng tin cậy 95%.

Con số dễ hình dung nhất: model bắt được 73,6% số khách sắp rời, tức gần ba trong bốn người. Và trong 10% khách điểm cao nhất, tỉ lệ rời đi cao gần gấp ba trung bình.

Cả ba mục tiêu đều đạt. AP trên test là 0,659, sát với 0,668 trên val, cho thấy model không học vẹt.

**Nếu được hỏi**

- **Precision bao nhiêu?** 0,528 trên test. Gọi hai khách thì khoảng một người thật sự sắp rời. Chấp nhận được vì gọi nhầm chỉ tốn một cuộc gọi và ưu đãi.
- **Sao có bài báo đạt trên 0,9?** Thường do SMOTE trước khi chia tập, khiến khách giả gần giống khách test lọt vào train. Chia sạch thì ROC-AUC thường quanh 0,84–0,85; nhóm đạt 0,837.

## Slide 9. E05 và E06: coi churn là bất thường không hiệu quả

*Khoảng 25 giây*

**Nói**

Nhóm cũng thử một ý khác: chỉ cho model học khách ở lại, rồi coi khách nào khác lạ là sắp rời.

Kết quả ROC-AUC khoảng 0,5, tức là ngang tung đồng xu.

Lý do thì phần EDA đã cho thấy. Khách rời đi không hề lạ: họ là khách mới, ký theo tháng, một kiểu khách rất phổ biến. Kết quả không tốt nhưng có ích, vì nó xác nhận bài toán này nên học có giám sát.

## Slide 10. Deep learning: transformer học sẵn vượt XGBoost rõ nhất

*Khoảng 50 giây*

**Nói**

Câu hỏi tự nhiên là: deep learning có hơn không? Để trả lời chắc hơn, nhóm đo lại bằng cross-validation, 10 lần chấm trên train và val, không đụng đến test.

Biểu đồ cho thấy mỗi model hơn hay kém XGBoost bao nhiêu. Số trong ngoặc là số lần thắng trên 10.

Có ba nhóm kết quả. Mạng tự huấn luyện từ đầu, kể cả FT-Transformer, chỉ ngang hoặc kém XGBoost, vì sáu nghìn khách là quá ít. Ghép model thì hơn một chút. Còn TabPFN và TabICL là transformer đã được huấn luyện sẵn trên rất nhiều bảng dữ liệu giả lập. Hai model này thắng cả 10 lần, hơn khoảng 0,016 đến 0,017 AP.

Vậy sao vẫn giữ XGBoost? Vì API cần trả lời nhanh và cần SHAP chính xác. TabPFN hợp hơn với việc chấm điểm cả danh sách mỗi đêm, và đó là bước tiếp theo nhóm đề xuất.

**Nếu được hỏi**

- **Transformer tự train sao lại thua?** Attention có nhiều tham số và cần nhiều dữ liệu. FT-Transformer chỉ có khoảng 4.000 khách để học mỗi lần. TabPFN cùng họ kiến trúc nhưng đã học trước nên không cần.
- **Mức hơn 0,017 có đáng tin không?** Khoảng 4 lần sai số chuẩn và thắng 10/10. Tuy nhiên các fold dùng chung một phần dữ liệu nên sai số thật có thể lớn hơn một chút. Chưa kiểm chứng trên test vì test đã khoá.
- **TabPFN chậm đến mức nào?** Mỗi fold mất khoảng 123 giây trên CPU để chấm gần 1.200 khách, so với 0,07 giây của XGBoost. Độ trễ cho từng request nhóm chưa đo.
- **Giấy phép?** Nhóm chỉ dùng trọng số TabPFN v2, cho phép dùng kèm ghi nguồn. Từ bản 2.5 chỉ cho dùng phi thương mại.

## Slide 11. Chọn ngưỡng theo lợi nhuận: 0,32 đã gần tối ưu

*Khoảng 35 giây*

**Nói**

Bây giờ chuyển từ điểm số sang tiền. Trục ngang là ngưỡng, trục dọc là lợi nhuận.

Nhóm giả định: mỗi cuộc gọi tốn 10 đô cộng một tháng cước làm ưu đãi; 30% khách sắp rời sẽ đổi ý; giữ được một khách thì có thêm 12 tháng cước.

Với ngưỡng 0,32, lợi nhuận khoảng 26.300 đô trên 1.056 khách của tập val. Ngưỡng tốt nhất là 0,40 nhưng chỉ hơn 1%, nên nhóm giữ nguyên. Còn nếu gọi tất cả thì gần như hoà vốn. Nói cách khác, giá trị của model nằm ở chỗ biết không cần gọi ai.

**Nếu được hỏi**

- **Nếu chỉ giữ được 20% thì sao?** Vẫn lãi nhưng ít hơn: khoảng 6.500 đô ở ngưỡng hiện tại, 9.500 đô nếu nâng ngưỡng lên 0,42. Số thật cần thay bằng chi phí của công ty.

## Slide 12. SHAP: model dựa vào đâu và nên làm gì

*Khoảng 40 giây*

**Nói**

Model dựa vào đâu? Trong biểu đồ này, mỗi chấm là một khách. Chấm nằm bên phải là làm tăng rủi ro, bên trái là giảm. Ví dụ ở dòng đầu, cụm xanh bên phải là khách ký theo tháng: hợp đồng ngắn đẩy rủi ro lên.

Hai yếu tố mạnh nhất là loại hợp đồng và số tháng đã dùng, đúng như phần EDA.

Bảng bên phải là chỗ biến lý do thành hành động. Nếu lý do chính là hợp đồng ngắn thì gợi ý hợp đồng dài hơn; nếu thiếu hỗ trợ kỹ thuật thì tặng hỗ trợ.

Một lưu ý: SHAP giải thích model, không chứng minh nguyên nhân. Muốn biết hành động có hiệu quả không thì phải thử nghiệm.

**Nếu được hỏi**

- **SHAP tính có chậm không?** Không. TreeExplainer tính chính xác cho XGBoost, khoảng 0,15 mili giây mỗi request.

## Slide 13. Khách ở lại bao lâu: hợp đồng dài ở lại lâu hơn

*Khoảng 30 giây*

**Nói**

Biểu đồ này trả lời câu hỏi: khách rời đi vào lúc nào? Đường càng dốc xuống là mất khách càng nhanh.

Đường đỏ là hợp đồng theo tháng: sau một năm còn 69%, sau hai năm còn 57%. Hai đường còn lại gần như nằm ngang trong hai năm đầu: khách ký một hoặc hai năm ở lại gần hết.

Vì vậy gợi ý chính của hệ thống là mời khách chuyển sang hợp đồng dài hơn, và nên mời sớm, ngay trong năm đầu.

**Nếu được hỏi**

- **Có phải cứ ký dài là khách sẽ ở lại?** Chưa chắc. Khách vốn gắn bó cũng hay chọn hợp đồng dài. Cần thử A/B để tách hai điều này.

## Slide 14. Công bằng: khách cao tuổi bị gắn cờ nhầm nhiều hơn

*Khoảng 40 giây*

**Nói**

Nhóm kiểm tra xem model có đối xử khác nhau giữa các nhóm khách không. Giới tính thì không có chênh lệch rõ. Nhưng với khách cao tuổi thì có: những người thực ra không rời đi lại bị gắn cờ nhầm nhiều hơn 16 điểm phần trăm.

Model không hề dùng tuổi. Biểu đồ cho thấy chênh lệch đến từ hợp đồng, loại Internet và hỗ trợ kỹ thuật, là những thứ khác nhau giữa hai nhóm.

Ở đây bị gắn cờ nhầm nghĩa là được gọi chăm sóc thêm, không bị từ chối dịch vụ. Nhóm chọn công khai con số này trong Model Card và đề nghị có người xem lại ưu đãi cho nhóm này.

**Nếu được hỏi**

- **Sao không sửa luôn?** Đặt ngưỡng riêng theo tuổi nghĩa là dùng tuổi để ra quyết định. Việc đó cần chính sách của công ty, không nên do nhóm kỹ thuật tự quyết.

## Slide 15. Kiến trúc: sáu vùng, một stack Docker Compose

*Khoảng 35 giây*

**Nói**

Đây là toàn bộ kiến trúc, đọc từ trên xuống.

Hàng đầu là data pipeline vừa trình bày. Hàng giữa, từ trái sang: huấn luyện tạo ra một gói model; API nạp gói đó để phục vụ; Prometheus và Grafana theo dõi API.

Hàng thứ ba là CI/CD: push code thì tự kiểm tra, tạo image, diễn tập deploy, rồi agent mới áp dụng. Hàng cuối là CT: có dữ liệu mới thì huấn luyện lại, qua cổng chất lượng rồi chờ người duyệt.

Tất cả chạy bằng Docker Compose trên một máy. Model không nằm trong image, nên đổi model không cần build lại.

**Nếu được hỏi**

- **API có phụ thuộc MLflow không?** Không, lúc phục vụ API chỉ đọc gói model trên đĩa. MLflow tắt thì API vẫn chạy.
- **Sao không dùng Kubernetes?** Một máy là đủ cho quy mô này. Compose đơn giản và ai cũng chạy lại được. Khi cần nhiều bản sao thì mới chuyển.

## Slide 16. Luồng MLflow chi tiết: tracking, registry, deploy

*Khoảng 30 giây*

**Nói**

Slide này đi sâu vào đường đi của một model, theo các số trên hình.

Huấn luyện xong, mọi tham số, chỉ số và gói model được ghi vào MLflow. Model được đăng ký thành một version với nhãn challenger, nghĩa là ứng viên.

Người duyệt xem kết quả rồi chạy lệnh promote, nhãn champion chuyển sang version mới. Deploy agent tải champion về, kiểm tra bằng vài dòng mẫu đã biết trước đáp án, rồi khởi động lại API. Nếu kiểm tra thất bại, nó tự quay về bản cũ.

**Nếu được hỏi**

- **Golden rows là gì?** Vài khách mẫu lưu kèm điểm đúng trong gói model. Khi nạp, API chấm lại; lệch là từ chối model đó.

## Slide 17. Trang cho đội chăm sóc: gọi ai, vì sao, nói gì

*Khoảng 35 giây*

**Nói**

Đây là trang đội chăm sóc dùng hằng ngày. Hàng trên cho biết có 769 khách rủi ro cao, chiếm 13,3% tổng cước tháng. Bên dưới là danh sách xếp từ rủi ro cao nhất.

Bấm vào một khách sẽ thấy điểm, hai hành động gợi ý và lý do.

Nhân viên còn có thể thử thay đổi. Khách này đang ở mức 87%. Chuyển sang hợp đồng một năm, điểm còn 66%. Thêm hỗ trợ kỹ thuật và thanh toán tự động thì còn 56%. Đây là điểm của model khi đổi thông tin, không phải lời hứa khách sẽ ở lại.

**Nếu được hỏi**

- **API có những endpoint nào?** /predict trả điểm, mức rủi ro và hành động. /explain trả SHAP. /customers trả danh sách. /ready cho biết version đang chạy. /metrics dành cho Prometheus.

## Slide 18. Giám sát: Grafana cho lãnh đạo và cho vận hành

*Khoảng 25 giây*

**Nói**

Hệ thống có hai dashboard: một cho lãnh đạo, một cho kỹ thuật. Hình này là bản cho lãnh đạo.

Về kỹ thuật, 95% request trả lời trong 83 mili giây, không có lỗi trong bài kiểm tra tải.

Về kinh doanh, có 2.593 khách từ mức trung bình trở lên nên gọi. Theo giả định chi phí lúc nãy, lợi nhuận kỳ vọng khoảng 173 nghìn đô. Đây là ước tính từ điểm của model, chưa phải kết quả thật.

**Nếu được hỏi**

- **173 nghìn đô tính thế nào?** Với 2.593 khách: chi phí gọi và ưu đãi khoảng 217 nghìn, doanh thu kỳ vọng giữ lại khoảng 390 nghìn. Công thức nằm ở src/churn/campaign.py. Danh sách có cả khách model đã học nên con số hơi lạc quan.
- **Có những cảnh báo nào?** Sáu: ApiDown, HighErrorRate, FeatureDrift, ScoreDrift, RetrainFailed, DeployFailed.

## Slide 19. CI/CD và CT: máy làm việc lặp lại, người quyết định

*Khoảng 45 giây*

**Nói**

Phần tự động hoá gồm bốn việc.

CI: mỗi lần push, code được kiểm tra và test, sau đó mới tạo image. CD: agent đọc trạng thái mong muốn trên GitHub mỗi 5 phút, áp dụng, và tự quay lại nếu lỗi.

Drift: hệ thống so dữ liệu đang nhận với dữ liệu lúc huấn luyện, lệch quá mức thì cảnh báo.

CT: sáng thứ Hai hằng tuần, nếu có dữ liệu mới thì huấn luyện lại. Model mới phải không kém bản cũ quá 0,01 AP, không làm chênh lệch với khách cao tuổi tệ đi, và chấm đúng các dòng mẫu.

Xin lưu ý: drift chỉ cảnh báo, không tự huấn luyện lại. Và model qua cổng cũng chỉ là ứng viên, người duyệt mới là người quyết định.

**Nếu được hỏi**

- **Sao drift không tự kích hoạt retrain?** Drift có thể do lỗi dữ liệu, và huấn luyện lại trên dữ liệu lỗi còn tệ hơn. Hơn nữa phải có dữ liệu mới kèm nhãn thì huấn luyện lại mới có ích.
- **PSI là gì?** Số đo độ lệch giữa hai phân phối. Dưới 0,1 là ổn, trên 0,2 thì cảnh báo.
- **Chạy lúc mấy giờ?** 02:00 UTC thứ Hai, tức 9 giờ sáng giờ Việt Nam.

## Slide 20. Demo trực tiếp (6 phút)

*Khoảng 20 giây giới thiệu, sau đó demo 6 phút*

**Nói**

Bây giờ nhóm xin demo trực tiếp, gồm năm bước.

Mở trang chăm sóc và chọn khách rủi ro cao nhất. Xem lý do, rồi thử đổi hợp đồng để thấy điểm giảm từ 87 xuống 66%. Đổi model từ v1 sang v2. Quay lại v1. Cuối cùng là tắt API để xem cảnh báo.

**Nếu được hỏi**

- **Bước cảnh báo mất bao lâu?** Đo thật khoảng 91 giây từ lúc tắt đến lúc cảnh báo firing. Nên tắt API rồi nói tiếp trong lúc chờ.

## Slide 21. Hạn chế và bước tiếp theo

*Khoảng 35 giây*

**Nói**

Nhóm muốn nói thẳng về hạn chế. Dữ liệu chỉ là một lần chụp, nên model nhận ra khách giống người đã rời đi, chứ chưa dự báo được họ rời trong bao nhiêu ngày. Hành động gợi ý chưa được chứng minh hiệu quả. Và sau khi triển khai, hệ thống chưa có nhãn thật để đo lại độ chính xác.

Bước tiếp theo quan trọng nhất là thử A/B: gọi một nửa nhóm rủi ro cao rồi so với nửa còn lại. Sau đó là dùng TabPFN chấm điểm hằng đêm, và thu nhãn thật để đo model sau triển khai.

**Nếu được hỏi**

- **Nếu làm lại từ đầu thì đổi gì?** Dùng cross-validation ngay từ đầu thay vì một tập val, và thiết kế thử A/B song song với model.

## Slide 22. Tóm lại

*Khoảng 25 giây*

**Nói**

Tóm lại có ba ý. Model đáng tin: đạt cả ba mục tiêu trên tập test chỉ chấm một lần. Có giá trị kinh doanh: biết nên gọi ai, vì sao và nói gì. Và vận hành được: có giám sát, tự kiểm tra, tự quay lại khi lỗi, nhưng con người vẫn giữ quyền quyết định.

Nhóm em xin cảm ơn thầy cô và các bạn. Nhóm sẵn sàng nhận câu hỏi ạ.
