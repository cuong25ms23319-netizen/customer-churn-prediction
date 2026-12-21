# Lời thoại thuyết trình (churn_ddm501.pptx)

Phần **Nói** là lời đọc, cũng nằm trong Notes của từng slide. Phần **Nếu được hỏi** chỉ để chuẩn bị, không đọc.

Thời lượng ước tính ở tốc độ khoảng 180 tiếng mỗi phút: nói khoảng 14 phút, cộng 6 phút demo, nên hơi vượt khung 19 phút. Hãy đọc thử có bấm giờ để chỉnh.

Nếu thiếu giờ, nói ngắn lại ở các slide 10 (E05, E06), 13 (phân tích lỗi) và 16 (khách ở lại bao lâu).

Slide 25 (luồng MLflow chi tiết) là slide dự phòng, đặt sau "Tóm lại": không trình bày, chỉ mở khi được hỏi về MLflow.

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

Data pipeline kiểm tra và làm sạch dữ liệu. Huấn luyện so sánh nhiều model rồi chọn một. API và giao diện đưa model đến tay đội chăm sóc. Giám sát theo dõi hệ thống, phát hiện dữ liệu thay đổi, và có sự cố thì gửi tin nhắn Telegram cho người trực. CI/CD tự kiểm tra và triển khai code. Cuối cùng là CT, huấn luyện lại khi có dữ liệu mới.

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

## Slide 6. Mất cân bằng: xử lý ở thước đo, xác suất và ngưỡng

*Khoảng 40 giây*

**Nói**

Số khách rời đi ít hơn hẳn số khách ở lại: 26,5% so với 73,5%. Nhóm xử lý việc này ở ba chỗ.

Một, thước đo. Nhóm báo ROC-AUC 0,85 để so với các bài báo, và Average Precision vì dữ liệu lệch. Với AP, đoán bừa chỉ được 0,265, nên đó là mốc để so.

Hai, xác suất. Nhóm hiệu chỉnh Platt, để điểm 0,3 nghĩa là trong 100 khách như vậy có khoảng 30 người rời đi.

Ba, quyết định. Nhóm chọn ngưỡng 0,37 thay cho 0,5. Từ mức này trở lên, khách được đưa vào danh sách cần gọi.

Nhóm không dùng SMOTE. Slide sau là thí nghiệm cho thấy vì sao.

**Nếu được hỏi**

- **Sao không dùng accuracy?** Chỉ cần đoán không ai rời đi là đã đúng 73,5%, nhưng không tìm được khách nào. AP chỉ quan tâm việc xếp đúng khách sắp rời lên đầu.
- **Ngưỡng 0,37 chọn thế nào?** Lấy F1 cao nhất trên val, với điều kiện recall ít nhất 0,70 và precision ít nhất 0,50. Đây là ngưỡng của model E07 đang chạy; XGBoost v1 dùng 0,32.
- **Model E07 có dùng trọng số lớp không?** Không. E07 học từ nhãn mềm của model thầy bằng BCE thường. Các baseline E01, E02, E04 có dùng trọng số.

## Slide 7. Thí nghiệm lệch lớp: không cách nào xếp hạng tốt hơn

*Khoảng 50 giây*

**Nói**

Đây là thí nghiệm riêng về lệch lớp. Cùng một mạng nơ-ron, cùng 10 lần chia dữ liệu, chỉ đổi cách xử lý lệch lớp: không làm gì, trọng số, focal loss, oversampling, undersampling và SMOTE.

Kết quả thứ nhất: không cách nào giúp model xếp hạng tốt hơn. AP đều quanh 0,66 đến 0,67, chênh lệch nằm trong sai số, và SMOTE thấp nhất.

Kết quả thứ hai: các cách này chỉ đẩy xác suất lên. Ở ngưỡng mặc định 0,5, recall tăng từ 53% lên 78%, nhưng precision giảm. Nếu chọn ngưỡng trên dữ liệu chưa dùng để học thì mạng không xử lý gì cũng đạt đúng mức F1 đó.

Kết quả thứ ba: xác suất bị lệch. Brier xấu đi từ 0,134 lên 0,158, phải hiệu chỉnh Platt mới sửa lại được.

Cuối cùng là cột bên phải. Nếu SMOTE trước khi chia dữ liệu, cùng mạng đó báo AP 0,895. Đây là lỗi rò rỉ, và là lý do nhiều bài báo trên Telco có số trên 0,9. Một bài kiểm tra công bố tháng 9 năm 2026 trên chính bộ dữ liệu này cũng tìm ra đúng lỗi đó, nên kết quả của nhóm là một tái hiện độc lập.

**Nếu được hỏi**

- **Vậy lệch lớp có phải vấn đề không?** Ở mức 26,5% thì không phải vấn đề cho việc học. Nó là vấn đề cho việc đo và việc quyết định, nên nhóm xử lý bằng thước đo AP, hiệu chỉnh xác suất và chọn ngưỡng.
- **SMOTE ở đây làm thế nào?** SMOTE thường, k bằng 5, chỉ áp dụng trên phần dữ liệu để học của từng fold. Nhóm chưa thử SMOTE-NC hay CTGAN.
- **Khi nào thì nên dùng SMOTE hay trọng số?** Khi lớp dương rất hiếm, ví dụ gian lận 1%. Ở đó model có thể không học được gì nếu không xử lý.
- **Cách nào làm AP tăng?** Chỉ có nhãn mềm của model thầy, tức cách của E07: AP 0,672 so với 0,666, và xác suất vẫn đúng tỉ lệ thật.

## Slide 8. Bảy experiment: E07 là model deep learning được chọn

*Khoảng 35 giây*

**Nói**

Nhóm chạy bảy experiment và ghi lại bằng MLflow.

E01 là logistic regression. E02 là XGBoost. E03 và E04 là mạng nơ-ron thường. Hai cột vàng, E05 và E06, là hướng phát hiện bất thường, em sẽ nói ở phần sau.

Cột cuối, E07, là model đang chạy: một mạng nơ-ron học lại từ một transformer đã huấn luyện sẵn. Em sẽ giải thích cách làm ở slide deep learning.

Trên tập val, E07 đạt AP 0,669 và XGBoost đạt 0,668. Hai con số gần như bằng nhau, nên nhóm không dựa vào tập val để chọn mà đo lại bằng cross-validation.

**Nếu được hỏi**

- **Chênh 0,001 thì chọn E07 vì lý do gì?** Vì hai lý do: trên 10 fold cross-validation, E07 có AP trung bình cao nhất trong các model đưa lên API được, ngang XGBoost; và nó đủ nhanh cho API. Một tập val 1.056 khách không đủ để phân biệt hai model sát nhau như vậy.
- **XGBoost còn dùng không?** Còn. Đó là baseline và là bản rollback, quay về bằng một lệnh.

## Slide 9. Kết quả trên tập test của XGBoost v1: đạt cả ba mục tiêu

*Khoảng 30 giây*

**Nói**

Đây là kết quả trên tập test, chạy đúng một lần, với XGBoost v1 là model được chọn lúc đó. Các số trong ngoặc vuông là khoảng tin cậy 95%.

Con số dễ hình dung nhất: model bắt được 73,6% số khách sắp rời, tức gần ba trong bốn người. Và trong 10% khách điểm cao nhất, tỉ lệ rời đi cao gần gấp ba trung bình. Cả ba mục tiêu đều đạt.

Model E07 được làm sau lần chấm này. Nhóm giữ nguyên tắc chỉ dùng tập test một lần, nên E07 chưa có số trên test. Bằng chứng cho E07 là tập val và cross-validation ở slide deep learning.

**Nếu được hỏi**

- **Sao không chấm E07 trên test luôn?** Vì chấm lần hai là đã dùng test để chọn model. Thêm nữa, khoảng tin cậy AP trên 1.057 khách rộng khoảng ±0,06, không đủ để xác nhận mức chênh 0,005. Nếu thầy cô yêu cầu, nhóm có thể chạy và báo cáo như một lần chấm thứ hai.
- **Precision bao nhiêu?** 0,528 trên test với XGBoost v1. Gọi hai khách thì khoảng một người thật sự sắp rời. Chấp nhận được vì gọi nhầm chỉ tốn một cuộc gọi và ưu đãi.
- **Sao có bài báo đạt trên 0,9?** Thường do SMOTE trước khi chia tập, khiến khách giả gần giống khách test lọt vào train. Chia sạch thì ROC-AUC thường quanh 0,84–0,85; XGBoost v1 đạt 0,837 trên test, E07 đạt 0,852 khi cross-validation.

## Slide 10. Hướng thử thêm: bất thường và contrastive đều không hơn

*Khoảng 25 giây*

**Nói**

Nhóm cũng thử một ý khác: chỉ cho model học khách ở lại, rồi coi khách nào khác lạ là sắp rời.

Kết quả ROC-AUC khoảng 0,5, tức là ngang tung đồng xu.

Lý do thì phần EDA đã cho thấy. Khách rời đi không hề lạ: họ là khách mới, ký theo tháng, một kiểu khách rất phổ biến. Kết quả không tốt nhưng có ích, vì nó xác nhận bài toán này nên học có giám sát.

Nhóm cũng thử thêm contrastive learning vào model chính, bảy biến thể trên cùng 10 fold. Không biến thể nào cải thiện: tất cả lệch chưa tới 0,002 AP.

## Slide 11. v5 hoạt động thế nào: thầy chấm điểm, trò học lại

*Khoảng 60 giây*

**Nói**

Slide này giải thích model đang chạy, v5, bằng hình. Ý tưởng là thầy dạy trò; tên kỹ thuật là knowledge distillation.

Hàng trên là lúc huấn luyện, chỉ chạy một lần. Thầy là TabICL, một transformer đã được huấn luyện sẵn trên rất nhiều bảng dữ liệu giả lập. Nó chính xác nhưng chậm, vì mỗi lần dự đoán phải đọc lại cả tập train, nên nhóm không đưa nó lên API. Nhóm chỉ dùng nó để chấm điểm 4.930 khách trong tập train.

Điểm của thầy chứa nhiều thông tin hơn nhãn 0/1. Nhìn hai khách đầu trong bảng: cùng hợp đồng theo tháng, cùng mới dùng một tháng. Một người rời, một người ở. Nhãn 0/1 nói người thứ hai an toàn; thầy nói hồ sơ này vẫn rủi ro 60%. Người thứ ba ký hai năm, đã dùng 55 tháng mà vẫn rời; thầy cho điểm gần 0, vì hồ sơ như vậy rất hiếm khi rời. Học theo điểm này, trò ít bị lừa bởi các trường hợp ngoại lệ.

Trò là năm mạng nơ-ron MLP-PLR giống nhau, chỉ khác điểm khởi tạo. Chúng học theo điểm của thầy thay cho nhãn 0/1.

Hàng dưới là lúc phục vụ. API chỉ chạy năm mạng trò, lấy trung bình, hiệu chỉnh thành xác suất, rồi so với ngưỡng 0,37. Không cần TabICL, nên p95 khoảng 92 mili giây.

Bên phải là kết quả: trò đạt AP 0,672, gần bằng thầy 0,673, và cao hơn chính mạng đó khi học nhãn 0/1, 0,667.

**Nếu được hỏi**

- **Ba khách trong bảng có thật không?** Có, là khách thật trong tập train (mã 1977-STDKI, 8720-RQSBJ và 3400-ESFUW), điểm lấy từ file điểm của thầy trong repo.
- **Thầy có thấy nhãn của khách mà nó chấm không?** Không. Tập train chia 5 phần; mỗi phần được chấm bởi một TabICL chỉ thấy 4 phần còn lại.
- **Vì sao năm mạng?** Mỗi mạng lệch một chút do khởi tạo ngẫu nhiên; lấy trung bình cho điểm ổn định hơn. Năm mạng nhỏ vẫn chạy nhanh.
- **PLR là gì?** Cách biến mỗi cột số như số tháng hay cước tháng thành một vector qua các hàm sin và cos, giúp mạng học các ngưỡng như "dưới 12 tháng".
- **Sao không dùng thẳng TabICL?** Mỗi lần dự đoán nó phải đọc lại cả tập train, chậm và nặng cho API. Trò giữ gần trọn độ chính xác mà nhanh hơn nhiều.

## Slide 12. Deep learning: MLP học từ TabICL, ngang XGBoost đã tune

*Khoảng 40 giây*

**Nói**

Slide trước là cách v5 hoạt động; slide này so kết quả của nó với các model khác.

Biểu đồ là kết quả 10 lần cross-validation, so với XGBoost đã tune. E07 đạt ROC-AUC 0,852 và AP 0,672, bằng model thầy và cao nhất trong các model phục vụ được.

Nhóm muốn nói rõ một điều: mức hơn XGBoost đã tune chỉ là 0,005 và chưa có ý nghĩa thống kê. Kết luận đúng là E07 ngang XGBoost, chứ chưa phải là tốt hơn. Cách làm này không mới: một nghiên cứu năm 2026 đã chưng cất các model như TabICL trên 153 bộ dữ liệu. Phần của nhóm là áp dụng, kiểm chứng và đưa vào vận hành. Nhóm chọn E07 vì nó có AP trung bình cao nhất trong các model phục vụ được, không thua baseline nào và đủ nhanh cho API.

**Nếu được hỏi**

- **AP 0,672 có phải đúng 67,2% không?** Không. AP là điểm xếp hạng: người rời đi thật càng nằm gần đầu danh sách thì AP càng cao. Xếp ngẫu nhiên được khoảng 0,265, hoàn hảo là 1.
- **Chưa có ý nghĩa thống kê nghĩa là sao?** Khoảng tin cậy 95% của mức chênh với XGBoost đã tune là từ −0,007 đến +0,017, có chứa số 0. Nhóm dùng hiệu chỉnh Nadeau-Bengio vì các fold dùng chung dữ liệu train.
- **Trước đây nhóm nói thắng 10/10 fold?** Đúng, nhưng đó là so với XGBoost chạy một seed, chưa tune, trong khi E07 là trung bình năm mạng. Khi so công bằng thì E07 thắng 5 đến 7 trên 10 fold. Nhóm đã sửa lại kết luận.
- **Distillation có ích không?** Có, khoảng +0,006 AP so với cùng mạng đó học từ nhãn 0/1.
- **Không dùng mạng nơ-ron thì có đạt được không?** Có. XGBoost học theo điểm của TabICL cũng đạt 0,672. Phần hơn đến từ điểm của model thầy.
- **Transformer tự huấn luyện thì sao?** FT-Transformer đạt 0,653, thấp hơn XGBoost. Mỗi fold chỉ có khoảng 4.000 khách, quá ít để attention học từ đầu.
- **Model thầy có thấy dữ liệu val hay test không?** Không. Nó chỉ chấm tập train, theo kiểu out-of-fold: mỗi khách được chấm bởi một model không thấy nhãn của khách đó.
- **Giấy phép?** Mã nguồn TabICL dùng giấy phép BSD-3. Nhóm chưa kiểm tra riêng giấy phép của file trọng số.

## Slide 13. Vì sao mọi model dừng quanh AP 0,67

*Khoảng 45 giây*

**Nói**

Câu hỏi tự nhiên là: vì sao thử bao nhiêu model, kể cả deep learning, đều dừng quanh AP 0,67? Nhóm làm phân tích lỗi để trả lời.

Biểu đồ đếm, với mỗi khách, có bao nhiêu trong năm model đoán sai: Logistic, XGBoost, MLP-PLR, v5 và TabICL. 76% khách cả năm đều đúng. 16% khách cả năm đều sai. Ở giữa rất ít. Nghĩa là các model sai cùng một chỗ, nên ghép thêm model cũng không sửa được.

Hai model mạnh nhất là XGBoost và v5 chọn trùng 89% khách trong top 10%, nên danh sách gọi gần như giống nhau.

Tăng dữ liệu cũng giúp ít: dùng gấp năm lần khách để train, AP chỉ tăng khoảng 0,02.

Và có 51 khách mang hồ sơ giống hệt người khác nhưng một người rời, một người ở. Không model nào phân biệt được hai người này từ 20 cột dữ liệu.

Kết luận: muốn tốt hơn thì cần thêm thông tin về khách, ví dụ lịch sử gọi tổng đài hay khiếu nại, chứ không phải model phức tạp hơn.

**Nếu được hỏi**

- **"Đoán sai" tính thế nào?** Mỗi model gắn cờ số khách bằng đúng tỉ lệ churn của fold, rồi so với nhãn thật. Cách này công bằng giữa các model vì cùng số người được gắn cờ.
- **Số liệu lấy từ đâu?** Cross-validation 2 lần 5 fold trên train và val, 5.986 khách; tập test vẫn khoá. Chạy lại bằng `make error-analysis`, khoảng 30 giây. Chi tiết ở `reports/error_analysis.md`.

## Slide 14. Chọn ngưỡng theo lợi nhuận: 0,37 đã gần tối ưu

*Khoảng 35 giây*

**Nói**

Bây giờ chuyển từ điểm số sang tiền. Trục ngang là ngưỡng, trục dọc là lợi nhuận.

Nhóm giả định: mỗi cuộc gọi tốn 10 đô cộng một tháng cước làm ưu đãi; 30% khách sắp rời sẽ đổi ý; giữ được một khách thì có thêm 12 tháng cước.

Với ngưỡng 0,37, lợi nhuận khoảng 26.600 đô trên 1.056 khách của tập val. Ngưỡng tốt nhất là 0,27 nhưng hơn chưa tới 1%, nên nhóm giữ nguyên. Còn nếu gọi tất cả thì gần như hoà vốn. Nói cách khác, giá trị của model nằm ở chỗ biết không cần gọi ai.

**Nếu được hỏi**

- **Nếu chỉ giữ được 20% thì sao?** Vẫn lãi nhưng ít hơn: khoảng 8.400 đô ở ngưỡng hiện tại, 9.900 đô nếu nâng ngưỡng lên 0,45. Số thật cần thay bằng chi phí của công ty.

## Slide 15. SHAP: model dựa vào đâu và nên làm gì

*Khoảng 40 giây*

**Nói**

Model dựa vào đâu? Trong biểu đồ này, mỗi chấm là một khách. Chấm nằm bên phải là làm tăng rủi ro, bên trái là giảm. Ví dụ ở dòng đầu, cụm xanh bên phải là khách ký theo tháng: hợp đồng ngắn đẩy rủi ro lên.

Hai yếu tố mạnh nhất là loại hợp đồng và số tháng đã dùng, đúng như phần EDA.

Bảng bên phải là chỗ biến lý do thành hành động. Nếu khách ký hợp đồng ngắn thì gợi ý hợp đồng dài hơn; nếu thiếu hỗ trợ kỹ thuật thì tặng hỗ trợ. Với model nơ-ron đang chạy, API chọn hành động theo bảng luật này; biểu đồ SHAP của từng khách hiện trên trang chăm sóc.

Một lưu ý: SHAP giải thích model, không chứng minh nguyên nhân. Muốn biết hành động có hiệu quả không thì phải thử nghiệm.

**Nếu được hỏi**

- **SHAP tính có chậm không?** Với mạng nơ-ron thì có: khoảng 0,1 giây mỗi khách, nhiều hơn cả mục tiêu 100 mili giây của API. Vì vậy `/predict` không tính SHAP mà chọn hành động theo luật; `/explain` và trang chăm sóc vẫn trả SHAP. Với XGBoost v1, TreeExplainer chỉ mất khoảng 0,15 mili giây nên `/predict` dùng thẳng lý do SHAP. Đây là điểm E07 kém XGBoost.

## Slide 16. Khách ở lại bao lâu: hợp đồng dài ở lại lâu hơn

*Khoảng 30 giây*

**Nói**

Biểu đồ này trả lời câu hỏi: khách rời đi vào lúc nào? Đường càng dốc xuống là mất khách càng nhanh.

Đường đỏ là hợp đồng theo tháng: sau một năm còn 69%, sau hai năm còn 57%. Hai đường còn lại gần như nằm ngang trong hai năm đầu: khách ký một hoặc hai năm ở lại gần hết.

Vì vậy gợi ý chính của hệ thống là mời khách chuyển sang hợp đồng dài hơn, và nên mời sớm, ngay trong năm đầu.

**Nếu được hỏi**

- **Có phải cứ ký dài là khách sẽ ở lại?** Chưa chắc. Khách vốn gắn bó cũng hay chọn hợp đồng dài. Cần thử A/B để tách hai điều này.

## Slide 17. Công bằng: khách cao tuổi bị gắn cờ nhầm nhiều hơn

*Khoảng 40 giây*

**Nói**

Nhóm kiểm tra xem model có đối xử khác nhau giữa các nhóm khách không. Giới tính thì không có chênh lệch rõ. Nhưng với khách cao tuổi thì có: những người thực ra không rời đi lại bị gắn cờ nhầm nhiều hơn 18 điểm phần trăm.

Model không hề dùng tuổi. Biểu đồ cho thấy chênh lệch đến từ hợp đồng, loại Internet và cước tháng, là những thứ khác nhau giữa hai nhóm.

Ở đây bị gắn cờ nhầm nghĩa là được gọi chăm sóc thêm, không bị từ chối dịch vụ. Nhóm chọn công khai con số này trong Model Card và đề nghị có người xem lại ưu đãi cho nhóm này.

**Nếu được hỏi**

- **Đổi sang model nơ-ron có làm tệ hơn không?** Không. XGBoost v1 có chênh lệch +0,19 trên cùng tập val, E07 là +0,18.
- **Sao không sửa luôn?** Đặt ngưỡng riêng theo tuổi nghĩa là dùng tuổi để ra quyết định. Việc đó cần chính sách của công ty, không nên do nhóm kỹ thuật tự quyết.

## Slide 18. Kiến trúc: sáu vùng, một stack Docker Compose

*Khoảng 35 giây*

**Nói**

Đây là toàn bộ kiến trúc, đọc từ trên xuống.

Hàng đầu là data pipeline vừa trình bày. Hàng giữa, từ trái sang: huấn luyện tạo ra một gói model; API nạp gói đó để phục vụ; Prometheus và Grafana theo dõi API; khi có cảnh báo, Alertmanager gửi tin nhắn vào nhóm Telegram.

Hàng thứ ba là CI/CD: push code thì tự kiểm tra, tạo image, diễn tập deploy, rồi agent mới áp dụng. Hàng cuối là CT: có dữ liệu mới thì huấn luyện lại, qua cổng chất lượng rồi chờ người duyệt.

Tất cả chạy bằng Docker Compose trên một máy. Model không nằm trong image, nên đổi model không cần build lại.

**Nếu được hỏi**

- **API có phụ thuộc MLflow không?** Không, lúc phục vụ API chỉ đọc gói model trên đĩa. MLflow tắt thì API vẫn chạy.
- **Sao không dùng Kubernetes?** Một máy là đủ cho quy mô này. Compose đơn giản và ai cũng chạy lại được. Khi cần nhiều bản sao thì mới chuyển.

## Slide 19. Trang cho đội chăm sóc: gọi ai, vì sao, nói gì

*Khoảng 35 giây*

**Nói**

Đây là trang đội chăm sóc dùng hằng ngày. Hàng trên cho biết có 811 khách rủi ro cao, chiếm 14,2% tổng cước tháng. Bên dưới là danh sách xếp từ rủi ro cao nhất.

Bấm vào một khách sẽ thấy điểm, hành động gợi ý và biểu đồ lý do. Với khách 7216-EWTRS, hệ thống gợi ý đề nghị hợp đồng dài hơn, vì khách ở mức rủi ro cao và đang dùng hợp đồng theo tháng. Gợi ý này lấy từ một bảng luật cố định theo lý do model đưa ra, không do AI viết; trang ghi rõ điều đó ngay dưới thẻ gợi ý.

Nhân viên còn có thể thử thay đổi. Khách này đang ở mức 91%. Chuyển sang hợp đồng một năm, điểm còn 84%. Thêm hỗ trợ kỹ thuật và thanh toán tự động thì còn 71%. Đây là điểm của model khi đổi thông tin, không phải lời hứa khách sẽ ở lại.

**Nếu được hỏi**

- **API có những endpoint nào?** /predict trả điểm, mức rủi ro và hành động. /explain trả SHAP. /customers trả danh sách. /ready cho biết version đang chạy. /metrics dành cho Prometheus.

## Slide 20. Giám sát: một dashboard Grafana duy nhất

*Khoảng 25 giây*

**Nói**

Hệ thống có một dashboard Grafana, gồm cả phần vận hành và một hàng số liệu kinh doanh.

Về kỹ thuật, 95% request trả lời trong 92 mili giây, không có lỗi trong bài kiểm tra tải.

Về kinh doanh, có 2.271 khách từ mức trung bình trở lên nên gọi. Theo giả định chi phí lúc nãy, lợi nhuận kỳ vọng khoảng 173 nghìn đô. Đây là ước tính từ điểm của model, chưa phải kết quả thật.

**Nếu được hỏi**

- **173 nghìn đô tính thế nào?** Với 2.271 khách: chi phí gọi và ưu đãi khoảng 194 nghìn, doanh thu kỳ vọng giữ lại khoảng 367 nghìn. Công thức nằm ở src/churn/campaign.py. Danh sách có cả khách model đã học nên con số hơi lạc quan.
- **Có những cảnh báo nào?** Sáu: ApiDown, HighErrorRate, FeatureDrift, ScoreDrift, RetrainFailed, DeployFailed.
- **Cảnh báo kêu thì làm gì?** API sập hoặc nhiều lỗi: xem log, bật lại hoặc quay về model cũ. Drift: tìm cột bị lệch, lỗi dữ liệu thì sửa nguồn, thay đổi thật thì huấn luyện lại. Retrain lỗi: model cũ vẫn chạy, đọc lý do rồi sửa. Deploy lỗi: agent tự thử quay về bản cũ, người kiểm tra lại. Chi tiết ở docs/ALERT_RUNBOOK.md.
- **Cảnh báo có gửi email không?** Chưa. Hiện chỉ xem trên Prometheus và Grafana. Muốn gửi ra ngoài cần thêm Alertmanager.

## Slide 21. CI/CD và CT: máy làm việc lặp lại, người quyết định

*Khoảng 45 giây*

**Nói**

Phần tự động hoá gồm ba luồng, đọc từ trên xuống. Khung cam là những chỗ con người quyết định.

CI: mỗi lần push, code được kiểm tra và test, sau đó mới tạo image. CD: agent đọc trạng thái mong muốn trên GitHub mỗi 5 phút, áp dụng, và tự quay lại nếu lỗi.

CT: sáng thứ Hai hằng tuần, hoặc khi bấm chạy workflow retrain trên GitHub Actions, nếu có dữ liệu mới thì huấn luyện lại. Workflow chạy trên máy của nhóm qua self-hosted runner, vì MLflow nằm ở đó. Model mới phải không kém bản cũ quá 0,01 AP, không làm chênh lệch với khách cao tuổi tệ đi, và chấm đúng các dòng mẫu.

Drift: hệ thống so dữ liệu đang nhận với dữ liệu lúc huấn luyện, lệch quá mức thì cảnh báo.

Xin lưu ý: drift chỉ cảnh báo, không tự huấn luyện lại. Và model qua cổng cũng chỉ là ứng viên, người duyệt mới là người quyết định.

**Nếu được hỏi**

- **Sao drift không tự kích hoạt retrain?** Drift có thể do lỗi dữ liệu, và huấn luyện lại trên dữ liệu lỗi còn tệ hơn. Hơn nữa phải có dữ liệu mới kèm nhãn thì huấn luyện lại mới có ích.
- **PSI là gì?** Số đo độ lệch giữa hai phân phối. Dưới 0,1 là ổn, trên 0,2 thì cảnh báo.
- **Chạy lúc mấy giờ?** 02:00 UTC thứ Hai, tức 9 giờ sáng giờ Việt Nam.

## Slide 22. Demo trực tiếp (6 phút)

*Khoảng 20 giây giới thiệu, sau đó demo 6 phút*

**Nói**

Bây giờ nhóm xin demo trực tiếp, gồm năm bước.

Mở trang chăm sóc và chọn khách rủi ro cao nhất. Xem lý do, rồi thử đổi hợp đồng để thấy điểm giảm từ 91 xuống 84%. Rollback từ model nơ-ron v5 về XGBoost v1. Quay lại v5. Cuối cùng là tắt API: khoảng một phút rưỡi sau, nhóm Telegram nhận tin ApiDown, bật lại thì nhận tin đã khắc phục.

**Nếu được hỏi**

- **Bước cảnh báo mất bao lâu?** Đo thật khoảng 1,5 phút từ lúc tắt đến lúc tin Telegram tới, vì Prometheus đợi 1 phút để chắc API chết thật. Nên tắt API rồi nói tiếp trong lúc chờ. Nếu mạng có vấn đề, `make alert-test` gửi một tin thử.

## Slide 23. Hạn chế và bước tiếp theo

*Khoảng 35 giây*

**Nói**

Nhóm muốn nói thẳng về hạn chế. Dữ liệu chỉ là một lần chụp, nên model nhận ra khách giống người đã rời đi, chứ chưa dự báo được họ rời trong bao nhiêu ngày. Hành động gợi ý chưa được chứng minh hiệu quả. Model nơ-ron E07 chưa được chứng minh là hơn XGBoost và chưa có số trên tập test. Và sau khi triển khai, hệ thống chưa có nhãn thật để đo lại độ chính xác.

Bước tiếp theo quan trọng nhất là thử A/B: gọi một nửa nhóm rủi ro cao rồi so với nửa còn lại. Sau đó là đưa bước chấm điểm của TabICL vào job huấn luyện lại hằng tuần, và thu nhãn thật để đo model sau triển khai.

**Nếu được hỏi**

- **Nếu làm lại từ đầu thì đổi gì?** Dùng cross-validation ngay từ đầu thay vì một tập val, và thiết kế thử A/B song song với model.

## Slide 24. Tóm lại

*Khoảng 25 giây*

**Nói**

Tóm lại có ba ý. Model đáng tin: model deep learning E07 ngang XGBoost đã tune khi cross-validation, ROC-AUC 0,85, và XGBoost v1 đạt cả ba mục tiêu trên tập test chỉ chấm một lần. Có giá trị kinh doanh: biết nên gọi ai, vì sao và nói gì. Và vận hành được: có giám sát, tự kiểm tra, tự quay lại khi lỗi, nhưng con người vẫn giữ quyền quyết định.

Nhóm em xin cảm ơn thầy cô và các bạn. Nhóm sẵn sàng nhận câu hỏi ạ.

## Slide 25 (dự phòng). Luồng MLflow chi tiết: tracking, registry, deploy

*Chỉ mở khi được hỏi về MLflow, khoảng 30 giây*

**Nói**

Slide này đi sâu vào đường đi của một model, theo các số trên hình.

Huấn luyện xong, mọi tham số, chỉ số và gói model được ghi vào MLflow. Model được đăng ký thành một version với nhãn challenger, nghĩa là ứng viên.

Người duyệt xem kết quả rồi chạy lệnh promote, nhãn champion chuyển sang version mới. Deploy agent tải champion về, kiểm tra bằng vài dòng mẫu đã biết trước đáp án, rồi khởi động lại API. Nếu kiểm tra thất bại, nó tự quay về bản cũ.

**Nếu được hỏi**

- **Golden rows là gì?** Vài khách mẫu lưu kèm điểm đúng trong gói model. Khi nạp, API chấm lại; lệch là từ chối model đó.
