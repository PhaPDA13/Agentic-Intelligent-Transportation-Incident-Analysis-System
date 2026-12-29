# Cơ sở Tri thức Mẫu về Luật Giao thông & Quy trình Điều phối Sự cố

> **Lưu ý:** Đây là bộ tài liệu **mẫu (seed knowledge base)** phục vụ phát triển và kiểm thử pipeline RAG trên Qdrant. Trước khi đánh giá chính thức (RAGAS / báo cáo), hãy bổ sung nguyên văn các văn bản pháp luật hiện hành (Luật Trật tự, an toàn giao thông đường bộ và Nghị định xử phạt vi phạm hành chính tương ứng) cùng số điều/khoản chính xác.

## Dừng, đỗ xe bất thường trên làn đường lưu thông (stopped_vehicle)
- **Bối cảnh áp dụng:** Phương tiện dừng hoặc đỗ giữa làn xe đang lưu thông, tại giao lộ hoặc trong đoạn đường cấm dừng/đỗ gây cản trở.
- **Quy định tham chiếu:** Người điều khiển phương tiện dừng, đỗ xe phải tuân thủ biển báo, không dừng đỗ tại vị trí gây cản trở giao thông, trong phạm vi giao lộ, trên cầu hoặc phần đường dành cho xe ưu tiên. Trường hợp xe hỏng máy bất khả kháng phải bật đèn cảnh báo nguy hiểm, đặt vật báo hiệu và nhanh chóng đưa xe sát lề đường.
- **Đánh giá mức độ:**
  - *Cấp 1 (Nhẹ):* Xe dừng sát lề trong thời gian ngắn, không gây cản trở dòng xe hoặc là cảnh báo giả từ camera.
  - *Cấp 2 (Trung bình):* Xe dừng giữa làn làm giảm tốc độ dòng xe, bắt đầu ùn ứ cục bộ.
  - *Cấp 3 (Nghiêm trọng):* Xe dừng chắn hoàn toàn làn lưu thông chính, chắn lối xe ưu tiên hoặc có nguy cơ va chạm thứ cấp cao.
- **Quy trình ứng phó:** Xác minh qua hình ảnh hiện trường xe có đang hỏng máy hay dừng đỗ sai quy định; nếu gây cản trở, điều phối CSGT/thanh tra giao thông hoặc xe cứu hộ tiếp cận hiện trường và phát cảnh báo cho các phương tiện đi tới.

## Ùn tắc giao thông cục bộ (congestion)
- **Bối cảnh áp dụng:** Mật độ phương tiện vượt ngưỡng và vận tốc trung bình toàn đoạn giảm thấp kéo dài nhiều giây.
- **Quy định tham chiếu:** Khi xảy ra ùn tắc, các phương tiện phải tuân theo hiệu lệnh điều khiển giao thông của lực lượng chức năng hoặc điều chỉnh chu kỳ đèn tín hiệu từ trung tâm điều hành; nghiêm cấm lấn làn ngược chiều, đi lên vỉa hè hoặc vượt đèn đỏ gây khóa chặt giao lộ.
- **Đánh giá mức độ:**
  - *Cấp 2 (Trung bình):* Ùn tắc cục bộ một hướng đường hoặc một nhịp đèn, phương tiện vẫn di chuyển chậm.
  - *Cấp 3 (Nghiêm trọng):* Kẹt cứng nhiều hướng giao lộ, lan sang tuyến kế cận hoặc có xe cứu thương/cứu hỏa bị mắc kẹt.
- **Quy trình ứng phó:** Rà soát nguyên nhân gốc (va chạm nhẹ, xe chết máy, ngập nước, mưa lớn hay lưu lượng cao giờ cao điểm). Đề xuất tăng thời lượng pha xanh theo hướng thoát xe, mở phân luồng từ xa và hiển thị cảnh báo lên bảng thông tin giao thông điện tử (VMS).

## Va chạm và tai nạn giao thông (potential_collision)
- **Bối cảnh áp dụng:** Bounding box phương tiện giao nhau đột ngột kèm giảm tốc độ mạnh về gần 0 km/h.
- **Quy định tham chiếu:** Khi xảy ra tai nạn giao thông, người liên quan phải dừng xe ngay tại hiện trường, giữ nguyên hiện trường, cấp cứu người bị nạn (nếu có), báo ngay cho cơ quan công an/cấp cứu gần nhất và đặt cảnh báo an toàn tránh va chạm liên hoàn.
- **Đánh giá mức độ:**
  - *Cấp 1 (Nhẹ - Cảnh báo giả):* Hai phương tiện chỉ che khuất góc nhìn camera (occlusion) rồi tiếp tục di chuyển bình thường, không có dấu hiệu va chạm.
  - *Cấp 3 (Nghiêm trọng):* Xác nhận có va chạm vật lý, phương tiện biến dạng/ngã đổ, có người trên mặt đường hoặc gây ách tắc nghiêm trọng.
- **Quy trình ứng phó:** Kiểm chứng chéo chuỗi keyframes trước-trong-sau sự cố để loại trừ che khuất góc nhìn. Nếu xác nhận va chạm: kích hoạt cảnh báo khẩn cấp, lưu bằng chứng hình ảnh/biển số (OCR), thông báo CSGT, cấp cứu 115 (nếu nghi ngờ có thương vong) và đề xuất phương án phân luồng tạm thời.

## Cản trở xe ưu tiên (priority_vehicle)
- **Bối cảnh áp dụng:** Xe cứu thương, xe cứu hỏa hoặc xe công vụ làm nhiệm vụ khẩn cấp bị kẹt sau phương tiện khác hoặc bị cản lối tại giao lộ.
- **Quy định tham chiếu:** Khi có tín hiệu của xe ưu tiên đang làm nhiệm vụ, người tham gia giao thông phải nhanh chóng giảm tốc độ, tránh hoặc dừng lại sát lề đường bên phải để nhường đường; không được gây cản trở xe ưu tiên.
- **Đánh giá mức độ:** Luôn xếp **Cấp 3 (Nghiêm trọng)** khi xác nhận xe ưu tiên bị cản trở.
- **Quy trình ứng phó:** Ưu tiên mở làn xanh đèn tín hiệu dọc lộ trình dự kiến, điều phối lực lượng tại giao lộ phía trước giải tỏa điểm nghẽn và ghi nhận phương tiện cố tình không nhường đường (nếu có).

## Điều kiện thời tiết xấu và ngập nước (weather_flooding)
- **Bối cảnh áp dụng:** Mưa lớn, mặt đường trơn trượt, tầm nhìn kém ban đêm hoặc ngập nước cục bộ khiến xe giảm tốc hoặc chết máy hàng loạt.
- **Quy định tham chiếu:** Trong điều kiện mưa lớn, tầm nhìn hạn chế, người lái xe phải bật đèn chiếu sáng phù hợp, giữ khoảng cách an toàn lớn hơn bình thường và làm chủ tốc độ.
- **Quy trình ứng phó:** Phân biệt rõ giảm tốc do thời tiết với sự cố va chạm; tăng cảnh báo an toàn trên tuyến, thông báo đơn vị thoát nước đô thị nếu phát hiện ngập sâu gây chết máy hàng loạt.

## Phân cấp xử lý sự cố (severity_protocol)
- **Cấp 1 (Nhẹ / low):** Cảnh báo giả do che khuất góc nhìn hoặc xe dừng tạm không cản trở → Ghi log vào cơ sở dữ liệu lịch sử để theo dõi, **không** phát cảnh báo khẩn.
- **Cấp 2 (Trung bình / medium):** Ùn tắc cục bộ hoặc xe dừng cản trở một phần làn → Sinh biên bản sự cố và đề xuất điều chỉnh chu kỳ đèn tín hiệu / nhắc lực lượng điều tiết.
- **Cấp 3 (Nghiêm trọng / high):** Va chạm/tai nạn giao thông, cản trở xe cứu thương/cứu hỏa, hoặc tắc nghẽn nghiêm trọng chặn toàn bộ làn → Sinh biên bản khẩn cấp, lưu bằng chứng ảnh + metadata và kích hoạt điều phối ngay.
