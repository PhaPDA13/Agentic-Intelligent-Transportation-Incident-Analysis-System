# Cơ sở Tri thức Luật Giao thông Đường bộ & Quy trình Điều phối Sự cố

> **Căn cứ pháp lý chính:**
> - **Luật Trật tự, an toàn giao thông đường bộ số 36/2024/QH15** (có hiệu lực từ 01/01/2025).
> - **Nghị định 168/2024/NĐ-CP** quy định xử phạt vi phạm hành chính về trật tự, an toàn giao thông đường bộ; trừ điểm, phục hồi điểm giấy phép lái xe (có hiệu lực từ 01/01/2025; quỹ điểm mặc định 12 điểm/năm).
>
> *Lưu ý: Tóm tắt phục vụ RAG & điều phối sự cố; khi viện dẫn chính thức trong hồ sơ xử phạt hoặc luận văn, nên đối chiếu lại bản công báo đầy đủ.*

## Dừng, đỗ xe bất thường trên làn đường lưu thông (stopped_vehicle)
- **Bối cảnh áp dụng:** Phương tiện dừng hoặc đỗ giữa làn xe đang lưu thông, tại giao lộ, trên cầu, làn dừng xe khẩn cấp hoặc đoạn đường cấm dừng/đỗ gây cản trở.
- **Quy định luật (Điều 18 Luật 36/2024/QH15):**
  - *Dừng xe:* đứng yên tạm thời, không tắt máy và không rời vị trí lái (trừ đóng/mở cửa, xếp dỡ hàng, kiểm tra kỹ thuật nhưng phải dùng phanh đỗ/biện pháp an toàn).
  - *Đỗ xe:* đứng yên không giới hạn thời gian; phải dùng phanh đỗ, đỗ trên đường dốc phải đánh lái về phía lề đường và chèn bánh; sát lề phải không quá **0,25 m** đối với đường phố.
  - **Cấm dừng, đỗ xe tại:** bên trái đường một chiều; đoạn đường cong/gần đầu dốc khuất tầm nhìn; trên cầu, gầm cầu vượt (trừ nơi cho phép); song song cùng chiều xe đang dừng/đỗ khác; phần đường người đi bộ qua đường, nơi giao nhau và trong phạm vi **05 m** từ mép đường giao nhau; trước cổng và trong phạm vi **05 m** hai bên cổng trụ sở cơ quan/tổ chức; nơi phần đường chỉ đủ 1 làn xe cơ giới; phạm vi an toàn đường sắt; nơi che khuất biển báo/đèn tín hiệu; trên miệng cống thoát nước, hầm điện.
- **Mức xử phạt (Nghị định 168/2024/NĐ-CP):**
  - **Ô tô — dừng, đỗ, quay đầu trái quy định gây ùn tắc giao thông:** Phạt tiền **4.000.000 – 6.000.000 đồng** (điểm k khoản 5 Điều 6), **trừ 02 điểm GPLX** (điểm a khoản 16 Điều 6).
  - **Ô tô — dừng, đỗ trên đường cao tốc / làn dừng xe khẩn cấp:** Phạt tiền **12.000.000 – 14.000.000 đồng**, **trừ 06 điểm GPLX** (Điều 6) nếu dừng/đỗ không đúng nơi quy định, hoặc gặp sự cố kỹ thuật ở làn/dải dừng xe khẩn cấp mà **không bật đèn cảnh báo nguy hiểm**, hoặc dừng trên một phần làn chạy do sự cố mà **không bật đèn khẩn cấp / không đặt biển cảnh báo "Chú ý xe đỗ" (hoặc đèn cảnh báo) tối thiểu 150 m** phía sau xe.
  - **Xe mô tô, xe gắn máy:** Dừng/đỗ ở lòng đường đô thị gây cản trở giao thông phạt **400.000 – 600.000 đồng** (Điều 7); dừng/đỗ trên cầu phạt **600.000 – 800.000 đồng** (Điều 7).
- **Đánh giá mức độ:**
  - *Cấp 1 (Nhẹ):* Xe dừng sát lề thời gian ngắn, không gây cản trở hoặc là cảnh báo giả từ camera.
  - *Cấp 2 (Trung bình):* Xe dừng giữa làn làm giảm tốc độ dòng xe, bắt đầu ùn ứ cục bộ.
  - *Cấp 3 (Nghiêm trọng):* Xe dừng chắn hoàn toàn làn lưu thông chính, chắn lối xe ưu tiên hoặc có nguy cơ va chạm thứ cấp cao (đặc biệt trên cầu/cao tốc).
- **Quy trình ứng phó:** Xác minh qua chuỗi keyframes xem xe hỏng máy bật đèn khẩn cấp hay dừng đỗ sai quy định; nếu gây cản trở, điều phối CSGT/thanh tra giao thông hoặc xe cứu hộ tiếp cận hiện trường và phát cảnh báo cho phương tiện đi tới.

## Ùn tắc giao thông cục bộ (congestion)
- **Bối cảnh áp dụng:** Mật độ phương tiện vượt ngưỡng và vận tốc trung bình toàn đoạn giảm thấp kéo dài nhiều giây.
- **Quy định & xử phạt liên quan khi ùn tắc (Nghị định 168/2024/NĐ-CP):**
  - **Ô tô chạy vào làn dừng xe khẩn cấp hoặc lề đường cao tốc không đúng quy định:** Phạt tiền **4.000.000 – 6.000.000 đồng**, **trừ 02 điểm GPLX**.
  - **Ô tô dừng/đỗ/quay đầu trái quy định gây ùn tắc:** Phạt tiền **4.000.000 – 6.000.000 đồng**, **trừ 02 điểm GPLX** (điểm k khoản 5, điểm a khoản 16 Điều 6).
  - Nghiêm cấm vượt đèn đỏ, đi ngược chiều hoặc lấn làn khi xảy ra ùn tắc gây khóa chặt giao lộ.
- **Đánh giá mức độ:**
  - *Cấp 2 (Trung bình):* Ùn tắc cục bộ một hướng đường hoặc một nhịp đèn, phương tiện vẫn di chuyển chậm.
  - *Cấp 3 (Nghiêm trọng):* Kẹt cứng nhiều hướng giao lộ, lan sang tuyến kế cận hoặc có xe cứu thương/cứu hỏa bị mắc kẹt.
- **Quy trình ứng phó:** Rà soát nguyên nhân gốc (va chạm nhẹ, xe chết máy, ngập nước, mưa lớn hay lưu lượng cao giờ cao điểm). Đề xuất tăng thời lượng pha xanh theo hướng thoát xe, mở phân luồng từ xa và hiển thị cảnh báo lên bảng thông tin giao thông điện tử (VMS).

## Va chạm và tai nạn giao thông (potential_collision)
- **Bối cảnh áp dụng:** Bounding box phương tiện giao nhau đột ngột kèm giảm tốc độ mạnh về gần 0 km/h.
- **Trách nhiệm bắt buộc (Điều 80 Luật 36/2024/QH15):**
  - *Người điều khiển phương tiện gây tai nạn và người liên quan:* Dừng ngay phương tiện, cảnh báo nguy hiểm, giữ nguyên hiện trường; trợ giúp người bị nạn và báo tin ngay cho cơ quan Công an, cơ sở y tế hoặc UBND nơi gần nhất; **ở lại hiện trường** cho đến khi Công an đến (trừ trường hợp đưa người bị nạn đi cấp cứu hoặc bị đe dọa tính mạng/sức khỏe nhưng sau đó phải trình báo ngay); cung cấp thông tin trung thực.
  - *Người có mặt tại nơi xảy ra tai nạn:* Giúp đỡ, cứu chữa kịp thời người bị nạn; báo tin cơ quan chức năng; tham gia bảo vệ hiện trường.
- **Mức xử phạt liên quan tai nạn giao thông (Nghị định 168/2024/NĐ-CP):**
  - **Ô tô liên quan trực tiếp đến vụ tai nạn mà không dừng ngay, không giữ nguyên hiện trường, không trợ giúp người bị nạn:** Áp dụng phạt tiền theo điểm g khoản 4 và **trừ 02 điểm GPLX** (điểm a khoản 16 Điều 6). Nếu **gây tai nạn giao thông** mà không dừng ngay, không giữ nguyên hiện trường, không trợ giúp người bị nạn, không ở lại hoặc không trình báo ngay: phạt **16.000.000 – 18.000.000 đồng** (khoản 8 Điều 6).
  - **Xe mô tô, xe gắn máy liên quan trực tiếp đến tai nạn mà không dừng ngay, không giữ nguyên hiện trường, không trợ giúp người bị nạn:** Xử phạt theo điểm g khoản 4 và **trừ 02 điểm GPLX** (điểm a khoản 13 Điều 7).
  - **Vượt đèn đỏ / đi ngược chiều gây tai nạn:** Ô tô phạt **20.000.000 – 22.000.000 đồng**, **trừ 10 điểm GPLX**; xe máy phạt **10.000.000 – 14.000.000 đồng**, **trừ 10 điểm GPLX**.
- **Đánh giá mức độ:**
  - *Cấp 1 (Nhẹ - Cảnh báo giả):* Hai phương tiện chỉ che khuất góc nhìn camera (occlusion) rồi tiếp tục di chuyển bình thường, không có dấu hiệu va chạm.
  - *Cấp 3 (Nghiêm trọng):* Xác nhận có va chạm vật lý, phương tiện biến dạng/ngã đổ, có người trên mặt đường hoặc gây ách tắc nghiêm trọng.
- **Quy trình ứng phó:** Kiểm chứng chéo chuỗi keyframes trước-trong-sau sự cố để loại trừ che khuất góc nhìn. Nếu xác nhận va chạm: kích hoạt cảnh báo khẩn cấp, lưu bằng chứng hình ảnh/biển số (OCR), thông báo CSGT, cấp cứu 115 (nếu nghi ngờ có thương vong) và đề xuất phương án phân luồng tạm thời.

## Cản trở xe ưu tiên (priority_vehicle)
- **Bối cảnh áp dụng:** Xe cứu thương, xe cứu hỏa, xe công an/quân sự hoặc đoàn xe có CSGT dẫn đường đang phát tín hiệu ưu tiên bị kẹt sau phương tiện khác hoặc bị cản lối tại giao lộ.
- **Quy định luật (Điều 27 Luật 36/2024/QH15):**
  - *6 nhóm xe ưu tiên:* (1) Xe chữa cháy đi làm nhiệm vụ; (2) Xe quân sự, công an, kiểm sát đi làm nhiệm vụ khẩn cấp; (3) Đoàn xe có CSGT dẫn đường; (4) Xe cứu thương đi làm nhiệm vụ cấp cứu; (5) Xe hộ đê, cứu nạn cứu hộ, khắc phục thiên tai/dịch bệnh/khẩn cấp; (6) Đoàn xe tang.
  - Xe ưu tiên được đi trước qua giao lộ, không bị hạn chế tốc độ, được phép đi không phụ thuộc đèn tín hiệu/vào đường ngược chiều (riêng cao tốc chỉ đi ngược chiều trên làn dừng khẩn cấp).
  - Người tham gia giao thông phải **giảm tốc độ, đi sát lề đường bên phải hoặc dừng lại nhường đường**; trường hợp buộc phải vi phạm tín hiệu (như vượt đèn đỏ) để nhường đường trong tình thế cấp thiết sẽ được xem xét không xử phạt.
- **Mức xử phạt không nhường đường / cản trở xe ưu tiên (Nghị định 168/2024/NĐ-CP):**
  - **Ô tô:** Phạt tiền **6.000.000 – 8.000.000 đồng** (điểm b khoản 6 Điều 6), **trừ 04 điểm GPLX**.
  - **Xe mô tô, xe gắn máy:** Phạt tiền **4.000.000 – 6.000.000 đồng** (điểm đ khoản 7 Điều 7), **trừ 04 điểm GPLX** (điểm b khoản 13 Điều 7).
  - **Xe máy chuyên dùng:** Phạt tiền **3.000.000 – 5.000.000 đồng** (điểm g khoản 6 Điều 8); nếu **gây tai nạn giao thông** phạt **14.000.000 – 16.000.000 đồng**.
- **Đánh giá mức độ:** Luôn xếp **Cấp 3 (Nghiêm trọng)** khi xác nhận xe ưu tiên bị cản trở.
- **Quy trình ứng phó:** Ưu tiên mở làn xanh đèn tín hiệu dọc lộ trình dự kiến, điều phối lực lượng tại giao lộ phía trước giải tỏa điểm nghẽn và ghi nhận phương tiện cố tình không nhường đường.

## Vượt đèn đỏ và đi ngược chiều (traffic_signal_wrong_way)
- **Bối cảnh áp dụng:** Phương tiện không chấp hành hiệu lệnh đèn tín hiệu giao thông (đèn đỏ, đèn vàng) hoặc đi ngược chiều đường một chiều / đường có biển "Cấm đi ngược chiều".
- **Mức xử phạt (Nghị định 168/2024/NĐ-CP):**
  - **Ô tô — vượt đèn đỏ:**
    - Không gây tai nạn: **18.000.000 – 20.000.000 đồng** (điểm b khoản 9 Điều 6), **trừ 04 điểm GPLX** (điểm b khoản 16 Điều 6).
    - Gây tai nạn: **20.000.000 – 22.000.000 đồng** (điểm b khoản 10 Điều 6), **trừ 10 điểm GPLX** (điểm d khoản 16 Điều 6).
  - **Ô tô — đi ngược chiều:**
    - Không gây tai nạn: **18.000.000 – 20.000.000 đồng**, **trừ 04 điểm GPLX**.
    - Gây tai nạn: **20.000.000 – 22.000.000 đồng**, **trừ 10 điểm GPLX**.
    - Đi ngược chiều trên đường cao tốc: **30.000.000 – 40.000.000 đồng**, **trừ 10 điểm GPLX**.
  - **Xe mô tô, xe gắn máy — vượt đèn đỏ:**
    - Không gây tai nạn: **4.000.000 – 6.000.000 đồng**.
    - Gây tai nạn: **10.000.000 – 14.000.000 đồng**, **trừ 10 điểm GPLX**.
  - **Xe mô tô, xe gắn máy — đi ngược chiều:**
    - Không gây tai nạn: **4.000.000 – 6.000.000 đồng**, **trừ 02 điểm GPLX**.
    - Gây tai nạn: **10.000.000 – 14.000.000 đồng**, **trừ 10 điểm GPLX**.
- **Lưu ý xác minh:** Đối chiếu ngữ cảnh hình ảnh để loại trừ trường hợp tài xế chấp hành hiệu lệnh CSGT hoặc nhường đường xe ưu tiên đang làm nhiệm vụ.

## Điều kiện thời tiết xấu và ngập nước (weather_flooding)
- **Bối cảnh áp dụng:** Mưa lớn, mặt đường trơn trượt, tầm nhìn kém ban đêm hoặc ngập nước cục bộ khiến xe giảm tốc hoặc chết máy hàng loạt.
- **Nguyên tắc an toàn & xử lý:** Trong điều kiện mưa lớn, tầm nhìn hạn chế, người lái xe phải bật đèn chiếu sáng phù hợp, giảm tốc độ và tăng khoảng cách an toàn; trường hợp xe chết máy do ngập nước cần bật đèn cảnh báo nguy hiểm và di chuyển khỏi dòng xe nếu có thể.
- **Quy trình ứng phó:** Phân biệt rõ giảm tốc do thời tiết với sự cố va chạm; tăng cảnh báo an toàn trên tuyến, thông báo đơn vị thoát nước đô thị nếu phát hiện ngập sâu gây chết máy hàng loạt.

## Phân cấp xử lý sự cố (severity_protocol)
- **Cấp 1 (Nhẹ / low):** Cảnh báo giả do che khuất góc nhìn hoặc xe dừng tạm không cản trở → Ghi log vào cơ sở dữ liệu lịch sử để theo dõi, **không** phát cảnh báo khẩn.
- **Cấp 2 (Trung bình / medium):** Ùn tắc cục bộ, ngập nước hoặc xe dừng cản trở một phần làn → Sinh biên bản sự cố và đề xuất điều chỉnh chu kỳ đèn tín hiệu / nhắc lực lượng điều tiết.
- **Cấp 3 (Nghiêm trọng / high):** Va chạm/tai nạn giao thông, cản trở xe ưu tiên (cứu thương, cứu hỏa, công an...), hoặc tắc nghẽn nghiêm trọng chặn toàn bộ làn → Sinh biên bản khẩn cấp, lưu bằng chứng ảnh + metadata và kích hoạt điều phối ngay.
