# 🚦 Agentic Intelligent Transportation & Incident Analysis System
**Hệ thống Giám sát, Phân tích Sự cố và Điều phối Giao thông Thông minh dựa trên Đa tác tử Thị giác**

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-orange.svg)
![Computer Vision](https://img.shields.io/badge/CV-YOLOv11_%7C_ByteTrack-red.svg)
![Vector DB](https://img.shields.io/badge/VectorDB-Qdrant-purple.svg)

---

## Chạy thử trên Windows

Bản hiện tại nhận **tệp video hoặc thư mục ảnh**. YOLO và ByteTrack phát hiện các dấu hiệu bất thường. LangGraph kết hợp mô hình thị giác với tài liệu Markdown trong Qdrant. FastAPI lưu sự kiện vào SQLite theo mặc định và phục vụ dashboard qua WebSocket và MJPEG. Các mục về RTSP, OCR, Text-to-SQL, Redis, PostGIS và Docker Compose bên dưới là hướng phát triển.

### Cài đặt

Mở PowerShell tại thư mục gốc của repo. Nếu đã có môi trường Python cho dự án, có thể bỏ qua dòng tạo môi trường.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m pytest -q
~~~

Để chạy CV, đặt trọng số YOLO đã huấn luyện tại `models/best.pt` và video tại `data/videos/demo.mp4` hoặc chỉ định `--model` và `--source`. Hai tệp này được bỏ qua trong Git. Có thể tạo `best.pt` bằng [notebook VN2V-Weather](notebooks/train_yolo11_vn2v.ipynb) sau khi được cấp quyền truy cập bộ dữ liệu. Bộ kiểm thử dùng ảnh và video tạm, không cần GPU hoặc trọng số.

### Chạy dashboard và camera

Trong cửa sổ thứ nhất, chạy máy chủ với VLM giả lập. Mọi khung hình trực tiếp và kết nối WebSocket dùng chung bộ nhớ của **một worker**. Có thể chạy nhiều tiến trình camera với các ID và thư mục đầu ra khác nhau cùng trỏ về máy chủ này.

~~~powershell
$env:VLM_PROVIDER = "mock"
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --workers 1
~~~

Mở [dashboard](http://127.0.0.1:8000/dashboard) để quản lý camera. Khi nâng cấp từ bản cũ, hãy khởi động lại FastAPI để đăng ký các API mới và tạo hai bảng `camera_profiles`, `monitoring_sessions` trong cơ sở dữ liệu hiện tại. Các sự kiện cũ được giữ nguyên.

1. Bấm **Thêm camera**. Chọn MP4 từ `VIDEOS_DIR` (mặc định `data/videos`), tải MP4 mới tối đa 512 MiB, chọn webcam 0–9 trên máy chạy API hoặc chọn luồng RTSP/IP đã đăng ký. Bấm **Xem trước**. Video tải lên được lưu với tên riêng ngay sau khi kiểm tra, kể cả khi bạn hủy cấu hình sau đó.
2. Đặt tên và mã duy nhất. Nhập vĩ độ và kinh độ nếu muốn hiển thị camera trên bản đồ. Mặc định các vị trí hiển thị trên lưới tọa độ cục bộ. Khi bật **Hiện đường phố**, trình duyệt gửi yêu cầu ảnh bản đồ của khu vực đang xem đến [OpenStreetMap](https://operations.osmfoundation.org/policies/tiles/).
3. Chọn các chức năng nhận diện. Để theo dõi một vùng, bấm 3–32 điểm theo thứ tự quanh biên, tránh đường tự cắt. Để ước tính km/h, chọn **Hiệu chỉnh tốc độ**, đánh dấu bốn góc của một hình chữ nhật trên mặt đường lần lượt từ trên trái, trên phải, dưới phải đến dưới trái. Nhập chiều rộng và chiều dài đo được theo mét. Không hiệu chỉnh thì tốc độ tính bằng px/s. Đổi nguồn sẽ xóa vùng và hiệu chỉnh trong bản nháp.
4. Kiểm tra cấu hình rồi chọn **Chỉ lưu** hoặc **Lưu và bắt đầu**. YOLO cần `models/best.pt`. Tắt nhận diện để chỉ phát video. VLM mặc định tắt cho camera quản lý trên dashboard. Khi bật, ảnh sự kiện sẽ được phân tích theo `VLM_PROVIDER` trên máy chủ. Chỉ bật VLM khi được phép chia sẻ ảnh với dịch vụ đó.

Mỗi camera chạy trong một tiến trình riêng. `CAMERA_LIMIT` mặc định là 4 camera hoạt động đồng thời, tính cả camera tạm dừng. Cân nhắc giảm giới hạn trên máy ít bộ nhớ. Khi mất kết nối, nguồn trực tiếp thử lại với thời gian chờ tăng dần tới 30 giây. Nút **Lịch sử** lọc theo camera và phiên đang xem. Để đổi tên, nguồn hay gỡ cấu hình, dừng camera rồi chọn **Chỉnh sửa**. Gỡ cấu hình giữ nguyên ảnh, video và sự kiện. Sau khi khởi động lại API, camera đã lưu ở trạng thái dừng cho đến khi bạn bấm **Bắt đầu**.

**Phiên mới** áp dụng cho tất cả camera và tính từ lần lưu sự kiện mới tiếp theo. Các sự kiện đang phân tích được tính theo thời điểm lưu lần đầu. Dùng bộ chọn phiên để xem lại phiên cũ hoặc **Tất cả lịch sử**. Nhật ký, thống kê và tra cứu sự kiện của Copilot dùng cùng phiên. Truyền `session_id` vào API danh sách, thống kê hoặc Copilot để lọc tương tự. Bỏ trường này để tra cứu toàn bộ lịch sử.

Đăng ký luồng mạng bằng cách đặt các tên nguồn trong `.env` trên máy chủ, sau đó khởi động lại FastAPI. Ví dụ dưới đây dùng tên máy minh họa.

~~~dotenv
CAMERA_STREAMS={"cong_bac":"rtsp://camera-a:554/live","cong_nam":"http://camera-b/mjpeg"}
~~~

Chỉ khai báo địa chỉ tin cậy. Trình duyệt chọn theo tên. Địa chỉ thật được giữ trên máy chủ. Tên luồng gồm tối đa 64 ký tự chữ cái ASCII, chữ số, gạch ngang và gạch dưới.

### Chạy camera độc lập bằng CLI

Để dùng tiến trình gửi từ bên ngoài, mở cửa sổ thứ hai và chọn mã chưa được quản lý trên dashboard. Nguồn này có thể xem, lọc và phóng to trên dashboard. Dùng tiến trình CLI để điều khiển nó. Xem thêm [tài liệu API](http://127.0.0.1:8000/docs).

~~~powershell
.\.venv\Scripts\python.exe scripts/run_full_pipeline.py --source data/videos/demo.mp4 --camera-id cam_01 --api-url http://127.0.0.1:8000 --realtime --no-save-video --out runs/cv_engine/cam_01
~~~

Để chạy theo lô mà không khởi động API, dùng lệnh sau.

~~~powershell
.\.venv\Scripts\python.exe scripts/run_full_pipeline.py --source data/videos/demo.mp4 --provider mock --out runs/cv_engine/demo
~~~

Dùng `--homography configs/cameras/cam_01.yaml` sau khi hiệu chỉnh đúng camera bằng [công cụ chọn bốn điểm](scripts/calibrate_homography.py). Nếu chưa hiệu chỉnh, tốc độ hiển thị bằng px/s. Số xe, tốc độ trung bình và cảnh báo ùn tắc dùng chung vùng quan tâm (ROI). `fps` trong bản tóm tắt là tốc độ của nguồn video. Video có thể không tạo sự kiện nếu không vượt các ngưỡng.

### Quyền truy cập và hình ảnh

- Để trống `OPERATOR_TOKEN`, `VIEWER_TOKEN` và `CAMERA_TOKENS` để chỉ cho phép truy cập và điều khiển từ máy cục bộ qua localhost hoặc 127.0.0.1. Khi đặt bất kỳ mã nào, các chức năng bảo vệ cần thông tin đăng nhập kể cả trên máy cục bộ. `/` và `/health` chỉ trả thông tin chung.
- Người điều hành đăng nhập bằng tên `operator` và mật khẩu `OPERATOR_TOKEN`. Tài khoản `viewer` chỉ có quyền xem và hỏi Copilot. Dùng các mã bí mật khác nhau. Các yêu cầu thay đổi dữ liệu tại `/api/v1/control` cần xác thực người điều hành và tiêu đề `X-Traffic-Control: 1`.
- Khi triển khai qua mạng, dùng HTTPS và WSS, đặt `OPERATOR_TOKEN`, `VIEWER_TOKEN` cùng `CAMERA_TOKENS` ở máy chủ như [cấu hình mẫu](.env.example). Mỗi camera cần một mã bí mật riêng. Dashboard dùng HTTP Basic với tên `viewer` và mật khẩu là `VIEWER_TOKEN`. API đọc và Copilot cũng chấp nhận Bearer token của người xem.
- Máy gửi độc lập chỉ cần `CAMERA_TOKEN` tương ứng với `--camera-id`. Khi chạy chung máy, script có thể lấy token từ `CAMERA_TOKENS`. Dùng mã bí mật riêng cho người xem và từng camera. Script yêu cầu HTTPS khi gửi token ra ngoài localhost. Không đưa thông tin đăng nhập vào URL. ID camera trên CLI gồm 1–80 chữ cái ASCII, chữ số, dấu gạch ngang hoặc gạch dưới.
- Script live tự tải ảnh JPEG qua `POST /api/v1/cameras/{camera_id}/evidence/{event_id}`. Client tự viết cần gửi các giá trị `path` mà máy chủ trả về theo thứ tự thời gian trong `keyframe_paths` của yêu cầu phân tích. API chỉ nhận mã ảnh đúng camera và sự kiện. Mỗi ảnh tối đa 5 MiB, mỗi sự kiện tối đa 10 ảnh và 12 MiB, mỗi lô tối đa 20 sự kiện và 24 MiB ảnh. Để xem ảnh, gửi cả `event_id` và `path` đến `GET /api/v1/keyframes`.
- Chế độ live gửi sự kiện sau khi thu đủ ảnh hoặc khi video kết thúc. Kiểm tra dung lượng thư mục `runs/` vì máy chủ giữ ảnh tại `runs/evidence/` và máy gửi cũng giữ bản ghi CV. Cần chính sách lưu giữ phù hợp trước khi chạy liên tục.

### Mô hình, dữ liệu và thống kê

- Bản `.env.example` dùng `mock` để chạy thử. `auto` có thể gửi ảnh thật đến Gemini khi có khóa, sau đó dùng Qwen nếu gặp lỗi. `qwen` dùng endpoint tương thích OpenAI. Chỉ dùng dịch vụ được phép xử lý ảnh camera. Trong chế độ live, đặt `VLM_PROVIDER` **trên máy chủ** rồi khởi động lại. `--provider` dành cho batch hoặc CLI phân tích. Biến môi trường của tiến trình được ưu tiên hơn `.env`.
- Để chạy lại phân tích từ tệp cục bộ đáng tin cậy, dùng `.\.venv\Scripts\python.exe -m app.agents.graph --events runs/cv_engine/demo/events.json --provider mock`. Kết quả mặc định nằm ở `runs/agents/results.json`.
- Qdrant cập nhật tài liệu Markdown khi tra cứu, gồm cả các mục đã xóa. Dùng collection riêng cho từng kho. Nếu một tiến trình khác đang giữ khóa Qdrant cục bộ, tiến trình sau lập chỉ mục trong RAM. Đặt `QDRANT_URL` để dùng chung máy chủ Qdrant. Muốn dùng PostgreSQL, cài thêm `psycopg[binary]` và cấu hình `DATABASE_URL` dạng `postgresql+psycopg://...`.
- `anomaly_type` là dấu hiệu gốc của CV. `incident_type` là kết luận dùng cho danh sách, biểu đồ và Copilot. Kết quả cũ có JSON trong tóm tắt được chuẩn hóa khi đọc, giữ nguyên dữ liệu gốc. Dashboard tìm kiếm trên máy chủ, phân trang 50 dòng và định kỳ cập nhật cả bản ghi cấp 1. Copilot hỗ trợ từ khóa, nhiều loại sự kiện, mức độ, camera, hôm nay và 7 ngày qua theo thời điểm lưu (UTC+7). Tài liệu truy xuất chỉ dùng để tham khảo.

## 📖 1. Tổng quan Đề tài (Overview)

Các hệ thống camera giám sát giao thông truyền thống chủ yếu dừng lại ở mức độ nhận diện cơ bản (đếm lưu lượng xe, bắt lỗi tĩnh như vượt đèn đỏ hoặc lấn làn) nhưng thiếu khả năng **hiểu ngữ cảnh (contextual understanding)**. Khi xảy ra các tình huống phức tạp như va chạm nhẹ gây ùn tắc cục bộ, xe chết máy giữa giao lộ, ngập nước hay cản trở xe ưu tiên, hệ thống cũ không thể tự động phân tích nguyên nhân gốc rễ để đưa ra phương án xử lý kịp thời.

Đề tài này giải quyết bài toán trên bằng cách kết hợp **Thị giác Máy tính (Computer Vision)** tốc độ cao với **Hệ thống Đa tác tử Suy luận (Multi-Agent System - LangGraph)** trên nền tảng **FastAPI**:
* **Tầng Thị giác (Perception):** Phát hiện phương tiện đặc thù (xe máy, ô tô, xe buýt, xe tải, xe cứu thương), theo dõi quỹ đạo, ước lượng vận tốc qua biến đổi phối cảnh và lọc ra các bất thường động học (Anomaly Trigger).
* **Tầng Suy luận (Reasoning):** Sử dụng Vision-Language Model (VLM) kết hợp RAG (Retrieval-Augmented Generation) trên đồ thị trạng thái LangGraph để đọc hiểu hiện trường, đối chiếu quy định giao thông, đánh giá mức độ nghiêm trọng và xuất báo cáo điều phối tự động.

---

## 🎯 2. Mục tiêu Nghiên cứu & Đóng góp Khoa học

1. **Xây dựng Pipeline Xử lý Bất đồng bộ (Event-Driven Architecture):** Tách biệt luồng xử lý video thời gian thực (30 FPS) với luồng suy luận VLM/LLM nặng để tối ưu hóa độ trễ (latency) và chi phí tính toán.
2. **Giải quyết bài toán Giao thông Hỗn hợp:** Tối ưu hóa mô hình phát hiện và theo dõi quỹ đạo phương tiện trong điều kiện mật độ cao (nhiều xe máy di chuyển xen kẽ ô tô) kết hợp ánh xạ tọa độ mặt đường 2D (Homography).
3. **Chuyển đổi từ "Giám sát Thụ động" sang "Phân tích Chủ động":** Giảm thiểu cảnh báo giả (False Positives) nhờ cơ chế kiểm chứng chéo của LangGraph giữa dữ liệu động học (vận tốc, khoảng cách) và ngữ cảnh hình ảnh.
4. **Trợ lý Điều hành Tương tác (Traffic Copilot):** Cho phép cán bộ giao thông truy vấn lịch sử sự cố, thống kê điểm nóng ùn tắc bằng ngôn ngữ tự nhiên kết hợp trích xuất bằng chứng hình ảnh/video.

---

## 🏗️ 3. Kiến trúc mục tiêu

```text
+-----------------------------------------------------------------------------------+
|                           1. TẦNG THỊ GIÁC (CV ENGINE)                            |
|  [Video/RTSP Stream] ---> [YOLOv11 + ByteTrack] ---> [Homography Speed & Density] |
|                                                               |                   |
|                                                    (Anomaly Trigger Filter)       |
+---------------------------------------------------------------|-------------------+
                                                                | Keyframes + Metadata
                                                                v
+-----------------------------------------------------------------------------------+
|                    2. TẦNG SUY LUẬN ĐA TÁC TỬ (LANGGRAPH AGENT)                   |
|                                                                                   |
|   +-----------------------+       +-------------------------------------------+   |
|   | Node 1: Scene Analyst | ----> | Node 2: Traffic Law & Protocol Retriever  |   |
|   |   (VLM - Qwen2.5-VL)  |       |        (LangChain + Qdrant RAG)           |   |
|   +-----------------------+       +-------------------------------------------+   |
|                                                         |                         |
|                                                         v                         |
|   +-----------------------+  High Risk   +------------------------------------+   |
|   | Node 4: Report &      | <----------- | Node 3: Severity & Impact Router   |   |
|   |   Dispatch Generator  |              |        (Conditional Edge)          |   |
|   +-----------------------+              +------------------------------------+   |
|               |                                         | Low Risk                |
|               |                                         v                         |
|               |                          [Log to PostgreSQL & Ignore Alert]       |
+---------------|-------------------------------------------------------------------+
                | Real-time Alert & Incident Report
                v
+-----------------------------------------------------------------------------------+
|                    3. TẦNG GIAO TIẾP & TRỢ LÝ ĐIỀU HÀNH (API)                     |
|  [FastAPI Backend] <===> [WebSockets Dashboard] & [Interactive Traffic Copilot]   |
+-----------------------------------------------------------------------------------+
```

### Chi tiết các Thành phần Cốt lõi:

#### 🔹 Tầng 1: Traffic CV Engine (FastAPI + OpenCV/YOLOv11)
* **Detection & Tracking:** Phát hiện đa lớp phương tiện và gán ID duy nhất xuyên suốt khung hình (`ByteTrack` / `BoT-SORT`).
* **Homography Transformation:** Chuyển đổi tọa độ pixel từ góc nhìn camera sang hệ tọa độ mặt phẳng đường 2D để tính toán chính xác vận tốc thực ($km/h$) và khoảng cách giữa các xe.
* **Anomaly Trigger (Bộ lọc Kích hoạt Sự kiện):** Chỉ đóng gói dữ liệu gửi sang tầng Agent khi thỏa mãn một trong các điều kiện toán học:
  * *Va chạm tiềm ẩn:* Hai bounding box giao nhau đột ngột kèm gia tốc giảm đột biến về $0$.
  * *Vật cản tĩnh:* Phương tiện dừng đỗ bất thường giữa làn đường lưu thông quá $15\text{ giây}$.
  * *Ùn tắc cục bộ:* Mật độ phương tiện vượt ngưỡng $D_{max}$ đồng thời vận tốc trung bình toàn khung hình giảm dưới $V_{min}$.

#### 🔹 Tầng 2: Agentic Reasoning Workflow (LangGraph & LangChain)
Xây dựng đồ thị trạng thái `StateGraph` với các Node chuyên biệt:
* **Node 1 - Incident Scene Analyst (VLM):** Phân tích chuỗi 5–10 keyframes (trước, trong và sau sự cố) để mô tả bản chất hiện trường (va chạm giao thông, xe hỏng máy, ngập nước, hay có xe ưu tiên bị cản trở).
* **Node 2 - Traffic Law & Protocol Retriever (RAG):** Truy vấn cơ sở dữ liệu vector chứa Nghị định xử phạt vi phạm hành chính giao thông đường bộ và quy trình điều phối sự cố để xác định lỗi vi phạm (nếu có) và phương án ứng phó.
* **Node 3 - Severity & Impact Router (Conditional Edge):** Phân loại mức độ nghiêm trọng:
  * *Cấp 1 (Nhẹ):* Xe dừng tạm thời không gây cản trở $\rightarrow$ Ghi log vào database.
  * *Cấp 2 (Trung bình):* Ùn tắc cục bộ $\rightarrow$ Đề xuất điều chỉnh chu kỳ đèn tín hiệu giao thông.
  * *Cấp 3 (Nghiêm trọng):* Tai nạn giao thông / Cản trở xe cứu thương $\rightarrow$ Kích hoạt cảnh báo khẩn cấp.
* **Node 4 - Incident Report & Dispatch Generator:** Tổng hợp biên bản sự cố tự động kèm ảnh bằng chứng, tọa độ giao lộ, biển số xe (qua OCR) và khuyến nghị phân luồng.

#### 🔹 Tầng 3: Interactive Traffic Copilot
* Cung cấp giao diện hội thoại qua REST API / WebSockets.
* Sử dụng **Text-to-SQL** và **Vector Search** để trả lời các truy vấn phân tích dữ liệu lịch sử (ví dụ: *"Thống kê các điểm ùn tắc do xe dừng sai quy định tại ngã tư X trong tuần qua"*).

---

## 🛠️ 4. Công nghệ hiện tại và dự kiến

| Phân hệ | Công nghệ / Thư viện | Mục đích sử dụng |
| :--- | :--- | :--- |
| **Computer Vision** | `YOLOv11`, `ByteTrack`, `OpenCV`, `Supervision` | Phát hiện phương tiện, theo dõi quỹ đạo, tính toán vận tốc & mật độ. |
| **OCR (Mở rộng)** | `PaddleOCR` | Nhận diện biển số xe từ vùng ảnh phương tiện liên quan đến sự cố. |
| **Agent Framework** | `LangGraph`, `LangChain` | Điều phối luồng suy luận đa bước, rẽ nhánh điều kiện và quản lý bộ nhớ. |
| **LLM & VLM** | `Qwen2.5-VL` (Local) / `Gemini (cấu hình qua GEMINI_MODEL)` | Đọc hiểu diễn biến chuỗi khung hình sự cố và sinh báo cáo tự động. |
| **Vector & Relational DB** | `Qdrant`, `PostgreSQL` (`PostGIS`) | Lưu trữ vector luật giao thông (RAG) và dữ liệu không gian sự cố. |
| **Backend & Queue** | `FastAPI`, `WebSockets`, `Redis` | Xây dựng API bất đồng bộ, hàng đợi xử lý sự kiện và đẩy cảnh báo real-time. |
| **Deployment** | `Docker`, `Docker Compose` | Đóng gói toàn bộ dịch vụ để dễ dàng triển khai và kiểm thử. |

---

## 📂 5. Cấu trúc Thư mục Dự án (Project Structure)

```text
agentic-traffic-system/
├── app/
│   ├── api/                    # FastAPI routers (stream, incident, copilot)
│   ├── core/                   # Cấu hình hệ thống, biến môi trường, logging
│   ├── cv_engine/              # Module Thị giác máy tính
│   │   ├── detector.py         # YOLOv11 inference & ByteTrack
│   │   ├── homography.py       # Biến đổi tọa độ 2D & ước lượng vận tốc
│   │   └── trigger.py          # Logic phát hiện bất thường & cắt keyframes
│   ├── agents/                 # Module LangGraph & LangChain
│   │   ├── state.py            # Định nghĩa AgentState
│   │   ├── nodes.py            # Các node: VLM Analyst, RAG Retriever, Reporter
│   │   ├── providers.py        # Gemini, Qwen, mô hình giả lập
│   │   ├── scene.py            # Kiểm tra dữ liệu hiện trường
│   │   └── graph.py            # Xây dựng và biên dịch StateGraph
│   ├── db/                     # SQLAlchemy và Qdrant
│   └── schemas/                # Pydantic models cho Request/Response
├── data/
│   ├── videos/                 # Video mẫu kiểm thử (giao lộ, sự cố)
│   └── knowledge_base/         # Tài liệu Luật Giao thông Đường bộ (PDF/Markdown)
├── notebooks/                  # Jupyter Notebooks thử nghiệm Homography & Fine-tune YOLO
├── scripts/                    # Pipeline và hiệu chỉnh camera
├── configs/cameras/            # Cấu hình homography
├── tests/                      # Kiểm thử ngoại tuyến
├── requirements.txt            # Danh sách thư viện Python
└── README.md                   # Tài liệu tổng quan dự án
```

---

## 📊 6. Kế hoạch dữ liệu và đánh giá

### Bộ dữ liệu dự kiến mở rộng ngoài VN2V-Weather
1. **Dữ liệu Huấn luyện & Kiểm thử CV:** Kết hợp tập dữ liệu mở **UA-DETRAC**, **VisDrone** và tập dữ liệu video giao thông thực tế tại Việt Nam (tập trung vào giao thông hỗn hợp xe máy - ô tô).
2. **Dữ liệu Tri thức (RAG Knowledge Base):** Luật Trật tự, an toàn giao thông đường bộ và các Nghị định quy định xử phạt vi phạm hành chính trong lĩnh vực giao thông đường bộ.

### Tiêu chí Đánh giá Hệ thống:
* **Hiệu năng Thị giác Máy tính:** Độ chính xác nhận diện ($mAP@50$), độ mượt theo dõi quỹ đạo ($MOTA$, $IDF1$), sai số ước lượng vận tốc ($MAE$) và tốc độ xử lý khung hình ($FPS$).
* **Chất lượng Suy luận của Agent:** Tỷ lệ giảm cảnh báo giả (*False Positive Reduction Rate*), độ chính xác trích xuất nguyên nhân sự cố và độ trung thực của trích dẫn luật (*Faithfulness & Answer Relevancy* đánh giá qua framework `RAGAS`).
* **Hiệu năng Hệ thống:** Độ trễ từ lúc phát sinh sự cố trên video đến khi xuất hiện cảnh báo trên giao diện (*End-to-End Latency*).

---

## 🚀 7. Lộ trình Triển khai (Implementation Roadmap)

* [ ] **Giai đoạn 1 (Tuần 1 - 3): Xây dựng CV Engine.** Fine-tune YOLOv11 cho phương tiện giao thông, tích hợp ByteTrack, hiệu chỉnh ma trận Homography và hoàn thiện bộ lọc `Anomaly Trigger`.
* [ ] **Giai đoạn 2 (Tuần 4 - 6): Xây dựng Kho tri thức & LangGraph Agent.** Chuẩn hóa dữ liệu luật giao thông vào Qdrant, thiết kế `StateGraph` với VLM phân tích hình ảnh và kiểm thử luồng rẽ nhánh mức độ rủi ro.
* [ ] **Giai đoạn 3 (Tuần 7 - 9): Tích hợp Backend FastAPI & Copilot.** Xây dựng kiến trúc bất đồng bộ kết nối CV Engine với LangGraph qua Redis, tích hợp WebSockets đẩy cảnh báo và API hỏi đáp dữ liệu lịch sử.
* [ ] **Giai đoạn 4 (Tuần 10 - 12): Đánh giá, Tối ưu & Viết Báo cáo.** Đo lường các chỉ số kỹ thuật (FPS, Latency, RAGAS score), đóng gói Docker và hoàn thiện luận văn.
