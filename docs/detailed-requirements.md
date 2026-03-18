
# PHÂN TÍCH CHI TIẾT YÊU CẦU DỰ ÁN OD-02

**Chủ đề:** HOG + SVM cho phát hiện người (Pedestrian Detection) & Tối ưu Hard Negative Mining.

## I. TỔNG QUAN DỰ ÁN

-   **Lĩnh vực:** Object Detection (Cụ thể: Phát hiện người đi bộ - Pedestrian Detection).
    
-   **Mục tiêu cốt lõi:** Xây dựng một mô hình phát hiện người đi bộ sử dụng phương pháp trích xuất đặc trưng HOG (Histogram of Oriented Gradients), kết hợp với bộ phân lớp SVM (Support Vector Machine) và kỹ thuật quét cửa sổ trượt (Sliding Window).
    
-   **Câu hỏi nghiên cứu (Phải trả lời được trong báo cáo):** Kỹ thuật _Hard Negative Mining_ (Khai phá mẫu âm tính khó) giúp cải thiện các chỉ số mAP/F1 của mô hình HOG+SVM trên bài toán nhận diện người như thế nào so với việc chỉ huấn luyện một lần duy nhất?
    

## II. DỮ LIỆU SỬ DỤNG (DATASET)

Bạn được yêu cầu sử dụng **INRIA Person Dataset**. Đây là bộ dữ liệu chuẩn mực nhất cho bài toán HOG+SVM thời kỳ đầu.

-   **Đặc điểm:** Bao gồm các ảnh có người (Positive) và các ảnh nền không chứa người (Negative).
    
-   **Link tải (Gốc):** `http://pascal.inrialpes.fr/data/human/`
    
-   **Link tải dự phòng (Kaggle):** `https://www.kaggle.com/search?q=INRIA+person+dataset`
    

## III. YÊU CẦU VỀ KỸ THUẬT & THUẬT TOÁN

Bạn chỉ được phép sử dụng các phương pháp truyền thống (Computer Vision & Machine Learning cơ bản), không dùng Deep Learning cho phần cốt lõi.

### 1. Phần Computer Vision (Sử dụng thư viện OpenCV)

-   **HOG Descriptor:** Sử dụng `cv::HOGDescriptor` để trích xuất đặc trưng từ các vùng ảnh (patch).
    
-   **Image Pyramid (Tháp ảnh):** Tạo ra các phiên bản thu nhỏ dần của ảnh gốc để có thể phát hiện người ở nhiều kích thước khác nhau.
    
-   **Sliding Window (Cửa sổ trượt):** Quét một cửa sổ có kích thước cố định qua toàn bộ các bức ảnh trong Image Pyramid để tìm kiếm đối tượng.
    
-   **NMS (Non-Maximum Suppression):** Thuật toán loại bỏ các bounding box bị trùng lặp, giữ lại box có độ tự tin (confidence score) cao nhất.
    
-   **ROI/Patch extraction:** Kỹ thuật cắt các vùng ảnh (Bounding box) từ ảnh gốc để đưa vào huấn luyện.
    

### 2. Phần Machine Learning (Sử dụng thư viện scikit-learn)

-   **Mô hình:** `LinearSVC` hoặc `SVC` (Support Vector Classifier). Ưu tiên LinearSVC cho bài toán HOG vì tốc độ nhanh và hiệu quả tốt với dữ liệu chiều cao.
    
-   **Tiền xử lý:** Sử dụng `StandardScaler` để chuẩn hóa (scale) các vector đặc trưng HOG trước khi đưa vào SVM.
    
-   **Tối ưu hóa:** Có thể dùng `Pipeline` và `GridSearchCV` để tìm ra bộ tham số tốt nhất (ví dụ: tham số `C` của SVM).
    

## IV. CÁC NHIỆM VỤ CỤ THỂ (PIPELINE THỰC HIỆN)

### PHẦN 1: Nhiệm vụ Bắt buộc (Must-have)

Đây là phần quyết định điểm số chính của bạn. Bạn phải xây dựng được quy trình sau:

1.  **Chuẩn bị dữ liệu (Lần 1):** Trích xuất đặc trưng HOG từ các ảnh Positive (có người) và crop ngẫu nhiên các vùng ảnh từ ảnh Negative (không có người) để làm dữ liệu huấn luyện ban đầu.
    
2.  **Huấn luyện (Lần 1):** Train mô hình Linear SVM với tập dữ liệu trên.
    
3.  **Thực hiện Hard Negative Mining (Quan trọng nhất):**
    
    -   Lấy mô hình vừa train ở Bước 2, đem đi quét (sliding window) trên toàn bộ tập ảnh Negative (ảnh nền, không có người).
        
    -   Bất kỳ vùng ảnh nào bị mô hình nhận diện nhầm là "Có người" -> Đây chính là **Hard Negatives** (Các mẫu âm tính nhưng đánh lừa được mô hình).
        
    -   Thu thập các "Hard Negatives" này lại.
        
4.  **Huấn luyện lại (Retrain):** Gộp các Hard Negatives vừa tìm được vào tập dữ liệu huấn luyện ban đầu, sau đó train lại mô hình SVM một lần nữa.
    
5.  **So sánh:** Đánh giá hiệu năng của mô hình trước và sau khi làm Hard Negative Mining.
    

### PHẦN 2: Nhiệm vụ Mở rộng / Điểm cộng (Optional)

Nếu nhóm có thời gian và năng lực, thực hiện thêm 1 trong 2 ý sau để lấy điểm tối đa:

-   So sánh mô hình của bạn tự build với mô hình _HOG + Linear SVM_ đã được pre-trained sẵn trong OpenCV (`HOGDescriptor_getDefaultPeopleDetector()`).
    
-   So sánh với một mô hình Deep Learning nhẹ (ví dụ: YOLO tiny) để lấy mốc (baseline) đối chiếu về cả tốc độ và độ chính xác.
    

## V. YÊU CẦU ĐÁNH GIÁ & BÁO CÁO (REPORT)

### 1. Các chỉ số (Metrics) bắt buộc phải báo cáo:

-   **Precision, Recall, F1-score.**
    
-   **FPS (Frames Per Second):** Tốc độ xử lý của mô hình (thời gian thực hay không).
    
-   Nên vẽ biểu đồ so sánh các chỉ số này giữa mô hình "Không có Hard Negative Mining" và "Có Hard Negative Mining".
    

### 2. Phân tích lỗi (Error Analysis):

Bạn phải phân tích được khi nào mô hình dự đoán sai (False Positives / False Negatives).

-   Mô hình hoạt động ra sao với người ở xa (kích thước nhỏ)?
    
-   Mô hình bị nhầm lẫn bởi những điều kiện nền nào (cột đèn, thân cây có hình dáng giống người...)?
    

### 3. Kết luận cần đạt được:

Đề xuất được cấu hình tối ưu nhất: Kích thước của block/cell HOG, bước nhảy (stride) của Sliding Window, và tham số `C` của SVM sao cho cân bằng được giữa độ chính xác và ràng buộc về thời gian thực (FPS).

### 4. Định dạng báo cáo:

-   Dạng Paper ngắn (Academic style).
    
-   Độ dài: 12 - 16 trang.
    
-   Trình bày 2 cột (ví dụ chuẩn IEEE).
    
-   Cấu trúc bắt buộc: Abstract -> Introduction -> Related Work -> Method -> Experiments -> Results & Discussion -> Conclusion.
    

_Ghi chú: Bài toán HOG+SVM khá nặng về tính toán. Nên chú ý viết code chia thành các module (hàm/class) rõ ràng: 1 module chuyên trích xuất đặc trưng, 1 module chuyên train, 1 module chuyên detect bằng sliding window. Save mô hình SVM lại sau khi train bằng `joblib` hoặc `pickle` để không phải train lại mỗi lần chạy thử test._
