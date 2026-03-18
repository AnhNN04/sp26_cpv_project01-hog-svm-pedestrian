
# BLUEPRINT THỰC THI DỰ ÁN OD-02: HOG + SVM & HARD NEGATIVE MINING

**(Phiên bản tối ưu cho INRIA Person Dataset)**

Tài liệu này là bản thiết kế kiến trúc phần mềm và lộ trình thực thi chi tiết cho dự án nhận diện người đi bộ, sử dụng bộ dữ liệu gốc INRIA.

## NHỮNG THAY ĐỔI CỐT LÕI SO VỚI PASCAL VOC

1.  **Không cần thuật toán IoU:** Thư mục `neg/` đảm bảo 100% không có người. Bất kỳ vùng ảnh nào cắt ra từ đây đều là Negative. Bất kỳ cảnh báo nào xuất hiện trên ảnh này đều là False Positive (Hard Negative).
    
2.  **Parsing Annotations:** File annotation là dạng text đặc thù của INRIA (hoặc YOLO format trong thư mục `labels/`). Ta cần một hàm đọc file text để lấy bounding box thay vì dùng thư viện XML.
    

## KIẾN TRÚC MÃ NGUỒN (CODE STRUCTURE)

-   `config.py`: Tham số cấu hình (Window size 64x128, đường dẫn Train/pos, Train/neg...).
    
-   `inria_parser.py`: (Mới) Đọc file `.txt` trong `annotations/` để trích xuất tọa độ `(Xmin, Ymin) - (Xmax, Ymax)`.
    
-   `dataset.py`: Logic crop ảnh Positive từ `pos/` và Random Crop ảnh Negative từ `neg/`.
    
-   `features.py`: Cài đặt `cv2.HOGDescriptor`.
    
-   `train.py`: Huấn luyện SVM và Hard Negative Mining.
    
-   `detector.py`: Sliding Window, Image Pyramid, NMS.
    
-   `evaluate.py`: Tính mAP, Precision, Recall trên tập `Test`.
    

## LỘ TRÌNH THỰC THI (6 GIAI ĐOẠN)

### GIAI ĐOẠN 1: Chuẩn bị Dữ liệu (Data Preparation)

_Mục tiêu: Đưa dữ liệu INRIA về chuẩn 64x128._

-   **Bước 1.1: Xử lý Positive Samples.**
    
    -   Đọc file `Train/pos.lst` để lấy danh sách ảnh.
        
    -   Với mỗi ảnh `crop_xxx.png` trong `Train/pos/`, mở file `crop_xxx.txt` tương ứng trong `Train/annotations/`.
        
    -   Dùng Regular Expression (Regex) hoặc chuỗi để tìm dòng `Bounding box for object ... (Xmin, Ymin) - (Xmax, Ymax)`.
        
    -   Cắt vùng ảnh theo tọa độ đó, resize về **64x128** và lưu vào thư mục `processed/positive`.
        
-   **Bước 1.2: Xử lý Negative Samples (Cực kỳ đơn giản).**
    
    -   Đọc danh sách ảnh từ `Train/neg.lst`.
        
    -   Duyệt từng ảnh trong `Train/neg/`.
        
    -   Cắt ngẫu nhiên `N` vùng ảnh có tỷ lệ 1:2 (ví dụ: 100x200, 300x600...) và tọa độ ngẫu nhiên.
        
    -   Resize về 64x128, lưu thẳng vào thư mục `processed/negative` (Không cần check IoU vì chắc chắn không dính người).
        

### GIAI ĐOẠN 2: Huấn luyện Baseline Model

_Mục tiêu: Mô hình HOG+SVM cơ sở._

-   **Bước 2.1:** Khởi tạo HOG Descriptor (winSize=64x128, block=16x16, cell=8x8).
    
-   **Bước 2.2:** Trích xuất đặc trưng cho toàn bộ ảnh trong `processed/positive` (Nhãn 1) và `processed/negative` (Nhãn 0).
    
-   **Bước 2.3:** Dùng `StandardScaler` chuẩn hóa dữ liệu. Huấn luyện `LinearSVC(C=1.0, class_weight='balanced')`. Lưu file `base_svm_model.pkl`.
    

### GIAI ĐOẠN 3: Hard Negative Mining (Được Đơn Giản Hóa)

_Mục tiêu: Quét ảnh nền để tìm lỗi của mô hình._

-   **Bước 3.1: Quét ảnh nền.**
    
    -   Load model `base_svm_model.pkl`.
        
    -   Áp dụng Sliding Window quét qua toàn bộ ảnh gốc trong thư mục **`Train/neg/`**.
        
-   **Bước 3.2: Khai phá.**
    
    -   Mỗi khi mô hình dự đoán `1` (Có người) -> Do ảnh đang quét là ảnh nền (`neg/`), nên cảnh báo này 100% là SAI.
        
    -   Lập tức lưu vùng ảnh đó lại làm Hard Negative. Không cần bất cứ phép tính IoU nào!
        
-   **Bước 3.3: Huấn luyện lại.**
    
    -   Gộp các mẫu Hard Negative (nhãn 0) vào tập huấn luyện ban đầu. Train lại và lưu `hnm_svm_model.pkl`.
        

### GIAI ĐOẠN 4: Pipeline Suy luận (Inference)

_(Giai đoạn này giữ nguyên logic như bản trước)_

-   Cài đặt Tháp ảnh (Image Pyramid) với scale_factor ~ 1.15.
    
-   Cài đặt Cửa sổ trượt (Sliding Window) step = 16px.
    
-   Cài đặt NMS (Non-Maximum Suppression) để gộp các khung màu xanh bị trùng lặp.
    

### GIAI ĐOẠN 5: Đánh giá Hiệu năng (Evaluation)

_Mục tiêu: Tính toán Precision, Recall trên tập Test của INRIA._

-   **Bước 5.1:** Lặp qua các ảnh trong `Test/pos/`. Chạy Detector, tính IoU với Ground Truth (từ `Test/annotations/`) để đếm **True Positives (TP)** và **False Negatives (FN)**.
    
-   **Bước 5.2:** Lặp qua các ảnh trong `Test/neg/`. Chạy Detector. Vì ảnh không có người, MỌI bounding box xuất hiện đều bị đếm là **False Positives (FP)**.
    
-   **Bước 5.3:** Tính toán chỉ số. Bạn sẽ thấy Precision và Recall ở tập INRIA này cao vượt trội so với PASCAL VOC (Thường F1-score > 85%).
    

### GIAI ĐOẠN 6: Viết Báo cáo

-   Cập nhật lại Báo cáo: Thay đổi phần Dataset thành INRIA Person Dataset.
    
-   Nhấn mạnh việc phương pháp HOG+SVM hoạt động cực kỳ hoàn hảo trên dữ liệu người đi bộ đứng thẳng (Pedestrian) của INRIA.
