
# DỰ ÁN COMPUTER VISION: PHÁT HIỆN NGƯỜI ĐI BỘ (PEDESTRIAN DETECTION)

**Phương pháp:** HOG + SVM + Tối ưu hóa bằng Hard Negative Mining.

**Bộ dữ liệu:** INRIA Person Dataset.

## 1. TỔNG QUAN DỰ ÁN (OVERVIEW)

Dự án này triển khai một hệ thống phát hiện vật thể (Object Detection) truyền thống từ con số 0. Hệ thống sử dụng đặc trưng **HOG (Histogram of Oriented Gradients)** để biểu diễn hình dáng con người và thuật toán **Linear SVM (Support Vector Machine)** để phân loại.

Điểm nổi bật của dự án là việc áp dụng thành công kỹ thuật **Hard Negative Mining** giúp tự động tìm kiếm các bối cảnh nền phức tạp gây nhầm lẫn (False Positives) để tái huấn luyện, qua đó tăng cường đáng kể tính chính xác của ranh giới phân lớp.

## 2. CẤU TRÚC DỰ ÁN (PROJECT STRUCTURE)

Dự án được tổ chức theo mô hình module hóa để dễ dàng bảo trì và phát triển:

```bash
sp26_cpv_proj2_0D_02_HOG_SVM/
│
├── inriadata/                  # (Cần tải về) Thư mục chứa bộ dữ liệu gốc INRIA
│   ├── Train/                  # Chứa ảnh pos/, neg/ và file annotations
│   ├── Test/                   # Chứa ảnh pos/, neg/ và file annotations
│   └── processed/              # (Tự động sinh ra) Nơi lưu ảnh đã crop 64x128
│
├── models/                     # (Tự động sinh ra) Nơi lưu file Weights của mô hình
│   ├── scaler.pkl              # File chuẩn hóa dữ liệu StandardScaler
│   ├── base_svm_model.pkl      # Mô hình SVM lần 1 (Baseline)
│   └── hnm_svm_model.pkl       # Mô hình SVM lần 2 (Sau Hard Negative Mining)
│
├── src/                        # THƯ MỤC CHỨA MÃ NGUỒN CHÍNH
│   ├── config.py               # File cấu hình trung tâm (đường dẫn, kích thước, tham số)
│   ├── inference.py            # Script chạy nhận diện trên 1 ảnh bất kỳ
│   ├── evaluate.py             # Script chạy đánh giá toàn bộ tập Test (tính F1, Precision)
│   │
│   ├── data/
│   │   └── dataset_builder.py  # Script đọc cấu trúc INRIA và cắt ảnh ra thư mục processed/
│   │
│   ├── features/
│   │   └── hog_extractor.py    # Class đóng gói thuật toán trích xuất HOG của OpenCV
│   │
│   ├── models/
│   │   ├── train_baseline.py       # Script trích xuất HOG và Train mô hình lần 1
│   │   ├── hard_negative_mining.py # Script tìm mẫu lỗi trên ảnh nền và Train mô hình lần 2
│   │   └── detector.py             # Class ghép nối Image Pyramid, Sliding Window và SVM
│   │
│   └── utils/
│       ├── inria_parser.py     # Hàm Regex đọc tọa độ bounding box từ file .txt của INRIA
│       ├── windowing.py        # Hàm tạo Sliding Window (Cửa sổ trượt)
│       └── nms.py              # Thuật toán Non-Maximum Suppression (Xóa khung trùng lặp)
│
├── requirements.txt            # Danh sách các thư viện Python cần thiết
└── README.md                   # File hướng dẫn này

```

## 3. CHUẨN BỊ DỮ LIỆU (DATASET SETUP)

Dự án yêu cầu bộ dữ liệu **INRIA Person Dataset**.

1.  Tải bộ dữ liệu gốc (`INRIAPerson.tar`, ~970MB) từ nguồn sau:
        
    -   Link dự phòng (Kaggle): [Train INRIA Dataset](https://www.kaggle.com/datasets/llkunhjy/train-inria "null")
        
2.  Giải nén và đổi tên thư mục giải nén thành `inriadata`.
    
3.  Đặt thư mục `inriadata` vào thư mục gốc của dự án `sp26_cpv_proj2_0D_02_HOG_SVM/` như cấu trúc ở phần 2.
    

## 4. CÀI ĐẶT MÔI TRƯỜNG (ENVIRONMENT SETUP)

Để tránh xung đột thư viện, bắt buộc phải chạy dự án trong Môi trường ảo (Virtual Environment). Cần có Python >= 3.8 được cài sẵn trên máy.

### Dành cho Windows:

1.  Mở Terminal (Command Prompt hoặc PowerShell) tại thư mục `sp26_cpv_proj2_0D_02_HOG_SVM`.
    
2.  Tạo môi trường ảo có tên `venv`:
    
    ```
    python -m venv venv
    
    ```
    
3.  Kích hoạt môi trường ảo:
    
    ```
    venv\Scripts\activate
    
    ```
    
    _(Nếu dùng PowerShell bị lỗi Execution Policy, hãy chạy lệnh `Set-ExecutionPolicy Unrestricted -Scope CurrentUser` trước)._
    
4.  Cài đặt các thư viện cần thiết:
    
    ```
    pip install -r requirements.txt
    
    ```
    

### Dành cho macOS / Linux:

1.  Mở Terminal tại thư mục `sp26_cpv_proj2_0D_02_HOG_SVM`.
    
2.  Tạo môi trường ảo có tên `venv`:
    
    ```
    python3 -m venv venv
    
    ```
    
3.  Kích hoạt môi trường ảo:
    
    ```
    source venv/bin/activate
    
    ```
    
4.  Cài đặt các thư viện cần thiết:
    
    ```
    pip install -r requirements.txt
    
    ```
    

## 5. HƯỚNG DẪN THỰC THI (EXECUTION PIPELINE)

Sau khi đã có dữ liệu và cài đặt xong thư viện, hãy chạy các script sau **theo đúng thứ tự** từ thư mục gốc của dự án. Đảm bảo Terminal luôn hiện chữ `(venv)` ở đầu dòng lệnh.

### BƯỚC 1: Tiền xử lý Dữ liệu

Lệnh này sẽ đọc các file tọa độ của INRIA, cắt các vùng chứa người (Positive) và cắt ngẫu nhiên các vùng thuần nền (Negative) resize về 64x128 pixels.

```
python src/data/dataset_builder.py

```

_Kết quả:_ Sẽ sinh ra hàng ngàn bức ảnh nhỏ trong `inriadata/processed/`.

### BƯỚC 2: Huấn luyện Mô hình Cơ sở (Baseline)

Lệnh này sẽ trích xuất đặc trưng HOG từ các ảnh ở Bước 1 và huấn luyện thuật toán Linear SVM.

```
python src/models/train_baseline.py

```

_Kết quả:_ Tạo ra file `base_svm_model.pkl` và `scaler.pkl` trong thư mục `models/`.

### BƯỚC 3: Hard Negative Mining (Quan trọng nhất)

Lệnh này lấy mô hình Baseline đi quét hàng ngàn bức ảnh nền thiên nhiên/đường phố. Mọi cảnh báo "Có người" xuất hiện ở đây đều bị bắt lại làm "Hard Negative". Sau đó gộp dữ liệu và Train lại SVM.

```
python src/models/hard_negative_mining.py

```

_Thời gian chạy:_ Khoảng 3-5 phút.

_Kết quả:_ Tạo ra mô hình mạnh mẽ nhất: `hnm_svm_model.pkl`.

### BƯỚC 4: Chạy Suy luận (Inference) trên 1 ảnh

Lệnh này load mô hình HNM, áp dụng Tháp ảnh và Cửa sổ trượt lên một bức ảnh ngẫu nhiên trong tập Test để tìm người, sau đó dùng NMS gộp khung hình.

```
python src/inference.py

```

_Kết quả:_ Sinh ra 2 ảnh `result_raw_boxes.jpg` (chưa gộp) và `result_final_nms.jpg` (đã gộp khung xanh) tại thư mục gốc để quan sát bằng mắt thường.

### BƯỚC 5: Đánh giá Hiệu năng Định lượng (Evaluation)

Lệnh này tự động quét qua toàn bộ 741 ảnh của tập Test (cả Pos và Neg), so sánh IoU với đáp án chuẩn để tính Precision, Recall, F1-Score. Đồng thời tự động trích xuất các ảnh bị dự đoán sai.

``` 
python src/evaluate.py

```

_Kết quả:_ In ra các Metrics, và xuất ảnh phân tích lỗi ra thư mục `inriadata/error_analysis/`.
