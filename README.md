# ✏️ Quick Draw — Hand-drawn Sketch Recognition

Project học tập về Deep Learning và Machine Learning Engineering, sử dụng CNN để nhận diện 25 loại hình vẽ tay từ bộ dữ liệu Google Quick, Draw!

Hỗ trợ vẽ bằng chuột, cảm ứng hoặc ngón trỏ thông qua webcam, với kết quả dự đoán theo thời gian thực.

🌐 **Live Demo:** https://chuonglab.dpdns.org/

https://github.com/user-attachments/assets/bb487b03-299e-4a49-992e-37b99271e786

## Learning Objectives

- **Data Preprocessing:** Xử lý dữ liệu nét vẽ, chuẩn hóa và chuyển đổi thành ảnh 28×28.
- **CNN Architecture:** Xây dựng mô hình CNN bằng PyTorch.
- **Ablation Study:** Đánh giá ảnh hưởng của Batch Normalization, Dropout và độ sâu kiến trúc.
- **Hyperparameter Tuning:** Tìm kiếm và lựa chọn bộ siêu tham số phù hợp.
- **Model Evaluation:** Đánh giá mô hình trên nhiều random seed, accuracy, confusion matrix và latency.
- **Experiment Tracking & Model Management:** Theo dõi thí nghiệm và quản lý phiên bản mô hình bằng MLflow.
- **Model Serving & Deployment:** Xây dựng API, containerization và triển khai trên VPS.

## Workflow

```text
Data Preprocessing
        ↓
   Baseline CNN
        ↓
  Ablation Study
        ↓
Hyperparameter Tuning
        ↓
  Final Training
        ↓
 Model Evaluation
        ↓
  Model Registry
        ↓
    Deployment
```

## Results

| Metric | Result |
|---|---:|
| Top-1 Accuracy | **95.47% ± 0.04%** |
| Top-3 Accuracy | 98.55% |
| Model Size | 2.7 MB |
| Inference Latency | ~1 ms |
| API Latency | ~10 ms |

- Kết quả Top-1 được tổng hợp từ 3 random seed.
- Lựa chọn kiến trúc và siêu tham số trên validation set.
- Độ trễ được đo trên localhost.

## Supported Classes

| | | | | |
|---|---|---|---|---|
| 🍎 Apple | 🏀 Basketball | 📖 Book | 🎀 Bowtie | 🦋 Butterfly |
| 🕯️ Candle | ☁️ Cloud | ☕ Cup | 🚪 Door | ✉️ Envelope |
| 👓 Eyeglasses | 🐟 Fish | 🌸 Flower | 🎸 Guitar | 🔨 Hammer |
| 🎩 Hat | 🍦 Ice cream | 🍃 Leaf | ⚡ Lightning | 👖 Pants |
| ✂️ Scissors | ⭐ Star | ☀️ Sun | 👕 T-shirt | 🌳 Tree |

## Tech Stack

| Component | Technology |
|---|---|
| Deep Learning | PyTorch |
| Experiment Tracking | MLflow |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Hand Tracking | MediaPipe |
| Deployment | Docker, VPS |

## Quick Start

Repository đã bao gồm pretrained model, không cần tải dữ liệu hoặc huấn luyện lại.

```bash
git clone https://github.com/NgNguyenChuong/CNN_Quickdraw.git
cd CNN_Quickdraw
docker compose up --build -d
```

Truy cập http://localhost:8765

## References

- [Google Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) — Training dataset.
- [QuickDraw — Việt Nguyễn](https://github.com/vietnh1009/QuickDraw) — Project inspiration.
