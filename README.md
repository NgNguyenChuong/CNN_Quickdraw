# ✏️ Quick Draw: nhận diện hình vẽ tay

Vẽ một hình bằng chuột/cảm ứng trên canvas, hoặc bằng đầu ngón trỏ trước webcam. Ứng dụng đoán ngay bạn đang vẽ gì trong **25 vật thể**, kết quả cập nhật khi bạn còn đang vẽ.


🌐 **Dùng thử:** https://chuonglab.dpdns.org/ · 🎬 **Demo:** xem video bên dưới


https://github.com/user-attachments/assets/bb487b03-299e-4a49-992e-37b99271e786



| | |
|---|---|
| **Model** | CNN nhỏ (2.7 MB), huấn luyện trên dữ liệu Quick Draw của Google |
| **Độ chính xác** | Top-1 **95.47% ± 0.04** trên tập test (3 seed), Top-3 98.55% |
| **Tốc độ** | Suy luận ≈ 1 ms; cả request qua API ≈ 10 ms (đo trên localhost) |
| **Phục vụ** | FastAPI + giao diện web tĩnh, đóng gói bằng Docker |
| **Quản lý model** | MLflow (thí nghiệm, Registry), xuất model ra file có checksum |

**Mục lục:** [Chạy nhanh](#chạy-nhanh-chỉ-cần-docker) · [Không dùng Docker](#chạy-không-cần-docker) · [Sử dụng](#sử-dụng) · [API](#api) · [Cấu trúc](#cấu-trúc-thư-mục) · [Huấn luyện lại](#huấn-luyện-lại-từ-đầu) · [Lên production](#từ-model-đã-train-đến-production) · [Test](#test-và-benchmark) · [Lưu ý](#lưu-ý)

## Vẽ được những gì?

| | | | | |
|---|---|---|---|---|
| 🍎 apple | 🏀 basketball | 📖 book | 🎀 bowtie | 🦋 butterfly |
| 🕯️ candle | ☁️ cloud | ☕ cup | 🚪 door | ✉️ envelope |
| 👓 eyeglasses | 🐟 fish | 🌸 flower | 🎸 guitar | 🔨 hammer |
| 🎩 hat | 🍦 ice cream | 🍃 leaf | ⚡ lightning | 👖 pants |
| ✂️ scissors | ⭐ star | ☀️ sun | 👕 t-shirt | 🌳 tree |

Danh sách này cũng hiện ngay trên giao diện web; vật nào đang được đoán sẽ sáng lên.

## Chạy nhanh (chỉ cần Docker)

Repo đã kèm sẵn model đã huấn luyện (`artifacts/model/`), nên **không cần dữ liệu, GPU hay MLflow**.

```bash
git clone https://github.com/NgNguyenChuong/CNN_Quickdraw.git && cd CNN_Quickdraw
docker compose up --build -d      # lần đầu build khoảng 1-2 phút
docker compose ps                 # đợi chữ (healthy)
```

Mở <http://localhost:8765>.

| Việc | Lệnh |
|---|---|
| Tắt | `docker compose down` |
| Xem log | `docker compose logs -f api` |
| Đổi cổng | `API_PORT=9000 docker compose up -d` |
| Sau khi sửa code/giao diện | `docker compose up -d --build` (giao diện được copy vào image) |

Container chỉ mở cho `localhost`.

## Chạy không cần Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-serving.txt          # chỉ gồm thứ cần để phục vụ
uvicorn api.main:app --port 8765 --reload
```

Cách này đọc thẳng thư mục `web/`, sửa giao diện chỉ cần tải lại trang.

## Sử dụng

| Địa chỉ | Là gì |
|---|---|
| `/` | Vẽ trên canvas, kết quả cập nhật khi đang vẽ |
| `/camera.html` | Vẽ bằng ngón trỏ trước webcam (`SPACE` hoặc nút: bắt đầu → kết thúc → hình mới; `C` để xóa) |
| `/docs` | Tài liệu API (Swagger), thử trực tiếp |
| `/model/info` | Model đang chạy: version, metric, checksum |

Khi đang vẽ, giao diện hiện icon của hình nhận ra. Khi kết thúc vẽ và model khá chắc (từ 50%), có một tiếng "ting" nhỏ.

## API

```bash
# Gửi nét vẽ (khuyến nghị): danh sách nét, mỗi nét là danh sách điểm [x, y], toạ độ pixel bất kỳ
curl -X POST localhost:8765/predict -H 'content-type: application/json' \
  -d '{"strokes": [[[50,10],[60,40],[90,40],[65,60],[75,90],[50,70],[25,90],[35,60],[10,40],[40,40],[50,10]]]}'

# Gửi ảnh PNG/JPEG (nền sáng, nét tối; tối đa 2 MB). Kém chính xác hơn gửi nét.
curl -F "file=@star.png;type=image/png" localhost:8765/predict/image
```

Kết quả trả về:

| Trường | Ý nghĩa |
|---|---|
| `prediction` | Lớp được đoán |
| `confidence` | Xác suất của lớp đó (**không phải** accuracy của model) |
| `top_3` | Ba lớp có xác suất cao nhất |
| `model_version`, `processing_ms` | Phiên bản model và thời gian xử lý |

| Endpoint | Chức năng |
|---|---|
| `POST /predict` | Nhận nét vẽ (đường chính, cả canvas và camera đều dùng) |
| `POST /predict/image` | Nhận ảnh PNG/JPEG |
| `GET /health` | Process còn sống |
| `GET /ready` | Model đã nạp xong |
| `GET /model/info` | Thông tin model đang chạy |

Mã lỗi khi input sai: `400` hình trống hoặc quá nhỏ · `413` ảnh quá lớn · `415` không phải ảnh · `422` sai định dạng.

**Vì sao nên gửi nét thay vì ảnh?** Lúc huấn luyện, model chỉ thấy ảnh 28×28 do hàm `rasterize()` ([src/data.py](src/data.py)) tạo ra từ các nét: hình được căn giữa, giữ tỉ lệ, nét mảnh. Gửi nét thì server dùng đúng hàm đó, nên không có chênh lệch giữa lúc huấn luyện và lúc dùng. Gửi ảnh thì server chỉ cắt, căn giữa và thu nhỏ gần đúng như vậy.

## Cấu trúc thư mục

```
api/             FastAPI: main.py (khởi động, log), routes.py, schemas.py, settings.py
web/             Giao diện: index.html (canvas), camera.html (webcam + MediaPipe),
                 style.css, api.js (gọi API, hiển thị kết quả), session.js (gom nét từ camera)
src/             Dùng chung: data.py (rasterize), model.py (CNN), preprocessing.py,
                 inference/ (nạp model, dự đoán)
                 và phần huấn luyện: trainer.py, evaluate.py, benchmark.py, tracking.py...
configs/         Cấu hình các giai đoạn huấn luyện
artifacts/       best_arch.yaml, best_hparams.yaml (kết quả ablation/tuning) và model/ (model đã xuất)
train.py         Huấn luyện: ablation → tune → final
register_model.py, promote_model.py, export_model.py    Quản lý model (xem bên dưới)
benchmark_api.py Đo độ trễ API
tests/           Test Python (pytest) và test JavaScript (node)
Dockerfile, docker-compose.yml, requirements-serving.txt
```

## Huấn luyện lại từ đầu

Cần Python 3.10+, và nên có GPU (không bắt buộc).

```bash
pip install -r requirements.txt
```

**Dữ liệu.** Đặt vào `data/` các file `sketchrnn_<tên lớp>.npz` (định dạng sketch-rnn, stroke-3, có sẵn split train/valid/test), mỗi lớp một file (bộ 25 lớp ở trên; dùng bộ lớp khác thì số lớp của model đổi theo). Tên lớp lấy từ tên file, nên `sketchrnn_ice cream.npz` và `sketchrnn_t-shirt.npz` phải đúng như vậy. File `*.full.npz` bị bỏ qua. Dữ liệu gốc là bộ Quick Draw của Google ([googlecreativelab/quickdraw-dataset](https://github.com/googlecreativelab/quickdraw-dataset), mục sketch-rnn); thư mục `data/` không nằm trong git. Lần chạy đầu sẽ tự tạo cache ảnh 28×28 trong `cache/`.

**Chạy.** Chọn kiến trúc và hyperparameter rồi train và đo test (chỉ chọn theo tập valid, tập test chỉ đo ở bước cuối):

```bash
python train.py all               # hoặc từng bước: ablation, tune, final
mlflow ui --backend-store-uri sqlite:///mlflow.db     # xem các run tại http://127.0.0.1:5000
```

Kết quả ablation và tuning được ghi vào `artifacts/best_arch.yaml` và `best_hparams.yaml` (có commit sẵn). Mỗi lần train lưu một child run MLflow (metric, confusion matrix, checkpoint, model, độ trễ).

## Từ model đã train đến production

```
train.py  →  register_model.py  →  promote_model.py  →  export_model.py  →  docker compose up --build
huấn luyện   đăng ký vào Registry   gán alias champion    xuất ra file        đóng gói vào image
```

1. `python register_model.py`: chọn seed có `best_val_top1` cao nhất của lần `final` mới nhất (chọn theo valid, không theo test) và đăng ký thành version mới của `quickdraw-cnn`. Có `--run-id` để chỉ định run.
2. `python promote_model.py`: gán alias `champion` nếu đạt ngưỡng (test top-1 từ 95% và P95 latency của model dưới 5 ms; đổi bằng `--min-top1`, `--max-p95-ms`).
3. `python export_model.py`: chép model `champion` từ Registry ra `artifacts/model/` gồm `model.pth` (chỉ trọng số), `classes.json`, `preprocessing.json`, `model_manifest.json` (version, metric, git commit, checksum). Script kiểm tra trọng số xuất ra giống hệt model đã đăng ký.
4. Build lại image. Server chỉ đọc `artifacts/model/`, không phụ thuộc MLflow, và từ chối khởi động nếu `model.pth` không khớp checksum.

> **Trọng số nằm ở đâu?** `mlflow.db` chỉ chứa thông tin (run, metric, version, alias). File trọng số nằm trong `mlruns/` (và `checkpoints/`). Cả hai thư mục này cùng `mlflow.db` không nằm trong git, và `mlruns/` ghi đường dẫn tuyệt đối nên không chép sang máy khác dùng được. Vì vậy `artifacts/model/` mới là thứ chia sẻ.

## Test và benchmark

```bash
python -m pytest tests -v                # test tiền xử lý, API (model giả) và model thật
node --test tests/session.test.mjs       # test logic gom nét của camera
python benchmark_api.py --url http://127.0.0.1:8765     # độ trễ p50/p95/p99 của API đang chạy
```

## Lưu ý

- **Camera chỉ chạy ở `localhost` hoặc HTTPS** (quy định của trình duyệt). Trang camera tải MediaPipe từ CDN nên cần internet. Hình ảnh từ camera được xử lý ngay trong trình duyệt; server chỉ nhận toạ độ nét vẽ.
- Compose dùng `network_mode: bridge` vì máy phát triển có quá nhiều Docker network. Trên máy bình thường có thể bỏ dòng này.
- Model luôn chọn một trong 25 lớp, kể cả khi bạn vẽ nguệch ngoạc; hãy nhìn `confidence`.
- API không có xác thực. Đừng mở ra Internet mà không có lớp bảo vệ phía trước.

## Tham khảo

Ý tưởng dựa trên project của anh Việt Nguyễn, dùng cho mục đích học tập: <https://github.com/vietnh1009/QuickDraw>
