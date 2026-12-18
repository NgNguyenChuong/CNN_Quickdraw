import time

from fastapi import APIRouter, HTTPException, Request, UploadFile
from PIL import UnidentifiedImageError

from api.schemas import Prediction, StrokesRequest
from api.settings import settings
from src.preprocessing import image_to_tensor, strokes_to_tensor

router = APIRouter()


def _predict(request, make_tensor):
    """Chạy: tiền xử lý -> model -> đóng gói kết quả. Lỗi do input người dùng -> 4xx, không phải 500."""
    predictor = request.app.state.predictor
    t0 = time.perf_counter()
    try:
        x = make_tensor()
    except UnidentifiedImageError:
        raise HTTPException(415, "Không đọc được ảnh (chỉ hỗ trợ PNG/JPEG)")
    except ValueError as e:
        raise HTTPException(400, str(e))
    top = predictor.predict(x, settings.top_k)
    return Prediction(prediction=top[0]["label"], confidence=top[0]["prob"], top_3=top,
                      model_version=predictor.info["version"],
                      processing_ms=round((time.perf_counter() - t0) * 1000, 2))


@router.post("/predict", response_model=Prediction)
def predict_strokes(body: StrokesRequest, request: Request):
    """Nhận NÉT VẼ (toạ độ). Đường chính: canvas và camera đều gửi vào đây."""
    return _predict(request, lambda: strokes_to_tensor(body.strokes, settings.min_draw_size))


@router.post("/predict/image", response_model=Prediction)
async def predict_image(file: UploadFile, request: Request):
    """Nhận ẢNH PNG/JPEG (nền sáng, nét tối). Tiện cho curl; kém chính xác hơn /predict."""
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"Ảnh vượt quá {settings.max_upload_bytes // 1024} KB")
    return _predict(request, lambda: image_to_tensor(data))


@router.get("/health")
def health():
    """Process còn sống không (không kiểm tra model)."""
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request):
    """Sẵn sàng nhận request chưa = model đã nạp xong."""
    if getattr(request.app.state, "predictor", None) is None:
        raise HTTPException(503, "Model chưa sẵn sàng")
    return {"status": "ready"}


@router.get("/model/info")
def model_info(request: Request):
    return request.app.state.predictor.info
