"""Chạy:  uvicorn api.main:app --reload --port 8000     (Swagger: http://localhost:8000/docs)"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from api.routes import router
from api.settings import settings
from src.inference.model_loader import load_model

log = logging.getLogger("uvicorn.error")
STATIC = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app):
    """Chạy một lần lúc server khởi động: nạp model rồi chạy thử, để lỗi lộ ra ngay thay vì ở request đầu tiên."""
    predictor = load_model(settings)
    n = len(predictor.classes)
    with torch.inference_mode():
        assert predictor.model(torch.zeros(1, 1, 28, 28, device=predictor.device)).shape == (1, n)
    app.state.predictor = predictor
    log.info("Đã nạp %s v%s (%d lớp)", predictor.info["name"], predictor.info["version"], n)
    yield


app = FastAPI(title="Quick Draw API", lifespan=lifespan)


@app.middleware("http")
async def access_log(request: Request, call_next):
    """Ghi mỗi request: id, method, path, status, thời gian. Không ghi nội dung (nét vẽ/ảnh)."""
    rid, t0 = uuid.uuid4().hex[:8], time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    log.info("%s %s %s -> %d (%.1f ms)", rid, request.method, request.url.path, response.status_code,
             (time.perf_counter() - t0) * 1000)
    return response


app.include_router(router)
if STATIC.exists():  # giao diện web (làm ở bước sau); đặt cuối để không che các route API
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="web")
