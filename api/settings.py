"""Cấu hình của API. Giá trị mặc định ở đây; muốn đổi thì tạo file .env (hoặc biến môi trường), ví dụ:
    MODEL_DIR=/app/artifacts/model         # thư mục model (do export_model.py tạo)
    DEVICE=cpu
"""
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.config import ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    model_dir: str = str(ROOT / "artifacts" / "model")     # model được phục vụ (xuất từ Registry bằng export_model.py)
    device: str = "cpu"
    max_upload_bytes: int = 2 * 1024 * 1024                # giới hạn ảnh upload: 2 MB
    min_draw_size: int = 20                                # hình vẽ nhỏ hơn số pixel này thì từ chối
    top_k: int = 3


settings = Settings()
