"""Nạp model từ thư mục artifact cục bộ (do export_model.py tạo). Không dùng MLflow."""
import hashlib
import json
from pathlib import Path

import torch

from src.inference.predictor import Predictor
from src.model import build_model


def load_model(settings):
    d = Path(settings.model_dir)
    if not (d / "model_manifest.json").exists():
        raise FileNotFoundError(f"Không thấy {d}/model_manifest.json: chạy `python export_model.py` trước.")
    manifest = json.load(open(d / "model_manifest.json"))
    classes = json.load(open(d / "classes.json"))

    # đảm bảo file trọng số đúng là file đã duyệt (không bị sửa / copy nhầm bản khác)
    sha = hashlib.sha256((d / "model.pth").read_bytes()).hexdigest()
    if sha != manifest["model_sha256"]:
        raise RuntimeError("model.pth không khớp checksum trong model_manifest.json")
    if len(classes) != manifest["num_classes"]:
        raise RuntimeError("classes.json không khớp số lớp trong manifest")

    model = build_model(manifest["hp"], len(classes))
    model.load_state_dict(torch.load(d / "model.pth", map_location=settings.device, weights_only=True))
    return Predictor(model, classes, {**manifest, "classes": classes}, settings.device)
