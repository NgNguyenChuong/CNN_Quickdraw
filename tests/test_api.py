"""Test API. Phần lớn dùng DummyModel (nhanh, không cần MLflow); cuối file có 1 test với model thật."""
import shutil
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import api.main
from src.config import ROOT
from src.inference.model_loader import load_model
from src.inference.predictor import Predictor

CLASSES = ["a", "b", "c", "d"]
STAR = [[(50, 10), (60, 40), (90, 40), (65, 60), (75, 90), (50, 70), (25, 90), (35, 60), (10, 40), (40, 40), (50, 10)]]


class DummyModel(torch.nn.Module):
    """Model giả: luôn cho lớp 'c' cao nhất. Giúp test API mà không phụ thuộc model thật."""
    def forward(self, x):
        return torch.tensor([[0.0, 1.0, 5.0, 2.0]]).repeat(len(x), 1)


@pytest.fixture
def client(monkeypatch):
    # thay load_model thật bằng bản trả về Predictor giả -> TestClient khởi động tức thì
    monkeypatch.setattr(api.main, "load_model", lambda s: Predictor(DummyModel(), CLASSES, {"version": "9", "name": "dummy"}))
    with TestClient(api.main.app) as c:  # `with` để lifespan chạy
        yield c


def _png(color="black"):
    im = Image.new("RGB", (200, 200), "white")
    ImageDraw.Draw(im).line([(20, 20), (180, 180)], fill=color, width=8)
    buf = BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def test_health_ready_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200
    assert client.get("/model/info").json()["version"] == "9"


def test_predict_strokes(client):
    r = client.post("/predict", json={"strokes": STAR})
    body = r.json()
    assert r.status_code == 200 and body["prediction"] == "c" and body["model_version"] == "9"
    assert [g["label"] for g in body["top_3"]] == ["c", "d", "b"]
    assert 0 < body["confidence"] <= 1 and body["processing_ms"] >= 0


def test_predict_image(client):
    r = client.post("/predict/image", files={"file": ("x.png", _png(), "image/png")})
    assert r.status_code == 200 and r.json()["prediction"] == "c"


@pytest.mark.parametrize("payload, code", [
    ({"strokes": []}, 400),                    # chưa vẽ gì
    ({"strokes": [[(1, 1), (2, 2)]]}, 400),    # vẽ quá nhỏ
    ({"strokes": "abc"}, 422),                 # sai định dạng
    ({"strokes": [[(1, 1)]] * 201}, 422),      # quá nhiều nét
])
def test_predict_strokes_loi(client, payload, code):
    assert client.post("/predict", json=payload).status_code == code


def test_predict_image_loi(client):
    assert client.post("/predict/image", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 415
    big = b"\x89PNG" + b"0" * (2 * 1024 * 1024 + 10)
    assert client.post("/predict/image", files={"file": ("x.png", big, "image/png")}).status_code == 413
    blank = BytesIO()
    Image.new("RGB", (50, 50), "white").save(blank, "PNG")
    assert client.post("/predict/image", files={"file": ("x.png", blank.getvalue(), "image/png")}).status_code == 400


def test_request_id_header(client):
    assert len(client.get("/health").headers["x-request-id"]) == 8


def test_model_that_trong_artifacts_model():
    """Integration: dùng đúng model đã xuất trong artifacts/model. Bỏ qua nếu chưa chạy export_model.py."""
    if not (ROOT / "artifacts" / "model" / "model_manifest.json").exists():
        pytest.skip("Chưa có artifacts/model: chạy `python export_model.py`")
    with TestClient(api.main.app) as c:
        r = c.post("/predict", json={"strokes": STAR})
        info = c.get("/model/info").json()
    assert r.status_code == 200 and r.json()["prediction"] == "star"
    assert info["version"] and len(info["model_sha256"]) == 64 and len(info["classes"]) == 25


def test_loader_tu_choi_checksum_sai(tmp_path):
    """Sửa model.pth thì server phải từ chối khởi động thay vì phục vụ file lạ."""
    src_dir = ROOT / "artifacts" / "model"
    if not src_dir.exists():
        pytest.skip("Chưa có artifacts/model")
    shutil.copytree(src_dir, tmp_path / "m")
    with open(tmp_path / "m" / "model.pth", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="checksum"):
        load_model(SimpleNamespace(model_dir=str(tmp_path / "m"), device="cpu"))


def test_loader_bao_loi_khi_thieu_artifact(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_model"):
        load_model(SimpleNamespace(model_dir=str(tmp_path), device="cpu"))
