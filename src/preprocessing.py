"""Biến dữ liệu người dùng (nét vẽ hoặc ảnh) thành tensor [1, 1, 28, 28] giống hệt lúc train.

Lúc train, model chỉ thấy ảnh do `rasterize()` (src/data.py) tạo ra:
nét TRẮNG trên nền ĐEN, hình được căn giữa, giữ tỉ lệ, lề 2 px.
Nếu lúc phục vụ mà đưa ảnh khác kiểu vào thì model đoán sai dù bản thân nó tốt
(gọi là "training-serving skew"). Vì vậy mọi đường vào đều phải đi qua `rasterize()` hoặc làm tương đương.
"""
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from src.data import rasterize

SIZE, MARGIN = 28, 2


def _to_tensor(img_uint8):
    """ảnh xám 28x28 uint8 -> tensor float [1, 1, 28, 28] trong [0, 1] (đúng định dạng model nhận)."""
    return torch.from_numpy(img_uint8.copy()).float().div_(255)[None, None]


# ---------- Đường 1: nhận NÉT VẼ (khuyến nghị: canvas và camera đều dùng đường này) ----------

def strokes_to_stroke3(strokes):
    """[[(x, y), ...], ...] -> mảng stroke-3 (dx, dy, pen), dữ liệu gốc của Quick Draw.
    dx, dy là độ dời so với điểm trước; pen = 1 ở điểm cuối mỗi nét (nhấc bút)."""
    strokes = [s for s in strokes if len(s)]
    pts = np.concatenate([np.asarray(s, dtype=np.float32) for s in strokes])
    out = np.zeros((len(pts), 3), dtype=np.float32)
    out[:, :2] = np.diff(pts, axis=0, prepend=pts[:1])
    out[np.cumsum([len(s) for s in strokes]) - 1, 2] = 1
    return out


def strokes_to_tensor(strokes, min_size=20):
    """Nét vẽ (toạ độ pixel bất kỳ) -> tensor. `min_size`: cạnh lớn nhất của hộp bao quanh tối thiểu."""
    strokes = [s for s in strokes if len(s)]
    if not strokes:
        raise ValueError("Chưa có nét vẽ nào")
    pts = np.concatenate([np.asarray(s, dtype=np.float32) for s in strokes])
    if np.ptp(pts, axis=0).max() < min_size:
        raise ValueError(f"Hình vẽ quá nhỏ (cần ít nhất {min_size}px)")
    return _to_tensor(rasterize(strokes_to_stroke3(strokes)))


# ---------- Đường 2: nhận ẢNH (PNG/JPEG, nền sáng, nét tối) ----------

def image_to_tensor(data, max_pixels=4_000_000, ink_threshold=32):
    """Ảnh nền sáng nét tối -> tensor. Không resize thẳng toàn ảnh (hình sẽ nhỏ, lệch, nét dày);
    mà đảo màu, cắt sát hình, đặt vào giữa khung vuông rồi mới thu nhỏ, giống `rasterize`."""
    with Image.open(BytesIO(data)) as im:
        if im.format not in ("PNG", "JPEG"):
            raise ValueError("Chỉ hỗ trợ PNG hoặc JPEG")
        if im.width * im.height > max_pixels:
            raise ValueError("Ảnh quá lớn")
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, "white")  # ảnh PNG trong suốt -> đặt lên nền trắng
        bg.alpha_composite(rgba)
        gray = 255 - np.asarray(bg.convert("L"), dtype=np.uint8)  # đảo: nét thành sáng, nền thành tối

    ys, xs = np.nonzero(gray > ink_threshold)
    if len(xs) == 0:
        raise ValueError("Ảnh trống: không thấy nét vẽ")
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    side = max(crop.shape)  # đặt vào khung vuông, căn giữa, giữ tỉ lệ
    square = np.zeros((side, side), dtype=np.uint8)
    y0, x0 = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    square[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop

    inner = SIZE - 2 * MARGIN  # hình chiếm 24px, chừa lề 2px mỗi bên như lúc train
    small = Image.fromarray(square).resize((inner, inner), Image.BOX)  # BOX: cùng cách thu nhỏ lúc train
    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)
    canvas[MARGIN:MARGIN + inner, MARGIN:MARGIN + inner] = np.asarray(small)
    return _to_tensor(canvas)
