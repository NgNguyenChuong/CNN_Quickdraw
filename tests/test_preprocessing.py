"""Kiểm tra tiền xử lý: đây là chỗ dễ gây lệch giữa lúc train và lúc phục vụ nhất."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.config import ROOT
from src.data import rasterize, to_strokes
from src.preprocessing import image_to_tensor, strokes_to_tensor


def _test_sketches(n=30):
    d = np.load(ROOT / "data" / "sketchrnn_star.npz", allow_pickle=True, encoding="latin1")
    return d["test"][:n]


def test_strokes_cho_ra_dung_anh_luc_train():
    """Sketch gốc -> nét tuyệt đối (như canvas gửi lên) -> tensor phải GIỐNG ảnh rasterize lúc train."""
    for s in _test_sketches():
        strokes = to_strokes(s.astype(np.float32))
        got = strokes_to_tensor(strokes, min_size=0)[0, 0].numpy() * 255
        want = rasterize(s).astype(np.float32)
        assert np.abs(got - want).max() <= 1  # chỉ lệch do làm tròn số thực


def test_strokes_khong_phu_thuoc_vi_tri_va_kich_thuoc():
    """Vẽ nhỏ ở góc hay vẽ to giữa canvas thì model phải thấy cùng một ảnh."""
    s = to_strokes(_test_sketches(1)[0].astype(np.float32))
    a = strokes_to_tensor(s, min_size=0)
    b = strokes_to_tensor([np.asarray(x) * 5 + 300 for x in s], min_size=0)
    assert np.abs((a - b).numpy()).max() < 0.02


def test_hinh_dang_dung():
    t = strokes_to_tensor([[(0, 0), (100, 100)]])
    assert t.shape == (1, 1, 28, 28) and t.dtype.is_floating_point and 0 <= t.min() and t.max() <= 1


@pytest.mark.parametrize("strokes", [[], [[]], [[(0, 0), (3, 3)]]])
def test_strokes_loi(strokes):
    with pytest.raises(ValueError):
        strokes_to_tensor(strokes)


def _png(draw_fn, mode="RGB", bg="white"):
    im = Image.new(mode, (300, 200), bg)
    draw_fn(ImageDraw.Draw(im))
    buf = BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def test_anh_nen_trang_net_den_ra_nen_den_net_trang_o_giua():
    t = image_to_tensor(_png(lambda d: d.line([(20, 20), (280, 180)], fill="black", width=8)))[0, 0]
    assert t.shape == (28, 28)
    assert t[0, 0] == 0 and t.max() > 0.5            # góc là nền đen, có nét sáng
    ys, xs = np.nonzero(t.numpy() > 0.1)
    assert abs((xs.min() + xs.max()) / 2 - 13.5) <= 1.5 and abs((ys.min() + ys.max()) / 2 - 13.5) <= 1.5  # căn giữa


def test_anh_png_trong_suot_hoat_dong_nhu_nen_trang():
    t = image_to_tensor(_png(lambda d: d.line([(20, 20), (280, 180)], fill=(0, 0, 0, 255), width=8), "RGBA", (0, 0, 0, 0)))
    assert t.max() > 0.5 and t[0, 0, 0, 0] == 0


def test_anh_loi():
    with pytest.raises(ValueError):
        image_to_tensor(_png(lambda d: None))          # ảnh trắng trơn
    with pytest.raises(Exception):
        image_to_tensor(b"khong phai anh")
