"""Dữ liệu Quick Draw (sketch-rnn, stroke-3): đọc .npz -> rasterize 28x28 -> cache .npy.

    python -m src.data        # tạo cache theo configs/base.yaml (train.py cũng tự gọi nếu cache chưa có)
Split lấy đúng split gốc của file (train / valid / test), không tự chia lại.
"""
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.config import ROOT, load_config

SPLITS = ("train", "valid", "test")


def list_classes(data_dir):
    """Tên lớp + đường dẫn file (bỏ *.full.npz là bản apple có train lớn hơn)."""
    files = sorted(f for f in glob.glob(f"{data_dir}/sketchrnn_*.npz") if not f.endswith(".full.npz"))
    names = [os.path.basename(f).removeprefix("sketchrnn_").removesuffix(".npz") for f in files]
    return names, files


def to_strokes(s):
    """stroke-3 (dx, dy, pen) -> list các nét, mỗi nét là mảng (k, 2) toạ độ tuyệt đối."""
    xy = np.cumsum(s[:, :2], axis=0)
    ends = np.flatnonzero(s[:, 2] == 1)
    return np.split(xy, ends[:-1] + 1) if len(ends) else [xy]


def rasterize(s, size=28, margin=2, line_width=6, ss=4):
    """Vẽ sketch ra ảnh xám size x size (uint8, nét sáng = 255), căn giữa, giữ tỉ lệ.
    Vẽ ở độ phân giải ss lần rồi thu nhỏ bằng BOX để nét được khử răng cưa như bitmap gốc."""
    strokes = to_strokes(s.astype(np.float32))
    allp = np.concatenate(strokes)
    lo, hi = allp.min(0), allp.max(0)
    big = size * ss
    scale = (big - 2 * margin * ss) / max(float((hi - lo).max()), 1e-6)
    off = (big - (hi - lo) * scale) / 2
    im = Image.new("L", (big, big), 0)
    draw = ImageDraw.Draw(im)
    for st in strokes:
        p = [tuple(q) for q in ((st - lo) * scale + off).tolist()]
        if len(p) == 1:  # nét chỉ có 1 điểm (chấm)
            x, y = p[0]
            r = line_width / 2
            draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
        else:
            draw.line(p, fill=255, width=line_width, joint="curve")
    return np.asarray(im.resize((size, size), Image.BOX))


def _build_one(args):
    """Worker: một lớp -> ảnh cho cả 3 split."""
    label, path, n_train, seed = args
    d = np.load(path, allow_pickle=True, encoding="latin1")
    out = {}
    for sp in SPLITS:
        arr = d[sp]
        if sp == "train" and n_train < len(arr):
            idx = np.random.default_rng(seed + label).choice(len(arr), n_train, replace=False)
            arr = arr[np.sort(idx)]
        out[sp] = np.stack([rasterize(s) for s in arr])
    return label, out


def build_cache(data_cfg):
    data_dir, cache_dir = ROOT / data_cfg["dir"], ROOT / data_cfg["cache_dir"]
    names, files = list_classes(data_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, f, data_cfg["n_train_per_class"], data_cfg["seed"]) for i, f in enumerate(files)]
    with Pool(min(os.cpu_count() or 1, len(jobs))) as pool:
        res = dict(pool.map(_build_one, jobs))
    for sp in SPLITS:
        x = np.concatenate([res[i][sp] for i in range(len(names))])
        y = np.concatenate([np.full(len(res[i][sp]), i, dtype=np.int64) for i in range(len(names))])
        np.save(cache_dir / f"{sp}_x.npy", x)
        np.save(cache_dir / f"{sp}_y.npy", y)
        print(f"{sp}: x{x.shape} {x.dtype}, y{y.shape}")
    json.dump({"classes": names, **data_cfg}, open(cache_dir / "meta.json", "w"), ensure_ascii=False)


def load_split(data_cfg, split, device):
    """-> (x float32 [N,1,28,28] trong [0,1], y int64 [N]) đặt sẵn trên device; tự tạo cache nếu chưa có."""
    cache_dir = ROOT / data_cfg["cache_dir"]
    if not (cache_dir / "meta.json").exists():
        build_cache(data_cfg)
    x = torch.from_numpy(np.load(cache_dir / f"{split}_x.npy")).to(device).float().div_(255).unsqueeze(1)
    y = torch.from_numpy(np.load(cache_dir / f"{split}_y.npy")).to(device)
    return x, y


def class_names(data_cfg):
    return list_classes(ROOT / data_cfg["dir"])[0]


if __name__ == "__main__":
    build_cache(load_config("configs/base.yaml")["data"])
