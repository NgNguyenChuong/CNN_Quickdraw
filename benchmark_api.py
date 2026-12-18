"""Đo độ trễ của API đang chạy (khác src/benchmark.py chỉ đo riêng model).

    uvicorn api.main:app --port 8765          # terminal 1
    python benchmark_api.py --url http://127.0.0.1:8765    # terminal 2

Với mỗi endpoint: gửi tuần tự `--n` request, bỏ `--warmup` request đầu (lần đầu luôn chậm hơn: nạp cache, JIT...),
rồi báo p50 / p95 / p99. Hai con số:
  round-trip = client đo từ lúc gửi đến lúc nhận đủ phản hồi (gồm HTTP, JSON, tiền xử lý, model)
  server     = `processing_ms` do API trả về (chỉ tiền xử lý + model)
Hiệu hai số này ~ chi phí mạng + framework.
"""
import argparse
import io
import time

import httpx
import numpy as np
from PIL import Image, ImageDraw

STAR = [[(50, 10), (60, 40), (90, 40), (65, 60), (75, 90), (50, 70), (25, 90), (35, 60), (10, 40), (40, 40), (50, 10)]]


def star_png():
    im = Image.new("RGB", (300, 300), "white")
    ImageDraw.Draw(im).line([(150 + (x - 50) * 3, 30 + (y - 10) * 3) for x, y in STAR[0]], fill="black", width=10)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def bench(name, send, n, warmup):
    rtt, server = [], []
    for i in range(warmup + n):
        t0 = time.perf_counter()
        r = send()
        dt = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        if i >= warmup:
            rtt.append(dt)
            server.append(r.json()["processing_ms"])
    pct = lambda a: " | ".join(f"p{q} {np.percentile(a, q):6.2f}" for q in (50, 95, 99))
    print(f"{name:<14} round-trip ms: {pct(rtt)}\n{'':<14} server     ms: {pct(server)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    a = ap.parse_args()

    png = star_png()
    with httpx.Client(base_url=a.url, timeout=10) as c:  # Client giữ kết nối mở (keep-alive) như trình duyệt
        info = c.get("/model/info").json()
        print(f"{a.url} | model {info['name']} v{info['version']} | {a.n} request sau {a.warmup} warm-up\n")
        bench("/predict", lambda: c.post("/predict", json={"strokes": STAR}), a.n, a.warmup)
        bench("/predict/image", lambda: c.post("/predict/image", files={"file": ("s.png", png, "image/png")}), a.n, a.warmup)


if __name__ == "__main__":
    main()
