"""Xuất model đã duyệt từ MLflow Registry thành thư mục tự chứa `artifacts/model/` để đóng gói vào Docker.

    python export_model.py                                  # model có alias `champion`
    python export_model.py --model-uri models:/quickdraw-cnn/1   # hoặc ghim một version

Sau bước này server KHÔNG cần MLflow nữa. Thư mục tạo ra gồm:
    model.pth              chỉ trọng số (state_dict), nạp bằng torch.load(weights_only=True) nên không chạy code lạ
    classes.json           tên 25 lớp theo đúng thứ tự đầu ra của model
    preprocessing.json     cách biến nét vẽ thành ảnh 28x28 (để đối chiếu với lúc train)
    model_manifest.json    version, run_id, metric, git commit, checksum... để biết image đang chứa model nào
"""
import argparse
import hashlib
import inspect
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import torch
from mlflow.tracking import MlflowClient

from src.config import ROOT
from src.data import rasterize
from src.model import build_model
from src.tracking import setup

METRICS = ("best_val_top1", "test_top1", "test_top3", "test_macro_f1", "p95_latency_ms", "model_size_mb")


def resolve(client, model_uri):
    """'models:/ten@alias' hoặc 'models:/ten/3' -> ModelVersion."""
    name, _, alias = model_uri.removeprefix("models:/").partition("@")
    if alias:
        return client.get_model_version_by_alias(name, alias)
    name, _, version = name.partition("/")
    return client.get_model_version(name, version)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-uri")
    ap.add_argument("--out", default="artifacts/model")
    args = ap.parse_args()

    cfg = setup()  # chdir về quick-draw/ và trỏ MLflow vào mlflow.db
    client = MlflowClient()
    mv = resolve(client, args.model_uri or f"models:/{cfg['registered_model']}@champion")
    run = client.get_run(mv.run_id)
    parent = client.get_run(run.data.tags["mlflow.parentRunId"])  # tag git/torch được ghi ở run cha `final`

    # ---- lấy trọng số + metadata từ run đã sinh ra version này
    ckpt_dir = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="checkpoint")
    ckpt = next(Path(ckpt_dir).glob("*.pth"))
    meta = json.load(open(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="model_meta.json")))
    classes, hp = meta["classes"], meta["hp"]

    # ---- kiểm tra: trọng số xuất ra phải cho kết quả GIỐNG HỆT model đã đăng ký
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    exported = build_model(hp, len(classes)).eval()
    exported.load_state_dict(state)
    registered = mlflow.pytorch.load_model(f"models:/{mv.name}/{mv.version}", map_location="cpu").eval()
    x = torch.rand(8, 1, 28, 28, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        diff = (exported(x) - registered(x)).abs().max().item()
    if diff > 1e-5:
        raise SystemExit(f"Trọng số xuất ra khác model đã đăng ký (sai lệch {diff:.2e}): dừng, không ghi file.")

    # ---- ghi thư mục xuất
    out = ROOT / args.out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy(ckpt, out / "model.pth")
    sha = hashlib.sha256((out / "model.pth").read_bytes()).hexdigest()

    json.dump(classes, open(out / "classes.json", "w"), ensure_ascii=False, indent=2)
    sig = inspect.signature(rasterize).parameters  # đọc thẳng giá trị mặc định của rasterize, tránh ghi tay rồi lệch
    json.dump({"input_shape": meta["input_shape"], "value_range": [0, 1], "ink": "white_on_black",
               "rasterize": {k: sig[k].default for k in ("size", "margin", "line_width", "ss")}},
              open(out / "preprocessing.json", "w"), indent=2)
    json.dump({"name": mv.name, "version": str(mv.version), "alias_resolved_from": args.model_uri or "champion",
               "run_id": mv.run_id, "seed": run.data.tags.get("seed"),
               "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "metrics": {k: round(run.data.metrics[k], 4) for k in METRICS if k in run.data.metrics},
               "hp": hp, "num_classes": len(classes), "model_sha256": sha,
               "git_commit": parent.data.tags.get("git_commit"), "git_dirty": parent.data.tags.get("git_dirty"),
               "trained_with_torch": parent.data.tags.get("torch"), "exported_with_torch": torch.__version__},
              open(out / "model_manifest.json", "w"), indent=2, ensure_ascii=False)

    print(f"Đã xuất {mv.name} v{mv.version} (run {mv.run_id[:8]}) -> {out}")
    print(f"  sai lệch so với model đã đăng ký: {diff:.2e} | sha256 {sha[:12]}... | "
          f"{(out / 'model.pth').stat().st_size / 2**20:.2f} MB")


if __name__ == "__main__":
    main()
