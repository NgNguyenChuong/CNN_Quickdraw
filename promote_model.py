"""Gán alias (mặc định `champion`) cho một version đã đăng ký, nếu qua ngưỡng accuracy và latency.

    python promote_model.py                       # version mới nhất
    python promote_model.py --version 2 --min-top1 0.95 --max-p95-ms 5
"""
import argparse

from mlflow.tracking import MlflowClient

from src.tracking import setup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", help="mặc định: version mới nhất")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--min-top1", type=float, default=0.95)
    ap.add_argument("--max-p95-ms", type=float, default=5.0)
    args = ap.parse_args()

    name = setup()["registered_model"]
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{name}'")
    if not versions:
        raise SystemExit(f"Chưa có version nào của {name}: chạy `python register_model.py` trước.")
    mv = client.get_model_version(name, args.version) if args.version else max(versions, key=lambda v: int(v.version))

    m = client.get_run(mv.run_id).data.metrics
    checks = {f"test_top1 {m['test_top1']:.4f} >= {args.min_top1}": m["test_top1"] >= args.min_top1,
              f"p95_latency_ms {m['p95_latency_ms']:.2f} <= {args.max_p95_ms}": m["p95_latency_ms"] <= args.max_p95_ms}
    for desc, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + desc)
    if not all(checks.values()):
        raise SystemExit(f"{name} v{mv.version} không đạt ngưỡng: không gán alias.")

    client.set_registered_model_alias(name, args.alias, mv.version)
    print(f"Đã gán alias '{args.alias}' -> {name} v{mv.version}. Load: models:/{name}@{args.alias}")
    print("Để server dùng model này: python export_model.py (rồi build lại image nếu chạy Docker)")


if __name__ == "__main__":
    main()
