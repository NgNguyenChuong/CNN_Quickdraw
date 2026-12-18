"""Đăng ký model của stage final vào MLflow Model Registry.

    python register_model.py                  # chọn seed có best_val_top1 cao nhất của lần final mới nhất
    python register_model.py --run-id <id>    # đăng ký đúng child run này
"""
import argparse

import mlflow
from mlflow.tracking import MlflowClient

from src.tracking import setup


def pick_run(client, experiment_id, metric="best_val_top1"):
    parent = mlflow.search_runs([experiment_id], "tags.mlflow.runName = 'final' and attributes.status = 'FINISHED'",
                                order_by=["start_time DESC"], max_results=1, output_format="list")
    if not parent:
        raise SystemExit("Không có run 'final' nào đã FINISHED: chạy `python train.py final` trước.")
    children = mlflow.search_runs([experiment_id], f"tags.mlflow.parentRunId = '{parent[0].info.run_id}'",
                                  order_by=[f"metrics.{metric} DESC"], output_format="list")
    return children[0]  # chọn theo VALID, không theo TEST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", help="mặc định: child run final có best_val_top1 cao nhất")
    args = ap.parse_args()

    cfg = setup()
    client = MlflowClient()
    run = client.get_run(args.run_id) if args.run_id else pick_run(client, mlflow.get_experiment_by_name(cfg["experiment"]).experiment_id)
    name = cfg["registered_model"]

    mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", name)
    m = run.data.metrics
    tags = {"run_id": run.info.run_id, "seed": run.data.tags.get("seed"),
            **{k: f"{m[k]:.4f}" for k in ("best_val_top1", "test_top1", "p95_latency_ms") if k in m}}
    for k, v in tags.items():
        client.set_model_version_tag(name, mv.version, k, str(v))
    print(f"Đã đăng ký {name} v{mv.version} từ {run.info.run_name} ({run.info.run_id[:8]}): "
          f"val_top1 {m['best_val_top1']:.4f} | test_top1 {m['test_top1']:.4f}")
    print(f"Bước tiếp: python promote_model.py --version {mv.version}")


if __name__ == "__main__":
    main()
