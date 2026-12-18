"""Pipeline train lại: ablation (chọn kiến trúc) -> tune (chọn hyperparameter) -> final (train + đo TEST + log model).

    python train.py ablation --config configs/ablation.yaml     # ghi artifacts/best_arch.yaml
    python train.py tune     --config configs/tuning.yaml       # ghi artifacts/best_hparams.yaml
    python train.py final    --config configs/final.yaml        # đo TEST, log model lên MLflow
    python train.py all                                         # chạy cả ba theo thứ tự (config mặc định)
    mlflow ui --backend-store-uri sqlite:///mlflow.db           # xem kết quả

Chọn kiến trúc / hyperparameter chỉ dựa trên VALID. TEST chỉ được đo ở stage final.
"""
import argparse

import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import pandas as pd
import torch

from src.config import ARCH_KEYS, ROOT, hp_of, load_config, save_yaml
from src.confusion import confusion_figure
from src.data import class_names, load_split
from src.benchmark import benchmark_model
from src.evaluate import evaluate, macro_f1
from src.model import build_model
from src.tracking import log_environment, setup as setup_mlflow
from src.trainer import fit

DEFAULT_CONFIGS = {"ablation": "configs/ablation.yaml", "tune": "configs/tuning.yaml", "final": "configs/final.yaml"}


def pm(s, scale=1.0, nd=2):
    """'trung bình ± độ lệch chuẩn' (std mẫu, cần >= 2 seed)."""
    return f"{s.mean() * scale:.{nd}f} ± {s.std() * scale:.{nd}f}" if len(s) > 1 else f"{s.mean() * scale:.{nd}f}"


def best_of(items, key, direction):
    return (min if direction == "minimize" else max)(items, key=key)


def run_one(name, hp, seed, data, num_classes, device, stage, on_epoch=None, after=None):
    """Một child run MLflow = một lần train. `after(res)` chạy trong run (final: đo test, log model)."""
    with mlflow.start_run(run_name=f"{name}_s{seed}", nested=True,
                          tags={"stage": stage, "experiment": name, "seed": str(seed)}):
        print(f"[{stage} | {name} | seed {seed}] {hp}", flush=True)
        mlflow.log_params({**hp, "seed": seed})

        def cb(epoch, m):
            mlflow.log_metrics(m, step=epoch)
            return on_epoch(epoch, m) if on_epoch else False

        res = fit(hp, seed, data, num_classes, device, cb)
        mlflow.log_metrics({"best_val_loss": res["val_loss"], "best_val_top1": res["val_top1"],
                            "best_val_top3": res["val_top3"], "best_epoch": res["best_epoch"],
                            "epochs_run": res["epochs_run"], "n_params": res["params"], "seconds": res["seconds"]})
        res["seed"] = seed
        if after:
            after(res)
        return res


def load_train_valid(cfg, device):
    x_tr, y_tr = load_split(cfg["data"], "train", device)
    x_va, y_va = load_split(cfg["data"], "valid", device)
    return (x_tr, y_tr, x_va, y_va), len(class_names(cfg["data"]))


def stage_ablation(cfg, device):
    sel = cfg["selection"]
    data, nc = load_train_valid(cfg, device)
    rows = []
    with mlflow.start_run(run_name="ablation"):
        mlflow.log_dict(cfg, "config_resolved.yaml")  # đã gộp base + inherit + overrides, tự chứa đủ
        log_environment(device)
        for name, over in cfg["experiments"].items():
            hp = {**hp_of(cfg), **(over or {})}
            for seed in cfg["seeds"]:
                res = run_one(name, hp, seed, data, nc, device, "ablation")
                rows.append({"name": name, "seed": seed, **{k: res[k] for k in ("val_loss", "val_top1", "val_top3", "best_epoch")}})
        df = pd.DataFrame(rows)
        g = df.groupby("name", sort=False)
        table = pd.DataFrame({"seeds": g.size(), "val_loss": g["val_loss"].apply(pm, nd=4),
                              "val_top1 %": g["val_top1"].apply(pm, scale=100),
                              "val_top3 %": g["val_top3"].apply(pm, scale=100), "best_epoch": g["best_epoch"].apply(pm, nd=1)})
        print("\n" + table.to_string())

        means = g[sel["metric"]].mean()
        winner = best_of(means.index, means.get, sel["direction"])
        print(f"\nThắng (trung bình {sel['metric']} trên VALID, {sel['direction']}): {winner}")
        arch = {k: {**hp_of(cfg), **(cfg["experiments"][winner] or {})}[k] for k in ARCH_KEYS}
        save_yaml(f"{cfg['artifacts_dir']}/best_arch.yaml", arch)
        mlflow.log_dict(table.reset_index().to_dict("records"), "ablation_summary.json")
        mlflow.set_tags({"winner": winner})
        mlflow.log_params({f"best_{k}": v for k, v in arch.items()})


def stage_tune(cfg, device):
    tun, ver, space = cfg["tuning"], cfg["verification"], cfg["search_space"]
    assert tun["method"] == "optuna" and tun["sampler"] == "tpe" and tun["pruner"] == "median"
    data, nc = load_train_valid(cfg, device)
    seed = cfg["seeds"][0]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction=tun["direction"], sampler=optuna.samplers.TPESampler(seed=tun["seed"]),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))

    def objective(trial):
        params = {k: trial.suggest_categorical(k, v) for k, v in space.items()}
        res = run_one(f"trial{trial.number}", {**hp_of(cfg), **params}, seed, data, nc, device, "tune",
                      on_epoch=lambda e, m: (trial.report(m[tun["metric"]], e), trial.should_prune())[1])
        if res["stopped_by_callback"]:
            mlflow.set_tag("pruned", "true")
            raise optuna.TrialPruned()
        return res[tun["metric"]]

    with mlflow.start_run(run_name="tune"):
        mlflow.log_dict(cfg, "config_resolved.yaml")  # đã gộp base + inherit + overrides, tự chứa đủ
        log_environment(device)
        study.optimize(objective, n_trials=tun["n_trials"])
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        top, seen = [], set()
        for t in sorted(done, key=lambda t: t.value, reverse=tun["direction"] == "maximize"):
            if tuple(t.params.items()) not in seen:  # TPE có thể lấy trùng cấu hình
                seen.add(tuple(t.params.items()))
                top.append(t)
        top = top[:ver["top_k"]]

        cands = []
        for t in top:
            vals = [run_one(f"verify_trial{t.number}", {**hp_of(cfg), **t.params}, s, data, nc, device, "verify")[tun["metric"]]
                    for s in ver["seeds"]]
            cands.append({"trial": t.number, "params": t.params, "single_seed": t.value, "mean": float(np.mean(vals)),
                          "std": float(np.std(vals, ddof=1))})
            print(f"verify trial {t.number}: {tun['metric']} {cands[-1]['mean']:.4f} ± {cands[-1]['std']:.4f} {t.params}")
        win = best_of(cands, lambda c: c["mean"], tun["direction"])
        print(f"\nThắng: trial {win['trial']} {win['params']}")
        save_yaml(f"{cfg['artifacts_dir']}/best_hparams.yaml", win["params"])
        mlflow.log_dict(cands, "verification.json")
        mlflow.log_params({f"best_{k}": v for k, v in win["params"].items()})
        mlflow.log_metrics({f"verified_{tun['metric']}": win["mean"], "n_complete": len(done),
                            "n_pruned": len(study.trials) - len(done)})


def stage_final(cfg, device):
    hp, ckpt_dir = hp_of(cfg), ROOT / cfg["checkpoints_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data, nc = load_train_valid(cfg, device)
    classes = class_names(cfg["data"])
    x_te, y_te = load_split(cfg["data"], "test", device)  # TEST: chỉ đo một lần sau khi train xong
    tests = []

    def after(res):
        model = build_model(hp, nc).to(device)
        model.load_state_dict(res["state"])
        r = evaluate(model, x_te, y_te)
        r["macro_f1"] = macro_f1(r["labels"], r["preds"], nc)
        tests.append(r)
        mlflow.log_metrics({"test_loss": r["loss"], "test_top1": r["top1"], "test_top3": r["top3"],
                            "test_macro_f1": r["macro_f1"]})
        mlflow.log_figure(confusion_figure(r["labels"], r["preds"], classes, "test"), "confusion_test.png")
        ckpt = ckpt_dir / f"final_s{res['seed']}.pth"
        torch.save(res["state"], ckpt)
        mlflow.log_artifact(str(ckpt), "checkpoint")
        size_mb = ckpt.stat().st_size / 2**20
        mlflow.log_metric("model_size_mb", size_mb)
        mlflow.log_dict({"classes": classes, "input_shape": [1, 28, 28], "data": cfg["data"], "hp": hp}, "model_meta.json")
        # pickle thay vì pt2 mặc định: pt2 cố định batch=1 và không load được trên máy có GPU; code_paths đóng gói src/
        mlflow.pytorch.log_model(model.cpu(), name="model", input_example=np.zeros((1, 1, 28, 28), dtype=np.float32),
                                 serialization_format="pickle", code_paths=[str(ROOT / "src")])
        lat = benchmark_model(model)  # CPU, batch 1; model đã ở CPU sau log_model
        mlflow.log_metrics(lat)
        mlflow.log_param("latency_threads", torch.get_num_threads())
        print(f"  TEST top1 {r['top1']:.2%} | top3 {r['top3']:.2%} | macro F1 {r['macro_f1']:.2%} | "
              f"{size_mb:.2f} MB | P95 {lat['p95_latency_ms']:.2f} ms")

    with mlflow.start_run(run_name="final"):
        mlflow.log_dict(cfg, "config_resolved.yaml")  # đã gộp base + inherit + overrides, tự chứa đủ
        log_environment(device)
        mlflow.log_params({f"final_{k}": v for k, v in hp.items()})
        for seed in cfg["seeds"]:
            run_one("final", hp, seed, data, nc, device, "final", after=after)
        t1, t3, f1 = (pd.Series([r[k] for r in tests]) for k in ("top1", "top3", "macro_f1"))
        mlflow.log_metrics({"test_top1_mean": t1.mean(), "test_top3_mean": t3.mean(), "test_macro_f1_mean": f1.mean()})
        if len(t1) > 1:
            mlflow.log_metrics({"test_top1_std": t1.std(), "test_top3_std": t3.std(), "test_macro_f1_std": f1.std()})
        print(f"\nTEST final ({len(t1)} seed): top1 {pm(t1, 100)} % | top3 {pm(t3, 100)} % | macro F1 {pm(f1, 100)} %")


STAGES = {"ablation": stage_ablation, "tune": stage_tune, "final": stage_final}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--config", help="mặc định: configs/{ablation,tuning,final}.yaml theo stage")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.stage == "all" and args.config:
        ap.error("--config chỉ dùng cho từng stage riêng lẻ")

    for stage in (STAGES if args.stage == "all" else [args.stage]):
        path = args.config or DEFAULT_CONFIGS[stage]
        cfg = load_config(path)
        setup_mlflow(cfg)
        STAGES[stage](cfg, args.device)


if __name__ == "__main__":
    main()
