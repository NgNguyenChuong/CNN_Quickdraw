"""Vòng huấn luyện một lần chạy (một cấu hình, một seed) với early stopping theo val_loss."""
import copy
import time

import torch

from src.evaluate import evaluate
from src.model import build_model

OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}


def fit(hp, seed, data, num_classes, device, on_epoch=None):
    """data = (x_train, y_train, x_valid, y_valid) trên device.

    on_epoch(epoch, metrics) được gọi cuối mỗi epoch (log MLflow, pruning); trả về True để dừng sớm.
    Trả về dict kết quả của epoch có val_loss thấp nhất, kèm `state` (state_dict tốt nhất).
    """
    x_tr, y_tr, x_va, y_va = data
    torch.manual_seed(seed)  # quyết định cả khởi tạo trọng số lẫn thứ tự shuffle
    model = build_model(hp, num_classes).to(device)
    optimizer = OPTIMIZERS[hp["optimizer"]](model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss()
    bs, n = hp["batch_size"], len(y_tr)

    best, bad, t0 = {"val_loss": float("inf")}, 0, time.time()
    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        loss_sum = torch.zeros((), device=device)  # cộng dồn trên GPU, tránh .item() mỗi bước (ép đồng bộ)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            optimizer.zero_grad()
            loss = criterion(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(idx)
        r = evaluate(model, x_va, y_va)
        m = {"train_loss": loss_sum.item() / n, "val_loss": r["loss"], "val_top1": r["top1"], "val_top3": r["top3"]}
        print(f"  epoch {epoch:3d} | train {m['train_loss']:.4f} | val {m['val_loss']:.4f} | "
              f"top1 {m['val_top1']:.2%} | top3 {m['val_top3']:.2%}", flush=True)
        stop = on_epoch(epoch, m) if on_epoch else False

        if m["val_loss"] < best["val_loss"]:
            best = {**m, "best_epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
        if stop or bad >= hp["patience"]:
            break
    best.update(epochs_run=epoch, stopped_by_callback=bool(stop),
                params=sum(p.numel() for p in model.parameters()), seconds=time.time() - t0)
    return best
