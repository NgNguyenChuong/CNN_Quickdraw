"""Đánh giá mô hình trên tensor (x, y) đã nằm sẵn trên device."""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, x, y, batch_size=2048):
    """Trả về dict: loss (trung bình/mẫu), top1, top3, và preds/labels (để vẽ confusion matrix)."""
    model.eval()
    loss_sum, top1, top3, preds = 0.0, 0, 0, []
    for i in range(0, len(y), batch_size):
        xb, yb = x[i:i + batch_size], y[i:i + batch_size]
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        t3 = logits.topk(3, dim=1).indices
        top1 += (t3[:, 0] == yb).sum().item()
        top3 += (t3 == yb[:, None]).any(dim=1).sum().item()
        preds.append(t3[:, 0].cpu())
    n = len(y)
    return {"loss": loss_sum / n, "top1": top1 / n, "top3": top3 / n,
            "preds": torch.cat(preds).numpy(), "labels": y.cpu().numpy()}


def macro_f1(labels, preds, num_classes):
    """F1 từng lớp = 2TP / (số dự đoán lớp đó + số mẫu thật của lớp đó), rồi lấy trung bình các lớp."""
    tp = np.bincount(labels[preds == labels], minlength=num_classes)
    pred_n = np.bincount(preds, minlength=num_classes)
    true_n = np.bincount(labels, minlength=num_classes)
    return float((2 * tp / np.maximum(pred_n + true_n, 1)).mean())
