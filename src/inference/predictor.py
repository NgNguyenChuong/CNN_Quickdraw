"""Predictor = model + tên lớp. Nhận tensor đã tiền xử lý, trả về top-k."""
import torch


class Predictor:
    def __init__(self, model, classes, info, device="cpu"):
        self.device = device
        self.model = model.to(device).eval()  # eval(): tắt dropout / BatchNorm dùng thống kê đã học
        self.classes = classes
        self.info = info  # dict metadata hiển thị ở /model/info

    @torch.inference_mode()  # không tính gradient: nhanh hơn, tốn ít bộ nhớ hơn
    def predict(self, x, k=3):
        probs = self.model(x.to(self.device)).softmax(dim=1)[0]  # logits -> xác suất, tổng = 1
        values, indices = probs.topk(k)
        return [{"label": self.classes[i], "prob": round(float(v), 4)} for v, i in zip(values, indices)]
