"""Vẽ confusion matrix (chỉ phần nhầm lẫn, đường chéo ẩn) -> matplotlib Figure."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def confusion_figure(labels, preds, classes, title):
    K = len(classes)
    cm = np.zeros((K, K), dtype=np.int64)  # cm[thật, dự đoán]
    np.add.at(cm, (labels, preds), 1)
    rate = cm / cm.sum(1, keepdims=True)  # mỗi hàng cộng = 1
    acc = np.diag(rate)
    off = rate.copy()
    np.fill_diagonal(off, 0)

    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(off * 100, cmap="Reds", vmax=max(off.max() * 100, 1))
    ax.set_xticks(range(K), classes, rotation=90)
    ax.set_yticks(range(K), [f"{c} ({acc[i]:.0%})" for i, c in enumerate(classes)])
    for i in range(K):
        for j in range(K):
            if off[i, j] >= 0.02:
                ax.text(j, i, f"{off[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if off[i, j] > off.max() * 0.6 else "black")
    ax.set_xlabel("Lớp dự đoán")
    ax.set_ylabel("Lớp thật (recall)")
    ax.set_title(f"{title}: % mẫu bị nhầm (đường chéo ẩn; ô >= 2% có ghi số)")
    fig.colorbar(im, ax=ax, label="% mẫu của lớp thật")
    fig.tight_layout()
    return fig
