"""CNN phân loại ảnh 28x28: n_blocks x [Conv -> (BN) -> ReLU -> MaxPool] -> Linear -> ReLU -> Dropout -> Linear."""
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, num_classes=25, input_size=28, n_blocks=2, use_bn=False, dropout=0.0, hidden=256):
        super().__init__()
        layers, c_in = [], 1
        for i in range(n_blocks):
            c_out = 32 * 2**i
            layers.append(nn.Conv2d(c_in, c_out, 3, padding=1))
            if use_bn:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2, 2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)

        edge = input_size // 2**n_blocks
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in * edge * edge, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):  # x: [B, 1, 28, 28], float trong [0, 1]
        return self.classifier(self.features(x))


def build_model(hp, num_classes):
    return CNN(num_classes=num_classes, n_blocks=hp["n_blocks"], use_bn=hp["use_bn"],
               dropout=hp["dropout"], hidden=hp["hidden"])
