"""轻量 MLP / 1D-CNN 分类器（63 维 landmarks -> 10 类）"""

from __future__ import annotations

import torch
import torch.nn as nn


INPUT_DIM = 21 * 3  # 63
NUM_CLASSES = 10


class LandmarkMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dims: list[int] | None = None,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]
        layers: list[nn.Module] = []
        in_d = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_d, h), nn.ReLU(), nn.Dropout(dropout)])
            in_d = h
        layers.append(nn.Linear(in_d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.net(x)


class LandmarkCNN1d(nn.Module):
    """将 63 维视为 3 通道 x 21 长度的 1D 卷积。"""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 63) -> (B, 3, 21)
        if x.dim() == 2:
            x = x.view(x.size(0), 3, 21)
        x = self.conv(x)
        return self.fc(x)


def build_model(model_type: str = "mlp", **kwargs) -> nn.Module:
    model_type = model_type.lower()
    if model_type == "cnn1d":
        return LandmarkCNN1d(
            num_classes=kwargs.get("num_classes", NUM_CLASSES),
            dropout=kwargs.get("dropout", 0.3),
        )
    return LandmarkMLP(
        hidden_dims=kwargs.get("hidden_dims", [128, 64]),
        num_classes=kwargs.get("num_classes", NUM_CLASSES),
        dropout=kwargs.get("dropout", 0.3),
    )
