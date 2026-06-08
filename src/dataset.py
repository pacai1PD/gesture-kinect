"""Landmarks 数据集与 DataLoader"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.utils import project_root, set_seed


class LandmarkDataset(Dataset):
    """从 data/landmarks/{0-9}/*.npy 加载 63 维特征。"""

    def __init__(
        self,
        landmarks_dir: Path | None = None,
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        root = project_root()
        self.landmarks_dir = landmarks_dir or root / "data" / "landmarks"
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        for label in range(10):
            label_dir = self.landmarks_dir / str(label)
            if not label_dir.exists():
                continue
            for npy in sorted(label_dir.glob("*.npy")):
                self.samples.append((npy, label))

        if not self.samples:
            raise FileNotFoundError(
                f"未找到 landmarks 数据: {self.landmarks_dir}\n"
                "请先运行 capture.py 采集图像，再运行 landmarks.py 提取关键点。"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[idx]
        vec = np.load(path).astype(np.float32)
        if vec.shape == (21, 3):
            vec = vec.flatten()
        if self.transform:
            vec = self.transform(vec)
        x = torch.from_numpy(vec)
        y = torch.tensor(label, dtype=torch.long)
        return x, y


def train_val_split(
    dataset: Dataset,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[Subset, Subset]:
    set_seed(seed)
    n = len(dataset)
    indices = np.arange(n)
    np.random.shuffle(indices)
    n_val = max(1, int(n * val_ratio))
    val_idx = indices[:n_val].tolist()
    train_idx = indices[n_val:].tolist()
    if not train_idx:
        train_idx, val_idx = val_idx, train_idx
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def create_dataloaders(
    landmarks_dir: Path | None = None,
    batch_size: int = 32,
    val_ratio: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, LandmarkDataset]:
    ds = LandmarkDataset(landmarks_dir=landmarks_dir)
    train_ds, val_ds = train_val_split(ds, val_ratio=val_ratio, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, ds
