"""通用工具函数"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def project_root() -> Path:
    """返回项目根目录。"""
    return Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    root = project_root()
    cfg_path = Path(path) if path else root / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_path(rel: str | Path, root: Path | None = None) -> Path:
    root = root or project_root()
    p = Path(rel)
    return p if p.is_absolute() else root / p


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_samples(raw_dir: Path) -> dict[int, int]:
    counts: dict[int, int] = {}
    for label in range(10):
        d = raw_dir / str(label)
        if d.exists():
            counts[label] = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png")))
        else:
            counts[label] = 0
    return counts
