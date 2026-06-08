"""训练脚本 — landmarks MLP/CNN1d，支持 GPU"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from src.dataset import create_dataloaders
from src.landmarks import batch_extract_from_raw
from src.model import build_model
from src.utils import ensure_dir, get_device, load_config, project_root, resolve_path, set_seed


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练手势数字分类模型")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--extract", action="store_true", help="训练前从 raw 图像提取 landmarks")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--model", type=str, default=None, choices=["mlp", "cnn1d"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]

    root = project_root()
    set_seed(data_cfg.get("seed", 42))

    if args.extract:
        print("正在从原始图像提取 landmarks ...")
        ok, fail = batch_extract_from_raw(cfg=cfg)
        print(f"提取完成: 成功 {ok}, 失败 {fail}")

    landmarks_dir = resolve_path(data_cfg["landmarks_dir"])
    train_loader, val_loader, ds = create_dataloaders(
        landmarks_dir=landmarks_dir,
        batch_size=args.batch_size or train_cfg["batch_size"],
        val_ratio=data_cfg.get("val_ratio", 0.2),
        seed=data_cfg.get("seed", 42),
    )
    print(f"数据集样本数: {len(ds)} (train {len(train_loader.dataset)}, val {len(val_loader.dataset)})")

    device = get_device()
    print(f"设备: {device}")

    model_type = args.model or model_cfg.get("type", "mlp")
    model = build_model(
        model_type=model_type,
        hidden_dims=model_cfg.get("hidden_dims", [128, 64]),
        dropout=model_cfg.get("dropout", 0.3),
        num_classes=model_cfg.get("num_classes", 10),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=args.lr or train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )

    ckpt_dir = ensure_dir(resolve_path(train_cfg["checkpoint_dir"]))
    log_dir = ensure_dir(resolve_path(train_cfg["log_dir"]))
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"

    epochs = args.epochs or train_cfg["epochs"]
    patience = train_cfg.get("early_stop_patience", 10)
    best_val_acc = 0.0
    wait = 0
    history = []

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        history.append(
            {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc}
        )
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val loss={va_loss:.4f} acc={va_acc:.4f}"
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "model_type": model_type,
                "val_acc": va_acc,
                "config": cfg,
            },
            last_path,
        )

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            wait = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_type": model_type,
                    "val_acc": va_acc,
                    "config": cfg,
                },
                best_path,
            )
            print(f"  -> 保存最佳模型: {best_path} (val_acc={va_acc:.4f})")
        else:
            wait += 1
            if wait >= patience:
                print(f"早停于 epoch {epoch}")
                break

    log_file = log_dir / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"训练日志: {log_file}")
    print(f"最佳验证准确率: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
