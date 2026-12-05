"""Train validated U-Net segmentation baseline.

Run:
    .venv-py312/bin/python -m src.training.train --epochs 10 --image-size 128
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import ClassMapping, create_dataloaders
from src.models.unet import UNet
from src.training.config import TrainingConfig
from src.training.engine import fit
from src.training.losses import build_criterion


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_checkpoint_metadata(mapping: ClassMapping, image_size: int) -> dict[str, Any]:
    """Build inference metadata required by src.inference.predict.load_checkpoint."""
    return {
        "in_channels": 3,
        "num_classes": mapping.num_output_channels,
        "image_size": (image_size, image_size),
        "class_names": mapping.class_names,
        "color_map": mapping.color_map,
        "class_mapping": mapping.to_metadata(),
    }


def save_history_plot(history: dict[str, list[float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epochs, history["train_loss"], label="Train Loss")
    axis.plot(epochs, history["val_loss"], label="Validation Loss")
    axis.set(xlabel="Epoch", ylabel="Loss", title="U-Net Training History")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net floorplan segmentation.")
    parser.add_argument("--mode", choices=("binary_wall", "multiclass_3"), default="binary_wall")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--pos-weight", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_model.pth"))
    parser.add_argument("--history", type=Path, default=Path("results/training/training_history.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mapping = ClassMapping(mode=args.mode)
    task = "binary" if mapping.num_output_channels == 1 else "multiclass"
    config = TrainingConfig(
        task=task,
        num_classes=mapping.num_output_channels,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    if args.pos_weight <= 0:
        raise ValueError("pos_weight must be positive")

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = create_dataloaders(
        class_mapping=mapping,
        image_size=(config.image_size, config.image_size),
        batch_size=config.batch_size,
        num_workers=args.num_workers,
        seed=config.seed,
        pin_memory=device.type == "cuda",
    )
    model = UNet(in_channels=config.in_channels, num_classes=config.num_classes)
    criterion = build_criterion(task, pos_weight=args.pos_weight if task == "binary" else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    metadata = build_checkpoint_metadata(mapping, config.image_size)
    metadata.update({"config": vars(args), "pos_weight": args.pos_weight if task == "binary" else None})

    print(f"device={device.type} mode={args.mode} train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)}")
    history = fit(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=config.epochs,
        checkpoint_path=args.checkpoint,
        task=task,
        checkpoint_metadata=metadata,
    )
    save_history_plot(history, args.history)
    best = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    print(f"best_checkpoint={args.checkpoint} epoch={best['epoch']} val_loss={best['val_loss']:.6f}")
    print(f"history_plot={args.history}")


if __name__ == "__main__":
    main()
