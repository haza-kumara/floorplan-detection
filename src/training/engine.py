"""Training and validation loops for segmentation."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _prepare_target(target: torch.Tensor, task: str) -> torch.Tensor:
    if task == "binary":
        if target.ndim == 3:
            target = target.unsqueeze(1)
        return target.float()
    if task == "multiclass":
        if target.ndim == 4 and target.shape[1] == 1:
            target = target[:, 0]
        return target.long()
    raise ValueError("task must be 'binary' or 'multiclass'")


def run_epoch(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    task: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Run one training epoch when optimizer exists, otherwise validation."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = _prepare_target(masks.to(device, non_blocking=True), task)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                loss.backward()
                optimizer.step()

        batch_size = images.shape[0]
        total_loss += loss.detach().item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("loader is empty")
    return total_loss / total_samples


def fit(
    model: nn.Module,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    checkpoint_path: str | Path,
    task: str = "binary",
    checkpoint_metadata: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Train model and save checkpoint with lowest validation loss."""
    if epochs < 1:
        raise ValueError("epochs must be positive")

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model.to(device)
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, task, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device, task)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = dict(checkpoint_metadata or {})
            checkpoint.update(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "task": task,
                }
            )
            torch.save(checkpoint, checkpoint_path)

    return history
