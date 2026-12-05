"""Segmentation losses selected after mask semantics are known."""

import torch
from torch import nn
from torch.nn import functional as F


class BCEDiceLoss(nn.Module):
    """Binary BCE-with-logits plus soft Dice loss."""

    def __init__(self, smooth: float = 1.0, pos_weight: float | None = None) -> None:
        super().__init__()
        if pos_weight is not None and pos_weight <= 0:
            raise ValueError("pos_weight must be positive")
        self.smooth = smooth
        weight = None if pos_weight is None else torch.tensor([pos_weight], dtype=torch.float32)
        self.register_buffer("pos_weight", weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape != target.shape:
            raise ValueError("binary logits and target must have identical shapes")
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)
        probabilities = torch.sigmoid(logits)
        dimensions = tuple(range(1, logits.ndim))
        intersection = (probabilities * target).sum(dim=dimensions)
        total = probabilities.sum(dim=dimensions) + target.sum(dim=dimensions)
        dice_loss = 1 - ((2 * intersection + self.smooth) / (total + self.smooth)).mean()
        return bce + dice_loss


def build_criterion(task: str, pos_weight: float | None = None) -> nn.Module:
    """Create criterion for validated task type: binary or multiclass."""
    if task == "binary":
        return BCEDiceLoss(pos_weight=pos_weight)
    if task == "multiclass":
        return nn.CrossEntropyLoss()
    raise ValueError("task must be 'binary' or 'multiclass'")
