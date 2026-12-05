"""Validated settings for U-Net training."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    task: str
    num_classes: int
    in_channels: int = 3
    image_size: int = 256
    batch_size: int = 4
    epochs: int = 20
    learning_rate: float = 1e-3
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        if self.task not in {"binary", "multiclass"}:
            raise ValueError("task must be 'binary' or 'multiclass'")
        if self.in_channels < 1 or self.image_size < 1 or self.batch_size < 1 or self.epochs < 1:
            raise ValueError("channel count, image_size, batch_size, and epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 < self.train_fraction < 1 or not 0 < self.val_fraction < 1:
            raise ValueError("split fractions must be between 0 and 1")
        if self.train_fraction + self.val_fraction >= 1:
            raise ValueError("train_fraction plus val_fraction must be less than 1")
        if self.task == "binary" and self.num_classes != 1:
            raise ValueError("binary segmentation requires num_classes=1")
        if self.task == "multiclass" and self.num_classes < 2:
            raise ValueError("multiclass segmentation requires num_classes >= 2")
