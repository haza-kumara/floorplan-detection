"""Evaluation metrics and batch evaluation pipeline for U-Net semantic segmentation."""

from .evaluate import (
    analyze_failures,
    evaluate_dataloader,
    evaluate_directory,
    evaluate_pairs,
    plot_confusion_matrix,
    plot_threshold_sweep,
    sweep_thresholds,
)
from .metrics import (
    aggregate_metrics,
    calculate_metrics,
    compute_confusion_matrix,
)

__all__ = [
    "aggregate_metrics",
    "analyze_failures",
    "calculate_metrics",
    "compute_confusion_matrix",
    "evaluate_dataloader",
    "evaluate_directory",
    "evaluate_pairs",
    "plot_confusion_matrix",
    "plot_threshold_sweep",
    "sweep_thresholds",
]
