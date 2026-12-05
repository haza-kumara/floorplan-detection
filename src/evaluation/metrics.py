"""Semantic segmentation evaluation metrics (Binary & Multiclass).

Exposes the agreed cross-member interface (Section 6):
    `calculate_metrics(prediction, target)`

Metrics computed:
- Pixel Accuracy
- Precision
- Recall
- F1-Score
- Intersection over Union (IoU / mIoU)
- Dice Score
- Confusion Matrix (always returned for multiclass; TP/FP/TN/FN for binary)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _to_numpy_2d(arr: Any, name: str) -> np.ndarray:
    """Convert a PyTorch tensor or NumPy array mask into a 2D integer NumPy array."""
    if TORCH_AVAILABLE and isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr_np = np.asarray(arr)

    if arr_np.ndim == 4 and arr_np.shape[0] == 1:
        arr_np = arr_np[0]
    if arr_np.ndim == 3:
        if arr_np.shape[0] == 1:
            arr_np = arr_np[0]
        elif arr_np.shape[-1] == 1:
            arr_np = arr_np[:, :, 0]
        else:
            raise ValueError(
                f"{name} harus mask 2D integer (H, W), diterima shape {arr_np.shape}. "
                "Konversikan probabilitas/RGB mask ke class ID terlebih dahulu."
            )
    if arr_np.ndim != 2:
        raise ValueError(f"{name} harus berdimensi 2D (H, W), diterima shape {arr_np.shape}.")

    return arr_np.astype(np.int64)


def compute_confusion_matrix(
    prediction: np.ndarray,
    target: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute a fast ``(num_classes, num_classes)`` confusion matrix.

    Rows correspond to Ground Truth (target) classes and columns to Predicted classes.
    """
    pred_flat = prediction.ravel()
    target_flat = target.ravel()

    valid = (target_flat >= 0) & (target_flat < num_classes) & (pred_flat >= 0) & (pred_flat < num_classes)
    cm = np.bincount(
        num_classes * target_flat[valid] + pred_flat[valid],
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    return cm.astype(np.int64)


def calculate_metrics(
    prediction: Any,
    target: Any,
    num_classes: Optional[int] = None,
    class_names: Optional[Dict[int, str]] = None,
    eps: float = 1e-7,
) -> Dict[str, Any]:
    """Standard cross-member metric calculation interface (Section 6).

    Args:
        prediction: Predicted 2D mask (NumPy array or PyTorch tensor).
        target: Ground truth 2D mask (NumPy array or PyTorch tensor).
        num_classes: Number of classes. If None, inferred from max value in
            ``prediction`` and ``target`` (2 for binary ``{0, 1}``).
        class_names: Optional mapping ``{class_id: name}``.
        eps: Small constant for numerical stability.

    Returns:
        Dictionary containing:
        - ``task_type``: ``"binary"`` or ``"multiclass"``
        - ``pixel_accuracy``
        - ``precision``
        - ``recall``
        - ``f1_score``
        - ``iou`` (binary IoU or macro mIoU for multiclass)
        - ``dice`` (binary Dice or macro Dice for multiclass)
        - ``confusion_matrix`` (2D list of ints)
        - ``per_class`` (for multiclass) or ``counts`` (TP/FP/TN/FN for binary)
    """
    pred_np = _to_numpy_2d(prediction, "prediction")
    target_np = _to_numpy_2d(target, "target")

    if pred_np.shape != target_np.shape:
        raise ValueError(
            f"Dimensi prediction {pred_np.shape} tidak cocok dengan target {target_np.shape}."
        )

    max_val = int(max(pred_np.max(initial=0), target_np.max(initial=0)))
    inferred_classes = max(2, max_val + 1)
    n_classes = int(num_classes) if num_classes is not None else inferred_classes

    if n_classes <= 2:
        pred_bin = (pred_np > 0).astype(np.int64)
        target_bin = (target_np > 0).astype(np.int64)

        tp = int(np.sum((pred_bin == 1) & (target_bin == 1)))
        fp = int(np.sum((pred_bin == 1) & (target_bin == 0)))
        fn = int(np.sum((pred_bin == 0) & (target_bin == 1)))
        tn = int(np.sum((pred_bin == 0) & (target_bin == 0)))
        total = tp + fp + fn + tn

        pixel_accuracy = (tp + tn) / (total + eps)
        precision = tp / (tp + fp + eps) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        recall = tp / (tp + fn + eps) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
        f1_score = (2.0 * precision * recall) / (precision + recall + eps) if (precision + recall) > 0 else 0.0
        iou = tp / (tp + fp + fn + eps) if (tp + fp + fn) > 0 else 1.0
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps) if (2 * tp + fp + fn) > 0 else 1.0

        cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
        return {
            "task_type": "binary",
            "num_classes": 2,
            "pixel_accuracy": float(pixel_accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1_score),
            "iou": float(iou),
            "dice": float(dice),
            "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "confusion_matrix": cm.tolist(),
        }

    # Multiclass segmentation
    cm = compute_confusion_matrix(pred_np, target_np, num_classes=n_classes)
    total = int(cm.sum())
    pixel_accuracy = float(np.trace(cm) / (total + eps))

    per_class: Dict[str, Dict[str, float]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    ious: List[float] = []
    dices: List[float] = []

    for cid in range(n_classes):
        tp = int(cm[cid, cid])
        fp = int(cm[:, cid].sum() - tp)
        fn = int(cm[cid, :].sum() - tp)
        support = tp + fn

        prec = tp / (tp + fp + eps) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn + eps) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec + eps) if (prec + rec) > 0 else 0.0
        iou = tp / (tp + fp + fn + eps) if (tp + fp + fn) > 0 else 0.0
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps) if (2 * tp + fp + fn) > 0 else 0.0

        label = class_names.get(cid, f"class_{cid}") if class_names else f"class_{cid}"
        per_class[label] = {
            "class_id": cid,
            "support_pixels": support,
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "iou": float(iou),
            "dice": float(dice),
        }

        # Include classes present in ground truth or prediction in macro averages
        if (tp + fp + fn) > 0:
            precisions.append(float(prec))
            recalls.append(float(rec))
            f1s.append(float(f1))
            ious.append(float(iou))
            dices.append(float(dice))

    return {
        "task_type": "multiclass",
        "num_classes": n_classes,
        "pixel_accuracy": float(pixel_accuracy),
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "f1_score": float(np.mean(f1s)) if f1s else 0.0,
        "iou": float(np.mean(ious)) if ious else 0.0,
        "dice": float(np.mean(dices)) if dices else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def aggregate_metrics(sample_metrics: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-sample metric dictionaries into dataset-level averages."""
    if not sample_metrics:
        return {
            "num_samples": 0,
            "pixel_accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "iou": 0.0,
            "dice": 0.0,
        }

    scalar_keys = ["pixel_accuracy", "precision", "recall", "f1_score", "iou", "dice"]
    summary: Dict[str, Any] = {
        "num_samples": len(sample_metrics),
        "task_type": sample_metrics[0].get("task_type", "binary"),
        "num_classes": sample_metrics[0].get("num_classes", 2),
    }

    for key in scalar_keys:
        values = [float(m[key]) for m in sample_metrics]
        summary[key] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))

    # Sum confusion matrices across all samples if shapes match
    cms = [np.asarray(m["confusion_matrix"], dtype=np.int64) for m in sample_metrics if "confusion_matrix" in m]
    if cms and all(cm.shape == cms[0].shape for cm in cms):
        total_cm = np.sum(cms, axis=0)
        summary["confusion_matrix"] = total_cm.tolist()

    return summary
