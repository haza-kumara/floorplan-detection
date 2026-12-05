"""Batch evaluation, confusion matrix plotting, and failure analysis pipeline.

Integrates with:
- Anggota 1's PyTorch DataLoader (`evaluate_dataloader`)
- Directory pairs (`evaluate_directory`)
- In-memory pairs (`evaluate_pairs`)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.metrics import aggregate_metrics, calculate_metrics
from src.inference.predict import load_image, predict, visualize_prediction


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[Dict[int, str]] = None,
    normalize: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Confusion Matrix",
):
    """Plot and optionally save a confusion matrix heatmap."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    n_classes = cm_arr.shape[0]
    labels = [
        class_names.get(i, f"Class {i}") if class_names else f"Class {i}"
        for i in range(n_classes)
    ]

    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        display_cm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0)
    else:
        display_cm = cm_arr

    fig, ax = plt.subplots(figsize=(max(5, n_classes * 0.9 + 2), max(4.5, n_classes * 0.8 + 1.5)))
    im = ax.imshow(display_cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Ground Truth",
        xlabel="Predicted",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = display_cm.max() / 2.0 if display_cm.size > 0 else 0.5
    for i in range(n_classes):
        for j in range(n_classes):
            text_val = f"{display_cm[i, j]:.2f}" if normalize else f"{int(cm_arr[i, j])}"
            ax.text(
                j,
                i,
                text_val,
                ha="center",
                va="center",
                color="white" if display_cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def analyze_failures(
    per_sample_results: Sequence[Dict[str, Any]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Rank worst-performing samples by IoU and diagnose primary error pattern.

    Returns a list of up to ``top_k`` dictionaries sorted from lowest to highest IoU.
    """
    sorted_samples = sorted(per_sample_results, key=lambda r: float(r.get("iou", 0.0)))
    failures: List[Dict[str, Any]] = []

    for item in sorted_samples[:top_k]:
        prec = float(item.get("precision", 0.0))
        rec = float(item.get("recall", 0.0))
        iou = float(item.get("iou", 0.0))

        if prec + 0.15 < rec:
            diagnosis = "Over-segmentation (banyak False Positive / prediksi terlalu melebar)"
        elif rec + 0.15 < prec:
            diagnosis = "Under-segmentation (banyak False Negative / elemen struktural terlewat)"
        elif iou < 0.3:
            diagnosis = "Kegagalan parah (misalignment, noise tinggi, atau kelas tidak terdeteksi)"
        else:
            diagnosis = "Error batas/detail halus (boundary mismatch)"

        failures.append(
            {
                "sample_id": item.get("sample_id", "unknown"),
                "iou": iou,
                "dice": float(item.get("dice", 0.0)),
                "precision": prec,
                "recall": rec,
                "pixel_accuracy": float(item.get("pixel_accuracy", 0.0)),
                "diagnosis": diagnosis,
            }
        )
    return failures


def _save_reports(
    summary: Dict[str, Any],
    per_sample: List[Dict[str, Any]],
    failures: List[Dict[str, Any]],
    output_dir: Union[str, Path],
    class_names: Optional[Dict[int, str]] = None,
) -> Dict[str, str]:
    """Persist evaluation JSON, per-sample CSV, and confusion matrix plot."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "failure_analysis": failures,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    csv_path = out_dir / "per_sample_metrics.csv"
    fieldnames = [
        "sample_id",
        "pixel_accuracy",
        "precision",
        "recall",
        "f1_score",
        "iou",
        "dice",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_sample:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    saved = {
        "summary_json": str(summary_path),
        "per_sample_csv": str(csv_path),
    }

    if "confusion_matrix" in summary:
        cm_path = out_dir / "confusion_matrix.png"
        plot_confusion_matrix(
            np.asarray(summary["confusion_matrix"]),
            class_names=class_names,
            normalize=True,
            save_path=cm_path,
            title="Aggregated Confusion Matrix (Normalized)",
        )
        saved["confusion_matrix_png"] = str(cm_path)

    return saved


def evaluate_pairs(
    model: Any,
    pairs: Sequence[Tuple[Any, np.ndarray, str]],
    image_size: Optional[Tuple[int, int]] = (256, 256),
    in_channels: int = 3,
    num_classes: Optional[int] = None,
    threshold: float = 0.5,
    class_names: Optional[Dict[int, str]] = None,
    color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    max_visualizations: int = 10,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate a model on a sequence of ``(image, target_mask, sample_id)`` tuples."""
    per_sample: List[Dict[str, Any]] = []
    vis_dir = Path(output_dir) / "visualizations" if output_dir else None
    if vis_dir:
        vis_dir.mkdir(parents=True, exist_ok=True)

    for idx, (image, target_mask, sample_id) in enumerate(pairs):
        rgb = load_image(image)
        target_arr = np.asarray(target_mask)
        if target_arr.ndim == 3 and target_arr.shape[-1] == 1:
            target_arr = target_arr[:, :, 0]

        pred_mask = predict(
            model=model,
            image=rgb,
            image_size=image_size,
            in_channels=in_channels,
            threshold=threshold,
            restore_original_size=True,
            device=device,
        )

        if pred_mask.shape != target_arr.shape:
            pred_mask = cv2.resize(
                pred_mask.astype(np.int32),
                (target_arr.shape[1], target_arr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(pred_mask.dtype)

        metrics = calculate_metrics(
            prediction=pred_mask,
            target=target_arr,
            num_classes=num_classes,
            class_names=class_names,
        )
        metrics["sample_id"] = sample_id
        per_sample.append(metrics)

        if vis_dir and idx < max_visualizations:
            title = (
                f"{sample_id} | IoU: {metrics['iou']:.3f} | "
                f"Dice: {metrics['dice']:.3f} | Acc: {metrics['pixel_accuracy']:.3f}"
            )
            visualize_prediction(
                image=rgb,
                target=target_arr,
                prediction=pred_mask,
                class_names=class_names,
                color_map=color_map,
                title=title,
                save_path=vis_dir / f"{sample_id}_eval.png",
                show=False,
            )

    summary = aggregate_metrics(per_sample)
    failures = analyze_failures(per_sample, top_k=min(5, len(per_sample)))
    result: Dict[str, Any] = {
        "summary": summary,
        "per_sample": per_sample,
        "failure_analysis": failures,
    }

    if output_dir is not None:
        result["saved_files"] = _save_reports(
            summary=summary,
            per_sample=per_sample,
            failures=failures,
            output_dir=output_dir,
            class_names=class_names,
        )

    return result


def evaluate_dataloader(
    model: Any,
    dataloader: Iterable[Tuple[Any, Any]],
    num_classes: Optional[int] = None,
    threshold: float = 0.5,
    class_names: Optional[Dict[int, str]] = None,
    color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    max_visualizations: int = 10,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate a trained U-Net directly on Anggota 1's PyTorch DataLoader."""
    per_sample: List[Dict[str, Any]] = []
    vis_dir = Path(output_dir) / "visualizations" if output_dir else None
    if vis_dir:
        vis_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    for batch_images, batch_masks in dataloader:
        # Handle both torch.Tensor and numpy arrays
        imgs_np = (
            batch_images.detach().cpu().numpy()
            if hasattr(batch_images, "detach")
            else np.asarray(batch_images)
        )
        masks_np = (
            batch_masks.detach().cpu().numpy()
            if hasattr(batch_masks, "detach")
            else np.asarray(batch_masks)
        )

        batch_size = imgs_np.shape[0]
        for b in range(batch_size):
            single_img_nchw = imgs_np[b : b + 1]
            target_mask = masks_np[b]
            if target_mask.ndim == 3 and target_mask.shape[0] == 1:
                target_mask = target_mask[0]

            pred_mask = predict(
                model=model,
                image=single_img_nchw,
                threshold=threshold,
                restore_original_size=False,
                device=device,
            )

            sample_id = f"sample_{sample_idx:04d}"
            metrics = calculate_metrics(
                prediction=pred_mask,
                target=target_mask,
                num_classes=num_classes,
                class_names=class_names,
            )
            metrics["sample_id"] = sample_id
            per_sample.append(metrics)

            if vis_dir and sample_idx < max_visualizations:
                vis_img = np.transpose(imgs_np[b], (1, 2, 0))
                if vis_img.shape[-1] == 1:
                    vis_img = np.repeat(vis_img, 3, axis=-1)
                vis_img = np.clip(vis_img * 255.0 if vis_img.max() <= 1.0 else vis_img, 0, 255).astype(np.uint8)
                title = f"{sample_id} | IoU: {metrics['iou']:.3f} | Dice: {metrics['dice']:.3f}"
                visualize_prediction(
                    image=vis_img,
                    target=target_mask,
                    prediction=pred_mask,
                    class_names=class_names,
                    color_map=color_map,
                    title=title,
                    save_path=vis_dir / f"{sample_id}_eval.png",
                    show=False,
                )
            sample_idx += 1

    summary = aggregate_metrics(per_sample)
    failures = analyze_failures(per_sample, top_k=min(5, len(per_sample)))
    result: Dict[str, Any] = {
        "summary": summary,
        "per_sample": per_sample,
        "failure_analysis": failures,
    }

    if output_dir is not None:
        result["saved_files"] = _save_reports(
            summary=summary,
            per_sample=per_sample,
            failures=failures,
            output_dir=output_dir,
            class_names=class_names,
        )

    return result


def evaluate_directory(
    model: Any,
    image_dir: Union[str, Path],
    mask_dir: Union[str, Path],
    mask_loader: Optional[Callable[[Path], np.ndarray]] = None,
    image_size: Optional[Tuple[int, int]] = (256, 256),
    in_channels: int = 3,
    num_classes: Optional[int] = None,
    threshold: float = 0.5,
    class_names: Optional[Dict[int, str]] = None,
    color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    max_visualizations: int = 10,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate paired images and pre-encoded integer masks from two directories."""
    img_dir = Path(image_dir)
    msk_dir = Path(mask_dir)
    if not img_dir.exists() or not msk_dir.exists():
        raise FileNotFoundError(
            f"Direktori tidak ditemukan: image_dir={img_dir}, mask_dir={msk_dir}"
        )

    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in valid_exts)
    mask_by_stem = {p.stem: p for p in msk_dir.iterdir() if p.suffix.lower() in valid_exts}

    pairs: List[Tuple[Path, np.ndarray, str]] = []
    for img_path in image_files:
        mask_path = mask_by_stem.get(img_path.stem) or mask_by_stem.get(f"{img_path.stem} (2)")
        if mask_path is None:
            continue

        if mask_loader is not None:
            mask_arr = mask_loader(mask_path)
        else:
            raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if raw_mask is None:
                continue
            if raw_mask.ndim == 3:
                raise ValueError(
                    f"Mask {mask_path.name} memiliki 3 channel (RGB), bukan integer class ID. "
                    "Gunakan `mask_loader` dari class mapping tervalidasi Anggota 1."
                )
            mask_arr = (raw_mask > 127).astype(np.uint8) if raw_mask.max() > 1 and (num_classes or 2) <= 2 else raw_mask

        pairs.append((img_path, mask_arr, img_path.stem))

    if not pairs:
        raise ValueError(
            f"Tidak ditemukan pasangan gambar dan mask yang cocok di {img_dir} dan {msk_dir}."
        )

    return evaluate_pairs(
        model=model,
        pairs=pairs,
        image_size=image_size,
        in_channels=in_channels,
        num_classes=num_classes,
        threshold=threshold,
        class_names=class_names,
        color_map=color_map,
        output_dir=output_dir,
        max_visualizations=max_visualizations,
        device=device,
    )
