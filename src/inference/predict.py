"""Inference, checkpoint loading, and visualization utilities for U-Net segmentation.

Designed for Anggota 3 (Inference, Evaluation, Application & Documentation):
- Compatible with both binary (num_classes == 1) and multiclass (num_classes > 1) U-Net outputs.
- Does NOT assume or hardcode dataset class mappings before Anggota 1's audit is complete.
- Exposes the agreed cross-member interfaces:
    - `predict(model, image, ...)`
    - `visualize_prediction(image, target, prediction, ...)`
"""

from __future__ import annotations

from pathlib import Path, PosixPath, WindowsPath
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


ImageInput = Union[str, Path, Image.Image, np.ndarray]

# Deterministic high-contrast RGB palette for generic class IDs (0 = background)
DEFAULT_PALETTE: List[Tuple[int, int, int]] = [
    (20, 20, 20),      # Class 0 (background)
    (230, 57, 70),     # Class 1 (red)
    (42, 157, 143),    # Class 2 (teal)
    (233, 196, 106),   # Class 3 (amber)
    (69, 123, 157),    # Class 4 (steel blue)
    (155, 93, 229),    # Class 5 (purple)
    (241, 91, 181),    # Class 6 (magenta)
    (0, 187, 249),     # Class 7 (cyan)
    (0, 245, 212),     # Class 8 (mint)
    (244, 162, 97),    # Class 9 (orange)
]


def _resolve_device(device: Optional[Union[str, Any]] = None) -> Any:
    """Resolve PyTorch device cleanly."""
    if not TORCH_AVAILABLE:
        return "cpu"
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _try_import_unet():
    """Import Anggota 2's UNet class if available in `src.models.unet`."""
    try:
        from src.models.unet import UNet

        return UNet
    except ImportError as exc:
        raise ImportError(
            "Model class `UNet` tidak ditemukan di `src/models/unet.py`. "
            "Pastikan branch Anggota 2 (`feat/unet-training`) sudah terintegrasi "
            "atau kirim argumen `model` / `model_cls` secara eksplisit."
        ) from exc


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    model: Optional[Any] = None,
    model_cls: Optional[Any] = None,
    in_channels: Optional[int] = None,
    num_classes: Optional[int] = None,
    device: Optional[Union[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a trained U-Net checkpoint from disk.

    Supports two checkpoint formats:
    1. Structured dict containing ``model_state_dict`` (or ``state_dict``) plus
       optional metadata (``in_channels``, ``num_classes``, ``image_size``,
       ``class_names``, ``color_map``, ``threshold``, ``epoch``, ``val_loss``).
    2. Raw PyTorch ``state_dict``.

    Args:
        checkpoint_path: Path to ``.pth`` / ``.pt`` file.
        model: Optional pre-instantiated ``nn.Module``.
        model_cls: Optional model class ``(in_channels, num_classes) -> nn.Module``.
            Defaults to ``src.models.unet.UNet`` when ``model`` is None.
        in_channels: Input channels (falls back to checkpoint metadata, then 3).
        num_classes: Output channels / classes (falls back to checkpoint metadata, then 1).
        device: Target device (``"cpu"``, ``"cuda"``, or ``torch.device``).

    Returns:
        Tuple of ``(loaded_model, metadata_dict)``.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch belum terpasang di environment ini. "
            "Install terlebih dahulu dengan `pip install torch torchvision`."
        )

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {ckpt_path}. "
            "Pastikan Anggota 2 sudah menyimpan `checkpoints/best_model.pth`."
        )

    resolved_device = _resolve_device(device)
    if os.name == "nt":
        import pathlib

        orig_posix = pathlib.PosixPath
        pathlib.PosixPath = WindowsPath  # type: ignore[misc]
        try:
            raw_ckpt = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)
        finally:
            pathlib.PosixPath = orig_posix  # type: ignore[misc]
    else:
        raw_ckpt = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)

    metadata: Dict[str, Any] = {}
    if isinstance(raw_ckpt, dict) and (
        "model_state_dict" in raw_ckpt or "state_dict" in raw_ckpt
    ):
        state_dict = raw_ckpt.get("model_state_dict") or raw_ckpt["state_dict"]
        metadata = {
            k: v
            for k, v in raw_ckpt.items()
            if k not in ("model_state_dict", "state_dict", "optimizer_state_dict")
        }
    elif isinstance(raw_ckpt, dict):
        state_dict = raw_ckpt
    else:
        raise ValueError(
            f"Format checkpoint tidak dikenali di {ckpt_path}: {type(raw_ckpt).__name__}"
        )

    resolved_in_channels = (
        in_channels
        if in_channels is not None
        else int(metadata.get("in_channels", 3))
    )
    resolved_num_classes = (
        num_classes
        if num_classes is not None
        else int(metadata.get("num_classes", 1))
    )

    if model is None:
        cls = model_cls if model_cls is not None else _try_import_unet()
        model = cls(in_channels=resolved_in_channels, num_classes=resolved_num_classes)

    model.load_state_dict(state_dict)
    model.to(resolved_device)
    model.eval()

    metadata.setdefault("in_channels", resolved_in_channels)
    metadata.setdefault("num_classes", resolved_num_classes)
    metadata.setdefault("checkpoint_path", str(ckpt_path))
    return model, metadata


def _pil_to_rgb_white(img: Image.Image) -> np.ndarray:
    """Convert PIL image to uint8 RGB, compositing transparent images on white."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return np.array(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8)
    return np.array(img.convert("RGB"), dtype=np.uint8)


def load_image(image: ImageInput) -> np.ndarray:
    """Load an image from path, PIL Image, or NumPy array as uint8 RGB ``(H, W, 3)``."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"Gambar tidak ditemukan: {path}")
        with Image.open(path) as img:
            return _pil_to_rgb_white(img)

    if isinstance(image, Image.Image):
        return _pil_to_rgb_white(image)

    if isinstance(image, np.ndarray):
        arr = image.copy()
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            if np.issubdtype(arr.dtype, np.floating) and (float(arr.max()) if arr.size > 0 else 1.0) <= 1.0:
                rgb_f = arr[:, :, :3].astype(np.float32) * 255.0
                alpha = np.clip(arr[:, :, 3:4].astype(np.float32), 0.0, 1.0)
            else:
                rgb_f = arr[:, :, :3].astype(np.float32)
                alpha = np.clip(arr[:, :, 3:4].astype(np.float32) / 255.0, 0.0, 1.0)
            composited = rgb_f * alpha + 255.0 * (1.0 - alpha)
            return np.clip(np.round(composited), 0, 255).astype(np.uint8)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Bentuk array gambar tidak didukung: {arr.shape}")

        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(arr.max()) if arr.size > 0 else 1.0
            if max_val <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255)
            arr = arr.astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    raise TypeError(f"Tipe input gambar tidak didukung: {type(image).__name__}")


def preprocess_image(
    image: ImageInput,
    image_size: Optional[Tuple[int, int]] = (256, 256),
    in_channels: int = 3,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Preprocess an input floorplan image for U-Net inference.

    Uses ``cv2.INTER_AREA`` when downscaling and ``cv2.INTER_LINEAR`` when upscaling.

    Args:
        image: File path, PIL Image, or RGB NumPy array.
        image_size: Target ``(height, width)`` tuple, or None to keep original size.
        in_channels: Expected input channels (1 for grayscale, 3 for RGB).
        mean: Optional per-channel normalization mean (after scaling to [0, 1]).
        std: Optional per-channel normalization std (after scaling to [0, 1]).

    Returns:
        Tuple of ``(tensor_nchw_float32, (orig_h, orig_w))``.
    """
    rgb = load_image(image)
    orig_h, orig_w = rgb.shape[:2]

    proc = rgb
    if image_size is not None:
        target_h, target_w = int(image_size[0]), int(image_size[1])
        interp = (
            cv2.INTER_AREA
            if (target_h < orig_h or target_w < orig_w)
            else cv2.INTER_LINEAR
        )
        proc = cv2.resize(proc, (target_w, target_h), interpolation=interp)

    if in_channels == 1:
        gray = cv2.cvtColor(proc, cv2.COLOR_RGB2GRAY)
        arr = gray.astype(np.float32) / 255.0
        arr = arr[np.newaxis, :, :]  # (1, H, W)
    elif in_channels == 3:
        arr = proc.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))  # (3, H, W)
    else:
        raise ValueError(f"in_channels harus 1 atau 3, diterima: {in_channels}")

    if mean is not None and std is not None:
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
        arr = (arr - mean_arr) / (std_arr + 1e-8)

    batch = arr[np.newaxis, ...]  # (1, C, H, W)
    return batch.astype(np.float32), (orig_h, orig_w)


def _logits_to_mask(
    logits: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw model logits ``(1, C, H, W)`` or ``(C, H, W)`` to ``(mask, prob)``."""
    if logits.ndim == 4:
        logits = logits[0]
    if logits.ndim == 2:
        logits = logits[np.newaxis, ...]

    channels = logits.shape[0]
    if channels == 1:
        # Binary segmentation: sigmoid + threshold
        clipped = np.clip(logits[0], -50.0, 50.0)
        probs = 1.0 / (1.0 + np.exp(-clipped))
        mask = (probs >= threshold).astype(np.uint8)
        return mask, probs.astype(np.float32)

    # Multiclass segmentation: numerically stable softmax + argmax
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / (np.sum(exp_vals, axis=0, keepdims=True) + 1e-8)
    mask = np.argmax(probs, axis=0).astype(np.int64)
    return mask, probs.astype(np.float32)


def predict_with_details(
    model: Any,
    image: ImageInput,
    image_size: Optional[Tuple[int, int]] = (256, 256),
    in_channels: int = 3,
    threshold: float = 0.5,
    restore_original_size: bool = True,
    device: Optional[Union[str, Any]] = None,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run segmentation inference and return predicted mask, probability map, and metadata.

    Args:
        model: Trained PyTorch ``nn.Module`` (or compatible callable returning logits).
        image: Input image (path, PIL Image, or NumPy array). Also accepts a
            pre-batched ``(1, C, H, W)`` tensor/array directly.
        image_size: Model input ``(H, W)`` when ``image`` is an image input.
        in_channels: Number of input channels expected by ``model``.
        threshold: Probability threshold for binary segmentation (``num_classes == 1``).
        restore_original_size: Resize predicted mask back to original image ``(H, W)``
            using nearest-neighbor interpolation.
        device: Inference device.
        mean: Optional normalization mean.
        std: Optional normalization std.

    Returns:
        ``(pred_mask, prob_map, meta)`` where ``pred_mask`` has shape ``(H, W)``.
    """
    orig_size: Optional[Tuple[int, int]] = None

    if TORCH_AVAILABLE and isinstance(image, torch.Tensor):
        tensor_np = image.detach().cpu().numpy().astype(np.float32)
        if tensor_np.ndim == 3:
            tensor_np = tensor_np[np.newaxis, ...]
        orig_size = (tensor_np.shape[-2], tensor_np.shape[-1])
        batch_np = tensor_np
    elif isinstance(image, np.ndarray) and image.ndim == 4:
        batch_np = image.astype(np.float32)
        orig_size = (batch_np.shape[-2], batch_np.shape[-1])
    else:
        batch_np, orig_size = preprocess_image(
            image=image,
            image_size=image_size,
            in_channels=in_channels,
            mean=mean,
            std=std,
        )

    is_torch_module = TORCH_AVAILABLE and isinstance(model, nn.Module)
    if is_torch_module:
        resolved_device = _resolve_device(device)
        model.eval()
        inp = torch.from_numpy(batch_np).to(resolved_device)
        with torch.no_grad():
            out = model(inp)
        logits_np = out.detach().cpu().numpy()
    else:
        out = model(batch_np)
        if TORCH_AVAILABLE and isinstance(out, torch.Tensor):
            logits_np = out.detach().cpu().numpy()
        else:
            logits_np = np.asarray(out, dtype=np.float32)

    pred_mask, prob_map = _logits_to_mask(logits_np, threshold=threshold)
    num_channels = logits_np.shape[1] if logits_np.ndim == 4 else logits_np.shape[0]
    task_type = "binary" if num_channels == 1 else "multiclass"

    if (
        restore_original_size
        and orig_size is not None
        and pred_mask.shape != orig_size
    ):
        orig_h, orig_w = orig_size
        pred_mask = cv2.resize(
            pred_mask.astype(np.int32),
            (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(pred_mask.dtype)

    meta = {
        "task_type": task_type,
        "num_output_channels": int(num_channels),
        "orig_size": orig_size,
        "mask_shape": tuple(pred_mask.shape),
        "unique_classes": [int(c) for c in np.unique(pred_mask)],
        "threshold": threshold if task_type == "binary" else None,
    }
    return pred_mask, prob_map, meta


def predict(
    model: Any,
    image: ImageInput,
    image_size: Optional[Tuple[int, int]] = (256, 256),
    in_channels: int = 3,
    threshold: float = 0.5,
    restore_original_size: bool = True,
    device: Optional[Union[str, Any]] = None,
) -> np.ndarray:
    """Standard cross-member inference interface (Section 6).

    Returns:
        2D integer predicted segmentation mask ``(H, W)``:
        - Binary: values in ``{0, 1}`` (uint8)
        - Multiclass: class IDs in ``{0, ..., C-1}`` (int64)
    """
    pred_mask, _, _ = predict_with_details(
        model=model,
        image=image,
        image_size=image_size,
        in_channels=in_channels,
        threshold=threshold,
        restore_original_size=restore_original_size,
        device=device,
    )
    return pred_mask


def colorize_mask(
    mask: np.ndarray,
    color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
) -> np.ndarray:
    """Convert a 2D integer mask ``(H, W)`` into an RGB visualization ``(H, W, 3)``."""
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Mask harus berdimensi 2D (H, W), diterima: {arr.shape}")

    h, w = arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    unique_ids = np.unique(arr)

    for cid in unique_ids:
        cid_int = int(cid)
        if color_map and cid_int in color_map:
            color = color_map[cid_int]
        else:
            color = DEFAULT_PALETTE[cid_int % len(DEFAULT_PALETTE)]
        rgb[arr == cid] = color
    return rgb


def create_overlay(
    image: ImageInput,
    mask: np.ndarray,
    alpha: float = 0.45,
    color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
    ignore_background: bool = True,
) -> np.ndarray:
    """Blend a colorized segmentation mask onto the input RGB image."""
    rgb = load_image(image)
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3 and mask_arr.shape[-1] == 1:
        mask_arr = mask_arr[:, :, 0]

    if mask_arr.shape[:2] != rgb.shape[:2]:
        mask_arr = cv2.resize(
            mask_arr.astype(np.int32),
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    mask_rgb = colorize_mask(mask_arr, color_map=color_map)
    overlay = rgb.astype(np.float32).copy()

    if ignore_background and mask_arr.ndim == 2:
        fg = mask_arr > 0
        overlay[fg] = (1.0 - alpha) * overlay[fg] + alpha * mask_rgb[fg].astype(np.float32)
    else:
        overlay = (1.0 - alpha) * overlay + alpha * mask_rgb.astype(np.float32)

    return np.clip(overlay, 0, 255).astype(np.uint8)


def visualize_prediction(
    image: ImageInput,
    target: Optional[np.ndarray],
    prediction: np.ndarray,
    class_names: Optional[Dict[int, str]] = None,
    color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
    alpha: float = 0.45,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> matplotlib.figure.Figure:
    """Standard cross-member visualization interface (Section 6).

    Generates a 4-panel figure (Input, Ground Truth, Prediction, Overlay) when
    ``target`` is provided, or a 3-panel figure (Input, Prediction, Overlay)
    when ``target`` is None.
    """
    rgb = load_image(image)
    pred_arr = np.asarray(prediction)
    if pred_arr.ndim == 3 and pred_arr.shape[-1] == 1:
        pred_arr = pred_arr[:, :, 0]

    pred_rgb = colorize_mask(pred_arr, color_map=color_map)
    overlay_rgb = create_overlay(rgb, pred_arr, alpha=alpha, color_map=color_map)

    panels: List[Tuple[str, np.ndarray]] = [("Input Image", rgb)]
    present_classes = set(int(c) for c in np.unique(pred_arr))

    if target is not None:
        target_arr = np.asarray(target)
        if target_arr.ndim == 3 and target_arr.shape[-1] == 1:
            target_arr = target_arr[:, :, 0]
        if target_arr.shape[:2] != rgb.shape[:2]:
            target_arr = cv2.resize(
                target_arr.astype(np.int32),
                (rgb.shape[1], rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        target_rgb = colorize_mask(target_arr, color_map=color_map)
        panels.append(("Ground Truth Mask", target_rgb))
        present_classes.update(int(c) for c in np.unique(target_arr))

    panels.append(("Predicted Mask", pred_rgb))
    panels.append(("Prediction Overlay", overlay_rgb))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.5))
    if len(panels) == 1:
        axes = [axes]

    for ax, (panel_title, panel_img) in zip(axes, panels):
        ax.imshow(panel_img)
        ax.set_title(panel_title, fontsize=11, fontweight="bold")
        ax.axis("off")

    # Legend for detected classes
    sorted_classes = sorted(present_classes)
    if len(sorted_classes) <= 15:
        handles = []
        for cid in sorted_classes:
            rgb_color = (
                color_map[cid]
                if (color_map and cid in color_map)
                else DEFAULT_PALETTE[cid % len(DEFAULT_PALETTE)]
            )
            norm_color = tuple(c / 255.0 for c in rgb_color)
            if class_names and cid in class_names:
                label = f"{cid}: {class_names[cid]}"
            elif sorted_classes == [0, 1] or sorted_classes == [0] or sorted_classes == [1]:
                label = "0: Background" if cid == 0 else "1: Foreground"
            else:
                label = f"Class {cid}"
            handles.append(mpatches.Patch(color=norm_color, label=label))
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=min(len(handles), 5),
            frameon=True,
            fontsize=9,
        )

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    fig.tight_layout(rect=[0, 0.08, 1, 0.94 if title else 1.0])

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
