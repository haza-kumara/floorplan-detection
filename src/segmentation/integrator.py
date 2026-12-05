"""High-level U-Net segmentation integrator for the material estimation prototype."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.inference.predict import (
    TORCH_AVAILABLE,
    colorize_mask,
    create_overlay,
    load_checkpoint,
    predict_with_details,
)

from .correction import (
    apply_brush_stroke,
    apply_correction_mask,
    apply_morphological_cleanup,
    apply_region_correction,
    rethreshold_probability,
    validate_binary_mask,
)
from .exceptions import (
    CheckpointNotFoundError,
    InvalidCheckpointError,
    InvalidModelOutputError,
    ModelArchitectureUnavailableError,
)
from .validation import (
    ImageInput,
    preprocess_for_unet,
    validate_and_load_rgb,
    validate_inference_params,
)

DEFAULT_CHECKPOINT_PATH = Path("checkpoints/best_model.pth")
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (256, 256)
DEFAULT_WALL_COLOR: Tuple[int, int, int] = (230, 57, 70)

GEOMETRY_WARNING = (
    "Mask segmentasi hanya merepresentasikan area piksel 2D dinding pada gambar denah "
    "dan BUKAN luas permukaan vertikal dinding untuk perhitungan material. "
    "Modul estimasi material wajib mengekstrak panjang garis tengah/kontur dinding "
    "dikalikan skala denah dan tinggi dinding."
)

ACCURACY_DISCLAIMER = (
    "Output U-Net bersifat probabilistik dan tidak diklaim akurat 100% pada seluruh denah. "
    "Periksa overlay/mask serta gunakan utilitas koreksi manual bila diperlukan sebelum "
    "menghitung kebutuhan material."
)

_MODEL_CACHE: Dict[Tuple[str, int, str, int], Tuple[Any, Dict[str, Any]]] = {}


def clear_model_cache() -> None:
    """Clear the cached U-Net checkpoints from memory."""
    _MODEL_CACHE.clear()


def load_segmentation_model(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
    model: Optional[Any] = None,
    model_cls: Optional[Any] = None,
    in_channels: Optional[int] = None,
    num_classes: Optional[int] = None,
    device: Optional[Union[str, Any]] = None,
    use_cache: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Load and validate a U-Net checkpoint, reusing cached instances when possible."""
    if model is not None:
        return model, {}

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise CheckpointNotFoundError(
            f"Checkpoint U-Net tidak ditemukan di: {ckpt_path}. "
            "Pastikan file `checkpoints/best_model.pth` tersedia atau berikan parameter `model`."
        )
    if not ckpt_path.is_file():
        raise CheckpointNotFoundError(
            f"Path checkpoint bukan berupa file: {ckpt_path}"
        )

    resolved_path = str(ckpt_path.resolve())
    mtime_ns = ckpt_path.stat().st_mtime_ns
    dev_key = str(device) if device is not None else "auto"
    cls_key = id(model_cls) if model_cls is not None else 0
    cache_key = (resolved_path, mtime_ns, dev_key, cls_key)

    if use_cache and cache_key in _MODEL_CACHE:
        cached_model, cached_meta = _MODEL_CACHE[cache_key]
        return cached_model, dict(cached_meta)

    try:
        loaded_model, metadata = load_checkpoint(
            checkpoint_path=ckpt_path,
            model=None,
            model_cls=model_cls,
            in_channels=in_channels,
            num_classes=num_classes,
            device=device,
        )
    except FileNotFoundError as exc:
        raise CheckpointNotFoundError(str(exc)) from exc
    except ImportError as exc:
        raise ModelArchitectureUnavailableError(str(exc)) from exc
    except (
        ValueError,
        RuntimeError,
        EOFError,
        KeyError,
        OSError,
        pickle.UnpicklingError,
    ) as exc:
        raise InvalidCheckpointError(
            f"Gagal memuat checkpoint U-Net dari {ckpt_path}: {exc}"
        ) from exc

    if use_cache:
        _MODEL_CACHE[cache_key] = (loaded_model, dict(metadata))
    return loaded_model, metadata


def create_segmentation_visualization(
    image: np.ndarray,
    mask: np.ndarray,
    probability: np.ndarray,
    overlay: Optional[np.ndarray] = None,
    alpha: float = 0.45,
    wall_color: Tuple[int, int, int] = DEFAULT_WALL_COLOR,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> matplotlib.figure.Figure:
    """Create a 4-panel figure: Original, Probability Map, Binary Mask, and Overlay."""
    rgb = validate_and_load_rgb(image, min_size=(1, 1))
    bin_mask = validate_binary_mask(mask)
    prob = np.clip(np.asarray(probability, dtype=np.float32), 0.0, 1.0)

    if overlay is None:
        overlay_img = create_overlay(
            rgb,
            bin_mask,
            alpha=alpha,
            color_map={0: (0, 0, 0), 1: wall_color},
            ignore_background=True,
        )
    else:
        overlay_img = np.asarray(overlay, dtype=np.uint8)

    mask_rgb = colorize_mask(
        bin_mask,
        color_map={0: (18, 18, 18), 1: wall_color},
    )

    if not show and "tk" in matplotlib.get_backend().lower():
        matplotlib.use("Agg", force=True)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))

    axes[0].imshow(rgb)
    axes[0].set_title("1. Denah Asli", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    im_prob = axes[1].imshow(prob, cmap="magma", vmin=0.0, vmax=1.0)
    axes[1].set_title("2. Probability Map (Wall)", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    fig.colorbar(im_prob, ax=axes[1], fraction=0.046, pad=0.03)

    axes[2].imshow(mask_rgb)
    axes[2].set_title("3. Binary Wall Mask", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(overlay_img)
    axes[3].set_title("4. Overlay pada Denah", fontsize=11, fontweight="bold")
    axes[3].axis("off")

    wall_patch = mpatches.Patch(
        color=tuple(c / 255.0 for c in wall_color),
        label="1: Wall (Dinding)",
    )
    bg_patch = mpatches.Patch(
        color=(18 / 255.0, 18 / 255.0, 18 / 255.0),
        label="0: Background / Non-Wall",
    )
    fig.legend(
        handles=[bg_patch, wall_patch],
        loc="lower center",
        ncol=2,
        frameon=True,
        fontsize=9,
    )

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    fig.tight_layout(rect=[0, 0.08, 1, 0.93 if title else 0.98])

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def _extract_wall_probability(prob_map: np.ndarray) -> np.ndarray:
    """Normalize probability output from ``predict_with_details`` to 2D ``(H, W)`` float32."""
    arr = np.asarray(prob_map, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise InvalidModelOutputError(
            "Output model U-Net mengandung nilai NaN atau Infinity."
        )

    if arr.ndim == 2:
        return np.clip(arr, 0.0, 1.0)
    if arr.ndim == 3 and arr.shape[0] == 1:
        return np.clip(arr[0], 0.0, 1.0)
    if arr.ndim == 3 and arr.shape[0] == 2:
        # Support 2-channel [background, wall] checkpoints cleanly
        return np.clip(arr[1], 0.0, 1.0)

    raise InvalidModelOutputError(
        f"Bentuk probability output model tidak didukung untuk binary wall: {arr.shape}. "
        "Diharapkan output logit 1 channel (atau 2 channel [bg, wall])."
    )


def predict_floorplan(
    image: ImageInput,
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
    *,
    model: Optional[Any] = None,
    model_cls: Optional[Any] = None,
    image_size: Optional[Tuple[int, int]] = None,
    in_channels: Optional[int] = None,
    threshold: float = 0.5,
    alpha: float = 0.45,
    wall_color: Tuple[int, int, int] = DEFAULT_WALL_COLOR,
    device: Optional[Union[str, Any]] = None,
    generate_visualization: bool = False,
    visualization_save_path: Optional[Union[str, Path]] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run training-consistent U-Net wall segmentation for the material prototype.

    Args:
        image: Floorplan input (file path, PIL Image, or NumPy array).
        checkpoint_path: Path to trained U-Net weights (``checkpoints/best_model.pth``).
        model: Optional preloaded PyTorch ``nn.Module`` / callable.
        model_cls: Optional model class if ``src.models.unet.UNet`` is customized.
        image_size: Inference resolution ``(H, W)``. Falls back to checkpoint metadata
            or ``(256, 256)``.
        in_channels: Input channel count (defaults to checkpoint metadata or ``3``).
        threshold: Probability threshold in ``[0, 1]`` for binary wall mask.
        alpha: Overlay blending factor in ``[0, 1]``.
        wall_color: RGB color for wall mask overlay.
        device: Inference device (``"cpu"``, ``"cuda"``, etc.).
        generate_visualization: Whether to build the 4-panel matplotlib Figure.
        visualization_save_path: Optional output path to save the 4-panel figure.
        use_cache: Cache loaded checkpoint in memory across calls.

    Returns:
        Dictionary containing:
            - ``mask``: ``(orig_H, orig_W)`` ``uint8`` binary mask (``0=non-wall``, ``1=wall``)
            - ``probability``: ``(orig_H, orig_W)`` ``float32`` probability map in ``[0, 1]``
            - ``overlay``: ``(orig_H, orig_W, 3)`` ``uint8`` RGB overlay on original image
            - ``visualization``: ``matplotlib.figure.Figure`` or ``None``
            - ``metadata``: dictionary of resolution, stats, and geometry/accuracy notes
    """
    orig_rgb = validate_and_load_rgb(image)
    orig_h, orig_w = orig_rgb.shape[:2]

    loaded_model, ckpt_meta = load_segmentation_model(
        checkpoint_path=checkpoint_path,
        model=model,
        model_cls=model_cls,
        in_channels=in_channels,
        num_classes=None,
        device=device,
        use_cache=use_cache,
    )

    resolved_in_channels = int(
        in_channels if in_channels is not None else ckpt_meta.get("in_channels", 3)
    )
    if image_size is not None:
        raw_size: Optional[Tuple[int, int]] = (int(image_size[0]), int(image_size[1]))
    elif "image_size" in ckpt_meta and ckpt_meta["image_size"] is not None:
        sz = ckpt_meta["image_size"]
        raw_size = (int(sz[0]), int(sz[1]))
    else:
        raw_size = DEFAULT_IMAGE_SIZE

    resolved_image_size = validate_inference_params(
        image_size=raw_size,
        in_channels=resolved_in_channels,
        threshold=threshold,
        alpha=alpha,
    )

    batch_np = preprocess_for_unet(
        rgb_image=orig_rgb,
        image_size=resolved_image_size,
        in_channels=resolved_in_channels,
    )

    try:
        raw_mask, raw_prob, raw_meta = predict_with_details(
            model=loaded_model,
            image=batch_np,
            image_size=None,
            in_channels=resolved_in_channels,
            threshold=float(threshold),
            restore_original_size=False,
            device=device,
        )
    except Exception as exc:
        if isinstance(exc, InvalidModelOutputError):
            raise
        raise InvalidModelOutputError(
            f"Gagal menjalankan forward pass U-Net pada tensor berdimensi {batch_np.shape}: {exc}"
        ) from exc

    prob_inf = _extract_wall_probability(raw_prob)
    mask_inf = (prob_inf >= float(threshold)).astype(np.uint8)

    if prob_inf.shape != (orig_h, orig_w):
        probability_full = cv2.resize(
            prob_inf,
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        probability_full = np.clip(probability_full, 0.0, 1.0)
    else:
        probability_full = prob_inf.astype(np.float32)

    if mask_inf.shape != (orig_h, orig_w):
        mask_full = cv2.resize(
            mask_inf,
            (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8)
        mask_full = (mask_full > 0).astype(np.uint8)
    else:
        mask_full = mask_inf.astype(np.uint8)

    overlay_full = create_overlay(
        image=orig_rgb,
        mask=mask_full,
        alpha=float(alpha),
        color_map={0: (0, 0, 0), 1: wall_color},
        ignore_background=True,
    )

    visualization_fig = None
    if generate_visualization or visualization_save_path is not None:
        visualization_fig = create_segmentation_visualization(
            image=orig_rgb,
            mask=mask_full,
            probability=probability_full,
            overlay=overlay_full,
            alpha=float(alpha),
            wall_color=wall_color,
            title="Hasil Segmentasi Dinding (U-Net)",
            save_path=visualization_save_path,
            show=False,
        )

    wall_pixels = int(mask_full.sum())
    total_pixels = int(mask_full.size)

    metadata: Dict[str, Any] = {
        "torch_available": TORCH_AVAILABLE,
        "checkpoint_path": str(checkpoint_path) if model is None else None,
        "original_size": (orig_h, orig_w),
        "inference_size": (int(batch_np.shape[-2]), int(batch_np.shape[-1])),
        "in_channels": resolved_in_channels,
        "num_output_channels": int(raw_meta.get("num_output_channels", 1)),
        "threshold": float(threshold),
        "wall_pixel_count": wall_pixels,
        "total_pixel_count": total_pixels,
        "wall_pixel_ratio": round(wall_pixels / max(1, total_pixels), 6),
        "mean_wall_probability": round(float(probability_full.mean()), 6),
        "geometry_note": GEOMETRY_WARNING,
        "disclaimer": ACCURACY_DISCLAIMER,
    }
    if ckpt_meta:
        metadata["checkpoint_metadata"] = {
            k: v
            for k, v in ckpt_meta.items()
            if k in ("in_channels", "num_classes", "image_size", "epoch", "val_loss", "class_names")
        }

    return {
        "mask": mask_full,
        "probability": probability_full,
        "overlay": overlay_full,
        "visualization": visualization_fig,
        "metadata": metadata,
    }


class FloorplanSegmenter:
    """Reusable stateful U-Net segmenter for the material estimation prototype."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
        *,
        model: Optional[Any] = None,
        model_cls: Optional[Any] = None,
        image_size: Optional[Tuple[int, int]] = None,
        in_channels: Optional[int] = None,
        threshold: float = 0.5,
        alpha: float = 0.45,
        wall_color: Tuple[int, int, int] = DEFAULT_WALL_COLOR,
        device: Optional[Union[str, Any]] = None,
        use_cache: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.model, self.checkpoint_metadata = load_segmentation_model(
            checkpoint_path=self.checkpoint_path,
            model=model,
            model_cls=model_cls,
            in_channels=in_channels,
            num_classes=None,
            device=device,
            use_cache=use_cache,
        )
        if image_size is not None:
            self.image_size: Optional[Tuple[int, int]] = (
                int(image_size[0]),
                int(image_size[1]),
            )
        elif (
            "image_size" in self.checkpoint_metadata
            and self.checkpoint_metadata["image_size"] is not None
        ):
            sz = self.checkpoint_metadata["image_size"]
            self.image_size = (int(sz[0]), int(sz[1]))
        else:
            self.image_size = None

        self.in_channels: Optional[int] = (
            int(in_channels)
            if in_channels is not None
            else (
                int(self.checkpoint_metadata["in_channels"])
                if "in_channels" in self.checkpoint_metadata
                and self.checkpoint_metadata["in_channels"] is not None
                else None
            )
        )
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.wall_color = wall_color
        self.device = device

    def predict(
        self,
        image: ImageInput,
        *,
        threshold: Optional[float] = None,
        alpha: Optional[float] = None,
        generate_visualization: bool = False,
        visualization_save_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Segment a floorplan image using the preloaded U-Net model."""
        return predict_floorplan(
            image=image,
            checkpoint_path=self.checkpoint_path,
            model=self.model,
            image_size=self.image_size,
            in_channels=self.in_channels,
            threshold=self.threshold if threshold is None else float(threshold),
            alpha=self.alpha if alpha is None else float(alpha),
            wall_color=self.wall_color,
            device=self.device,
            generate_visualization=generate_visualization,
            visualization_save_path=visualization_save_path,
        )

    def correct_mask(
        self,
        image: ImageInput,
        result: Dict[str, Any],
        *,
        threshold: Optional[float] = None,
        brush_strokes: Optional[list] = None,
        regions: Optional[list] = None,
        add_mask: Optional[np.ndarray] = None,
        remove_mask: Optional[np.ndarray] = None,
        min_component_pixels: int = 0,
        close_kernel: int = 0,
        open_kernel: int = 0,
    ) -> Dict[str, Any]:
        """Apply manual threshold/brush/region corrections and refresh overlay."""
        orig_rgb = validate_and_load_rgb(image)
        if threshold is not None:
            mask = rethreshold_probability(result["probability"], threshold=threshold)
        else:
            mask = validate_binary_mask(result["mask"])

        if add_mask is not None or remove_mask is not None:
            mask = apply_correction_mask(mask, add_mask=add_mask, remove_mask=remove_mask)

        for stroke in brush_strokes or []:
            mask = apply_brush_stroke(
                mask,
                points=stroke["points"],
                radius=int(stroke.get("radius", 8)),
                value=int(stroke.get("value", 1)),
            )

        for reg in regions or []:
            mask = apply_region_correction(
                mask,
                bbox=tuple(reg["bbox"]),
                value=int(reg.get("value", 1)),
            )

        if min_component_pixels > 0 or close_kernel >= 2 or open_kernel >= 2:
            mask = apply_morphological_cleanup(
                mask,
                min_component_pixels=min_component_pixels,
                close_kernel=close_kernel,
                open_kernel=open_kernel,
            )

        overlay = create_overlay(
            image=orig_rgb,
            mask=mask,
            alpha=self.alpha,
            color_map={0: (0, 0, 0), 1: self.wall_color},
            ignore_background=True,
        )
        updated_meta = dict(result.get("metadata") or {})
        updated_meta["manually_corrected"] = True
        updated_meta["wall_pixel_count"] = int(mask.sum())
        updated_meta["wall_pixel_ratio"] = round(
            int(mask.sum()) / max(1, int(mask.size)), 6
        )
        if threshold is not None:
            updated_meta["threshold"] = float(threshold)

        return {
            "mask": mask,
            "probability": result["probability"],
            "overlay": overlay,
            "visualization": None,
            "metadata": updated_meta,
        }
