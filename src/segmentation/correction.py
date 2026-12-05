"""Manual mask correction, threshold tuning, and inspection bundle utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def validate_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Validate and normalize a 2D binary wall mask to ``uint8`` values in ``{0, 1}``."""
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Binary mask harus berdimensi 2D (H, W), diterima: {arr.shape}")
    if arr.size == 0:
        raise ValueError("Binary mask tidak boleh kosong.")
    return (arr > 0).astype(np.uint8)


def rethreshold_probability(
    probability_map: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Recompute a binary wall mask from a full-resolution probability map."""
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"`threshold` harus di antara 0.0 dan 1.0, diterima: {threshold}")
    prob = np.asarray(probability_map, dtype=np.float32)
    if prob.ndim == 3 and prob.shape[0] == 1:
        prob = prob[0]
    elif prob.ndim == 3 and prob.shape[-1] == 1:
        prob = prob[:, :, 0]
    if prob.ndim != 2:
        raise ValueError(f"Probability map harus 2D (H, W), diterima: {prob.shape}")
    return (prob >= float(threshold)).astype(np.uint8)


def apply_brush_stroke(
    mask: np.ndarray,
    points: Sequence[Tuple[int, int]],
    radius: int = 8,
    value: int = 1,
) -> np.ndarray:
    """Manually paint (``value=1``) or erase (``value=0``) wall pixels along ``(x, y)`` points."""
    out = validate_binary_mask(mask).copy()
    if value not in (0, 1):
        raise ValueError(f"`value` harus 0 (hapus) atau 1 (tambah dinding), diterima: {value}")
    if radius < 1:
        raise ValueError(f"`radius` minimal 1 piksel, diterima: {radius}")
    if not points:
        return out

    pts = [(int(x), int(y)) for x, y in points]
    if len(pts) == 1:
        cv2.circle(out, pts[0], int(radius), int(value), thickness=-1)
    else:
        for idx in range(len(pts) - 1):
            cv2.line(out, pts[idx], pts[idx + 1], int(value), thickness=max(1, int(radius) * 2))
            cv2.circle(out, pts[idx], int(radius), int(value), thickness=-1)
        cv2.circle(out, pts[-1], int(radius), int(value), thickness=-1)
    return (out > 0).astype(np.uint8)


def apply_region_correction(
    mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    value: int = 1,
) -> np.ndarray:
    """Set or clear a rectangular region ``(x1, y1, x2, y2)`` in the binary mask."""
    out = validate_binary_mask(mask).copy()
    if value not in (0, 1):
        raise ValueError(f"`value` harus 0 atau 1, diterima: {value}")
    h, w = out.shape
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x_min, x_max = max(0, min(x1, x2)), min(w, max(x1, x2))
    y_min, y_max = max(0, min(y1, y2)), min(h, max(y1, y2))
    if x_max > x_min and y_max > y_min:
        out[y_min:y_max, x_min:x_max] = int(value)
    return out


def apply_correction_mask(
    base_mask: np.ndarray,
    add_mask: Optional[np.ndarray] = None,
    remove_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Combine a predicted mask with explicit user-painted add/remove mask layers."""
    out = validate_binary_mask(base_mask).copy()
    if add_mask is not None:
        add_bin = validate_binary_mask(add_mask)
        if add_bin.shape != out.shape:
            raise ValueError(
                f"Dimensi `add_mask` {add_bin.shape} tidak cocok dengan mask {out.shape}."
            )
        out[add_bin == 1] = 1
    if remove_mask is not None:
        rem_bin = validate_binary_mask(remove_mask)
        if rem_bin.shape != out.shape:
            raise ValueError(
                f"Dimensi `remove_mask` {rem_bin.shape} tidak cocok dengan mask {out.shape}."
            )
        out[rem_bin == 1] = 0
    return out


def apply_morphological_cleanup(
    mask: np.ndarray,
    min_component_pixels: int = 0,
    close_kernel: int = 0,
    open_kernel: int = 0,
) -> np.ndarray:
    """Opt-in post-processing to smooth gaps or drop small isolated noise specks."""
    out = validate_binary_mask(mask).copy()

    if open_kernel >= 2:
        k = np.ones((int(open_kernel), int(open_kernel)), dtype=np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k)

    if close_kernel >= 2:
        k = np.ones((int(close_kernel), int(close_kernel)), dtype=np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)

    if min_component_pixels > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        cleaned = np.zeros_like(out, dtype=np.uint8)
        for lbl in range(1, num_labels):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= int(min_component_pixels):
                cleaned[labels == lbl] = 1
        out = cleaned

    return (out > 0).astype(np.uint8)


def load_corrected_mask(mask_path: Union[str, Path]) -> np.ndarray:
    """Load an externally edited binary mask PNG back into ``(H, W)`` uint8 ``{0, 1}``."""
    path = Path(mask_path)
    if not path.exists():
        raise FileNotFoundError(f"File mask koreksi tidak ditemukan: {path}")
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
    return (gray >= 128).astype(np.uint8)


def export_inspection_bundle(
    result: Dict[str, Any],
    output_dir: Union[str, Path],
    prefix: str = "floorplan",
) -> Dict[str, Path]:
    """Save inspectable mask, probability heatmap, overlay, visualization, and metadata.

    Users can inspect `<prefix>_overlay.png` and edit `<prefix>_mask.png` directly,
    then reload it with ``load_corrected_mask()``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask = validate_binary_mask(result["mask"])
    prob = np.asarray(result["probability"], dtype=np.float32)
    overlay = np.asarray(result["overlay"], dtype=np.uint8)

    mask_path = out_dir / f"{prefix}_mask.png"
    prob_path = out_dir / f"{prefix}_probability.png"
    overlay_path = out_dir / f"{prefix}_overlay.png"
    meta_path = out_dir / f"{prefix}_metadata.json"

    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(mask_path)
    Image.fromarray(overlay, mode="RGB").save(overlay_path)

    # Render probability map as readable colormap PNG
    prob_clamped = np.clip(prob, 0.0, 1.0)
    cmap_rgba = plt.get_cmap("magma")(prob_clamped)
    prob_rgb = np.clip(cmap_rgba[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(prob_rgb, mode="RGB").save(prob_path)

    saved: Dict[str, Path] = {
        "mask": mask_path,
        "probability": prob_path,
        "overlay": overlay_path,
        "metadata": meta_path,
    }

    fig = result.get("visualization")
    if fig is not None:
        vis_path = out_dir / f"{prefix}_visualization.png"
        fig.savefig(vis_path, dpi=150, bbox_inches="tight")
        saved["visualization"] = vis_path

    raw_meta = dict(result.get("metadata") or {})
    serializable_meta = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in raw_meta.items()
        if isinstance(v, (str, int, float, bool, list, tuple, dict, type(None)))
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(serializable_meta, f, indent=2, ensure_ascii=False)

    return saved
