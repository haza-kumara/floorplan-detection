"""Input validation and training-consistent preprocessing for U-Net inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .exceptions import InvalidFloorplanImageError

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def _composite_rgba_onto_white(rgba_image: Image.Image) -> np.ndarray:
    """Composite an RGBA PIL image onto a white (255, 255, 255) background."""
    bg = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
    composited = Image.alpha_composite(bg, rgba_image).convert("RGB")
    return np.ascontiguousarray(np.asarray(composited, dtype=np.uint8))


def _composite_rgba_array_onto_white(arr: np.ndarray) -> np.ndarray:
    """Composite a 4-channel RGBA uint8 NumPy array onto white (255, 255, 255)."""
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    composited = rgb * alpha + 255.0 * (1.0 - alpha)
    return np.ascontiguousarray(np.clip(composited, 0.0, 255.0).astype(np.uint8))


def validate_and_load_rgb(
    image: ImageInput,
    min_size: Tuple[int, int] = (16, 16),
) -> np.ndarray:
    """Validate and load a floorplan image as a contiguous ``(H, W, 3)`` uint8 RGB array.

    Matches training preprocessing (``src/data/preprocessing.py``) by converting
    grayscale ``L`` to 3-channel RGB and compositing ``RGBA`` onto white ``(255, 255, 255)``.
    """
    if image is None:
        raise InvalidFloorplanImageError("Input gambar denah tidak boleh bernilai None.")

    min_h, min_w = int(min_size[0]), int(min_size[1])

    if isinstance(image, (str, Path)):
        raw_str = str(image).strip()
        if not raw_str:
            raise InvalidFloorplanImageError("Path gambar denah tidak boleh kosong.")
        path = Path(image)
        if not path.exists():
            raise InvalidFloorplanImageError(f"File gambar denah tidak ditemukan: {path}")
        if not path.is_file():
            raise InvalidFloorplanImageError(f"Path bukan berupa file gambar: {path}")
        try:
            with Image.open(path) as img:
                img.load()
                if img.mode == "RGBA":
                    rgb = _composite_rgba_onto_white(img)
                elif img.mode == "P" and "transparency" in img.info:
                    rgb = _composite_rgba_onto_white(img.convert("RGBA"))
                else:
                    rgb = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidFloorplanImageError(
                f"File gambar rusak atau format tidak didukung ({path}): {exc}"
            ) from exc

    elif isinstance(image, Image.Image):
        try:
            if image.mode == "RGBA":
                rgb = _composite_rgba_onto_white(image)
            elif image.mode == "P" and "transparency" in image.info:
                rgb = _composite_rgba_onto_white(image.convert("RGBA"))
            else:
                rgb = np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
        except (OSError, ValueError) as exc:
            raise InvalidFloorplanImageError(f"Objek PIL Image tidak valid: {exc}") from exc

    elif isinstance(image, np.ndarray):
        if image.size == 0:
            raise InvalidFloorplanImageError("Array gambar kosong (size == 0).")
        arr = np.asarray(image)
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise InvalidFloorplanImageError(
                    "Array gambar mengandung nilai NaN atau Infinity."
                )
            max_val = float(arr.max())
            min_val = float(arr.min())
            if min_val < 0.0:
                raise InvalidFloorplanImageError(
                    f"Array gambar float tidak boleh negatif (min={min_val:.4f})."
                )
            if max_val <= 1.0:
                arr_u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                arr_u8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
            arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            raise InvalidFloorplanImageError(
                f"Tipe data array gambar tidak didukung: {arr.dtype}"
            )

        if arr_u8.ndim == 2:
            rgb = np.ascontiguousarray(np.stack([arr_u8, arr_u8, arr_u8], axis=-1))
        elif arr_u8.ndim == 3 and arr_u8.shape[2] == 1:
            rgb = np.ascontiguousarray(np.repeat(arr_u8, 3, axis=-1))
        elif arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
            rgb = np.ascontiguousarray(arr_u8)
        elif arr_u8.ndim == 3 and arr_u8.shape[2] == 4:
            rgb = _composite_rgba_array_onto_white(arr_u8)
        else:
            raise InvalidFloorplanImageError(
                f"Dimensi array gambar tidak didukung: {arr_u8.shape}. "
                "Harap gunakan (H, W), (H, W, 1), (H, W, 3), atau (H, W, 4)."
            )
    else:
        raise InvalidFloorplanImageError(
            f"Tipe input gambar tidak didukung: {type(image).__name__}. "
            "Gunakan path file (str/Path), PIL.Image.Image, atau numpy.ndarray."
        )

    h, w = rgb.shape[:2]
    if h < min_h or w < min_w:
        raise InvalidFloorplanImageError(
            f"Ukuran gambar terlalu kecil ({w}x{h} px). Minimum yang didukung: {min_w}x{min_h} px."
        )

    return rgb


def validate_inference_params(
    image_size: Optional[Tuple[int, int]],
    in_channels: int,
    threshold: float,
    alpha: float,
) -> Optional[Tuple[int, int]]:
    """Validate inference configuration arguments."""
    if in_channels not in (1, 3):
        raise ValueError(f"`in_channels` harus bernilai 1 atau 3, diterima: {in_channels}")

    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"`threshold` harus berada pada rentang [0.0, 1.0], diterima: {threshold}")

    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"`alpha` overlay harus berada pada rentang [0.0, 1.0], diterima: {alpha}")

    if image_size is None:
        return None

    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        raise ValueError(f"`image_size` harus berupa tuple (H, W), diterima: {image_size!r}")

    target_h, target_w = int(image_size[0]), int(image_size[1])
    if target_h < 16 or target_w < 16:
        raise ValueError(
            f"`image_size` minimal (16, 16), diterima: ({target_h}, {target_w})"
        )
    return (target_h, target_w)


def preprocess_for_unet(
    rgb_image: np.ndarray,
    image_size: Optional[Tuple[int, int]] = (256, 256),
    in_channels: int = 3,
) -> np.ndarray:
    """Resize and normalize an ``(H, W, 3)`` uint8 RGB image to ``(1, C, H, W)`` float32 [0, 1].

    Uses ``cv2.INTER_AREA`` when downscaling and ``cv2.INTER_LINEAR`` when upscaling,
    matching ``src/data/preprocessing.py``.
    """
    src_h, src_w = rgb_image.shape[:2]
    proc = rgb_image

    if image_size is not None:
        target_h, target_w = int(image_size[0]), int(image_size[1])
        if (src_h, src_w) != (target_h, target_w):
            interp = (
                cv2.INTER_AREA
                if (target_h < src_h or target_w < src_w)
                else cv2.INTER_LINEAR
            )
            proc = cv2.resize(proc, (target_w, target_h), interpolation=interp)

    if in_channels == 1:
        gray = cv2.cvtColor(proc, cv2.COLOR_RGB2GRAY)
        chw = (gray.astype(np.float32) / 255.0)[np.newaxis, :, :]
    elif in_channels == 3:
        chw = np.transpose(proc.astype(np.float32) / 255.0, (2, 0, 1))
    else:
        raise ValueError(f"`in_channels` harus bernilai 1 atau 3, diterima: {in_channels}")

    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)
