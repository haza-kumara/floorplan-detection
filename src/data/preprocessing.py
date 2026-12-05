"""Preprocessing and synchronized X/Y augmentation utilities (Anggota 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from src.data.class_mapping import ClassMapping, get_class_mapping


def load_rgb_image(path: Union[str, Path]) -> np.ndarray:
    """Load an image file (L, RGB, or RGBA) and return an (H, W, 3) uint8 RGB array.

    RGBA images with non-opaque pixels are composited onto a white background.
    """
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    with Image.open(img_path) as img:
        if img.mode == "RGBA":
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(bg, img).convert("RGB")
            return np.asarray(composited, dtype=np.uint8)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_rgb_mask(path: Union[str, Path]) -> np.ndarray:
    """Load a mask image and return an (H, W, 3) uint8 RGB array."""
    mask_path = Path(path)
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    with Image.open(mask_path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def resize_image(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize an (H, W, 3) image to ``(target_h, target_w)``.

    Uses ``cv2.INTER_AREA`` when downscaling and ``cv2.INTER_LINEAR`` when upscaling.
    """
    target_h, target_w = int(size[0]), int(size[1])
    src_h, src_w = image.shape[:2]
    if (src_h, src_w) == (target_h, target_w):
        return image
    interp = (
        cv2.INTER_AREA
        if (target_h < src_h or target_w < src_w)
        else cv2.INTER_LINEAR
    )
    return cv2.resize(image, (target_w, target_h), interpolation=interp)


def resize_mask(mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a 2D integer class mask to ``(target_h, target_w)`` via nearest-neighbor."""
    target_h, target_w = int(size[0]), int(size[1])
    src_h, src_w = mask.shape[:2]
    if (src_h, src_w) == (target_h, target_w):
        return mask
    return cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)


def synchronized_augment(
    image: np.ndarray,
    mask: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    hflip_p: float = 0.5,
    vflip_p: float = 0.5,
    rot90_p: float = 0.5,
    brightness_p: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply identical geometric transforms to image and mask, plus image-only jitter."""
    if rng is None:
        rng = np.random.default_rng()

    img = image.copy()
    msk = mask.copy()

    if rng.random() < hflip_p:
        img = np.ascontiguousarray(img[:, ::-1])
        msk = np.ascontiguousarray(msk[:, ::-1])

    if rng.random() < vflip_p:
        img = np.ascontiguousarray(img[::-1, :])
        msk = np.ascontiguousarray(msk[::-1, :])

    if rng.random() < rot90_p:
        k = int(rng.integers(1, 4))
        img = np.ascontiguousarray(np.rot90(img, k=k, axes=(0, 1)))
        msk = np.ascontiguousarray(np.rot90(msk, k=k, axes=(0, 1)))

    if rng.random() < brightness_p:
        alpha = float(rng.uniform(0.9, 1.1))
        beta = float(rng.uniform(-10.0, 10.0))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
            np.uint8
        )

    return img, msk


def normalize_image_to_chw(image: np.ndarray) -> np.ndarray:
    """Convert ``(H, W, 3)`` uint8 RGB image to ``(3, H, W)`` float32 in ``[0.0, 1.0]``."""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))


def preprocess_pair(
    image_path: Union[str, Path],
    mask_path: Union[str, Path],
    class_mapping: Optional[Union[ClassMapping, str, dict]] = None,
    image_size: Tuple[int, int] = (256, 256),
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load, encode, resize, optionally augment, and normalize an (X, Y) pair.

    Returns:
        Tuple ``(image_chw_float32, encoded_mask_hw_uint8)``.
    """
    mapping = get_class_mapping(class_mapping)

    raw_img = load_rgb_image(image_path)
    raw_mask_rgb = load_rgb_mask(mask_path)
    encoded_mask = mapping.encode_mask(raw_mask_rgb)

    img_resized = resize_image(raw_img, image_size)
    mask_resized = resize_mask(encoded_mask, image_size)

    if augment:
        img_resized, mask_resized = synchronized_augment(
            img_resized, mask_resized, rng=rng
        )

    img_chw = normalize_image_to_chw(img_resized)
    return img_chw, mask_resized.astype(np.uint8)
