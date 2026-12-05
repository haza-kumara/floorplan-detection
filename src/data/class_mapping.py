"""Validated class mapping for Kaggle floor-plan-dataset (CVC-FP rasterized masks).

Audit findings showed that the Kaggle SVG-to-PNG conversion assigns FusionCharts
palette colors by order of first SVG element appearance per image. As a result,
room/interior colors shift across images (e.g., teal in 59 images, orange in 59
images, yellow/green/red in 3 outlier images), while ONLY:
  - (0, 0, 0)       -> Background (121/121 images)
  - (175, 216, 248) -> Wall (#AFD8F8, SVG index 0) (121/121 images)
remain semantically invariant across all 121 image-mask pairs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

BACKGROUND_RGB: Tuple[int, int, int] = (0, 0, 0)
WALL_RGB: Tuple[int, int, int] = (175, 216, 248)

CANONICAL_PALETTE: Dict[Tuple[int, int, int], Dict[str, str]] = {
    (0, 0, 0): {"hex": "#000000", "name": "black_background"},
    (175, 216, 248): {"hex": "#AFD8F8", "name": "light_blue_wall"},
    (246, 189, 15): {"hex": "#F6BD0F", "name": "yellow_shifted"},
    (139, 186, 0): {"hex": "#8BBA00", "name": "green_shifted"},
    (255, 142, 70): {"hex": "#FF8E46", "name": "orange_shifted"},
    (0, 142, 142): {"hex": "#008E8E", "name": "teal_shifted"},
    (214, 70, 70): {"hex": "#D64646", "name": "red_shifted"},
    (142, 70, 142): {"hex": "#8E468E", "name": "purple_shifted"},
}

DEFAULT_TOLERANCE: float = 35.0


@dataclass(frozen=True)
class ClassMapping:
    """Encodes RGB annotation masks into validated integer class IDs and back.

    Supported modes:
        - ``binary_wall`` (default): 1 output channel (BCEWithLogitsLoss/Dice),
          mapping ``(175, 216, 248)`` within ``tolerance`` to ``1`` (wall) and
          all other pixels to ``0`` (background).
        - ``multiclass_3``: 3 output classes (CrossEntropyLoss), mapping
          ``(0, 0, 0)`` -> ``0`` (background), ``(175, 216, 248)`` -> ``1`` (wall),
          and all other annotated non-black pixels -> ``2`` (interior_other).
        - ``custom``: explicit RGB-to-class-ID dictionary passed via
          ``ClassMapping.from_rgb_dict``.
    """

    mode: str = "binary_wall"
    tolerance: float = DEFAULT_TOLERANCE
    class_names: Dict[int, str] = field(default_factory=dict)
    color_map: Dict[int, Tuple[int, int, int]] = field(default_factory=dict)
    rgb_to_id: Dict[Tuple[int, int, int], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode == "binary_wall":
            if not self.class_names:
                object.__setattr__(self, "class_names", {0: "background", 1: "wall"})
            if not self.color_map:
                object.__setattr__(self, "color_map", {0: BACKGROUND_RGB, 1: WALL_RGB})
            if not self.rgb_to_id:
                object.__setattr__(
                    self, "rgb_to_id", {BACKGROUND_RGB: 0, WALL_RGB: 1}
                )
        elif self.mode == "multiclass_3":
            if not self.class_names:
                object.__setattr__(
                    self,
                    "class_names",
                    {0: "background", 1: "wall", 2: "interior_other"},
                )
            if not self.color_map:
                object.__setattr__(
                    self,
                    "color_map",
                    {0: BACKGROUND_RGB, 1: WALL_RGB, 2: (0, 142, 142)},
                )
            if not self.rgb_to_id:
                object.__setattr__(
                    self, "rgb_to_id", {BACKGROUND_RGB: 0, WALL_RGB: 1}
                )
        elif self.mode == "custom":
            if not self.rgb_to_id:
                raise ValueError("Custom ClassMapping requires non-empty rgb_to_id.")
            if not self.color_map:
                inv = {}
                for rgb, cid in self.rgb_to_id.items():
                    inv.setdefault(int(cid), tuple(int(c) for c in rgb))
                object.__setattr__(self, "color_map", inv)
            if not self.class_names:
                cids = sorted(set(int(v) for v in self.rgb_to_id.values()))
                object.__setattr__(
                    self, "class_names", {cid: f"class_{cid}" for cid in cids}
                )
        else:
            raise ValueError(
                f"Unsupported ClassMapping mode: {self.mode!r}. "
                "Expected 'binary_wall', 'multiclass_3', or 'custom'."
            )

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_output_channels(self) -> int:
        """Number of U-Net output logits channels (1 for binary, C for multiclass)."""
        if self.mode == "binary_wall":
            return 1
        return self.num_classes

    @classmethod
    def from_rgb_dict(
        cls,
        rgb_to_id: Mapping[Tuple[int, int, int], int],
        class_names: Optional[Mapping[int, str]] = None,
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> "ClassMapping":
        """Construct a custom ClassMapping from an explicit RGB -> class ID mapping."""
        norm_rgb: Dict[Tuple[int, int, int], int] = {
            (int(k[0]), int(k[1]), int(k[2])): int(v) for k, v in rgb_to_id.items()
        }
        names = (
            {int(k): str(v) for k, v in class_names.items()}
            if class_names is not None
            else {}
        )
        return cls(
            mode="custom",
            tolerance=float(tolerance),
            class_names=names,
            rgb_to_id=norm_rgb,
        )

    def encode_mask(
        self, rgb_mask: np.ndarray, tolerance: Optional[float] = None
    ) -> np.ndarray:
        """Convert an ``(H, W, 3)`` uint8 RGB mask into an ``(H, W)`` uint8 ID mask."""
        arr = np.asarray(rgb_mask)
        if arr.ndim == 2:
            # Already single-channel grayscale/binary mask
            if self.mode == "binary_wall":
                return (arr > 0).astype(np.uint8)
            return arr.astype(np.uint8)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Expected (H, W, 3) RGB mask, got shape {arr.shape}.")

        rgb = arr[:, :, :3].astype(np.int32)
        tol = float(self.tolerance if tolerance is None else tolerance)
        tol_sq = tol * tol

        if self.mode == "binary_wall":
            wall = np.array(WALL_RGB, dtype=np.int32)
            dist_sq = np.sum((rgb - wall) ** 2, axis=-1)
            return (dist_sq <= tol_sq).astype(np.uint8)

        if self.mode == "multiclass_3":
            bg = np.array(BACKGROUND_RGB, dtype=np.int32)
            wall = np.array(WALL_RGB, dtype=np.int32)
            dist_bg = np.sum((rgb - bg) ** 2, axis=-1)
            dist_wall = np.sum((rgb - wall) ** 2, axis=-1)

            out = np.full(rgb.shape[:2], 2, dtype=np.uint8)
            out[dist_bg <= tol_sq] = 0
            out[dist_wall <= tol_sq] = 1
            return out

        # Custom mode: nearest target RGB within tolerance; fallback to 0
        out = np.zeros(rgb.shape[:2], dtype=np.uint8)
        best_dist = np.full(rgb.shape[:2], tol_sq + 1.0, dtype=np.float64)
        for target_rgb, cid in self.rgb_to_id.items():
            t_arr = np.array(target_rgb, dtype=np.int32)
            dist_sq = np.sum((rgb - t_arr) ** 2, axis=-1).astype(np.float64)
            within = (dist_sq <= tol_sq) & (dist_sq < best_dist)
            out[within] = int(cid)
            best_dist[within] = dist_sq[within]
        return out

    def decode_mask(self, class_mask: np.ndarray) -> np.ndarray:
        """Convert an ``(H, W)`` integer class mask back to ``(H, W, 3)`` uint8 RGB."""
        mask = np.asarray(class_mask)
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[:, :, 0]
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D class mask, got shape {mask.shape}.")

        out = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
        for cid, rgb in self.color_map.items():
            out[mask == int(cid)] = np.array(rgb, dtype=np.uint8)
        return out

    def to_metadata(self) -> Dict[str, Any]:
        """Serialize mapping metadata for checkpoints and Anggota 3 inference/eval."""
        return {
            "mode": self.mode,
            "tolerance": self.tolerance,
            "num_classes": self.num_classes,
            "num_output_channels": self.num_output_channels,
            "class_names": dict(self.class_names),
            "color_map": {int(k): tuple(v) for k, v in self.color_map.items()},
        }


def get_class_mapping(
    spec: Optional[Union[ClassMapping, str, Mapping[Tuple[int, int, int], int]]] = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ClassMapping:
    """Resolve a ClassMapping from None, mode string, ClassMapping, or RGB dict."""
    if spec is None:
        return ClassMapping(mode="binary_wall", tolerance=tolerance)
    if isinstance(spec, ClassMapping):
        return spec
    if isinstance(spec, str):
        return ClassMapping(mode=spec, tolerance=tolerance)
    if isinstance(spec, Mapping):
        return ClassMapping.from_rgb_dict(spec, tolerance=tolerance)
    raise TypeError(f"Unsupported class_mapping specification: {type(spec).__name__}")
