"""PyTorch Dataset implementation for 2D Floorplan Segmentation (Anggota 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.audit_dataset import pair_image_mask_files
from src.data.class_mapping import ClassMapping, get_class_mapping
from src.data.preprocessing import preprocess_pair


class FloorPlanDataset(Dataset):
    """PyTorch Dataset yielding ``(image_tensor, mask_tensor)`` pairs.

    Cross-member interface (Section 6 of Master Prompt):
        ``FloorPlanDataset(image_dir, mask_dir, class_mapping)``
        ``__getitem__(index) -> (image, mask)``

    Tensor contract:
        - ``image``: ``torch.float32``, shape ``(3, H, W)``, normalized to ``[0.0, 1.0]``.
        - ``mask`` (``binary_wall`` mode): ``torch.float32``, shape ``(1, H, W)``, values ``{0.0, 1.0}``.
        - ``mask`` (multiclass mode): ``torch.int64``, shape ``(H, W)``, values ``{0, ..., C-1}``.
    """

    def __init__(
        self,
        image_dir: Union[str, Path],
        mask_dir: Union[str, Path],
        class_mapping: Optional[
            Union[ClassMapping, str, Mapping[Tuple[int, int, int], int]]
        ] = None,
        *,
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        file_pairs: Optional[Sequence[Tuple[Union[str, Path], Union[str, Path]]]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.class_mapping: ClassMapping = get_class_mapping(class_mapping)
        self.image_size: Tuple[int, int] = (int(image_size[0]), int(image_size[1]))
        self.augment: bool = bool(augment)
        self._rng = np.random.default_rng(seed)

        if file_pairs is not None:
            self.pairs = [(Path(x), Path(y)) for x, y in file_pairs]
        else:
            pairs, _, _ = pair_image_mask_files(self.image_dir, self.mask_dir)
            self.pairs = pairs

        if not self.pairs:
            raise ValueError(
                f"No image-mask pairs found in {self.image_dir} and {self.mask_dir}."
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def get_sample_info(self, index: int) -> Tuple[Path, Path, str]:
        img_path, msk_path = self.pairs[index]
        return img_path, msk_path, img_path.stem

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, msk_path = self.pairs[index]
        img_chw, mask_hw = preprocess_pair(
            image_path=img_path,
            mask_path=msk_path,
            class_mapping=self.class_mapping,
            image_size=self.image_size,
            augment=self.augment,
            rng=self._rng if self.augment else None,
        )

        image_tensor = torch.from_numpy(img_chw).to(dtype=torch.float32)

        if self.class_mapping.mode == "binary_wall":
            mask_tensor = torch.from_numpy(mask_hw[None, :, :]).to(dtype=torch.float32)
        else:
            mask_tensor = torch.from_numpy(mask_hw).to(dtype=torch.int64)

        return image_tensor, mask_tensor
