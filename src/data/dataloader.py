"""PyTorch DataLoader factory for Train / Validation / Test splits (Anggota 1).

Usage:
    python -m src.data.dataloader
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader

from src.data.class_mapping import ClassMapping, get_class_mapping
from src.data.dataset import FloorPlanDataset


def load_split_pairs(
    split_json_path: Union[str, Path],
    split_name: str,
    root_dir: Union[str, Path] = ".",
) -> List[Tuple[Path, Path]]:
    """Load ``(image_path, mask_path)`` pairs for a given split from ``splits.json``."""
    manifest_path = Path(split_json_path)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest_path}. "
            "Run `python -m src.data.split_dataset` first."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    splits = payload.get("splits", {})
    if split_name not in splits:
        raise KeyError(
            f"Split {split_name!r} not found in {manifest_path}. "
            f"Available: {list(splits.keys())}"
        )

    root = Path(root_dir)
    pairs: List[Tuple[Path, Path]] = []
    for entry in splits[split_name]:
        img_p = Path(entry["image"])
        msk_p = Path(entry["mask"])
        if not img_p.is_absolute():
            img_p = root / img_p
        if not msk_p.is_absolute():
            msk_p = root / msk_p
        pairs.append((img_p, msk_p))
    return pairs


def create_dataloaders(
    image_dir: Union[str, Path] = "dataset/raw/X",
    mask_dir: Union[str, Path] = "dataset/raw/Y",
    split_json: Union[str, Path] = "dataset/splits/splits.json",
    class_mapping: Optional[
        Union[ClassMapping, str, Mapping[Tuple[int, int, int], int]]
    ] = "binary_wall",
    image_size: Tuple[int, int] = (256, 256),
    batch_size: int = 4,
    num_workers: int = 0,
    seed: int = 42,
    augment_train: bool = True,
    pin_memory: bool = False,
    root_dir: Union[str, Path] = ".",
) -> Dict[str, DataLoader]:
    """Build deterministic ``train``, ``val``, and ``test`` PyTorch DataLoaders."""
    mapping = get_class_mapping(class_mapping)

    train_pairs = load_split_pairs(split_json, "train", root_dir=root_dir)
    val_pairs = load_split_pairs(split_json, "val", root_dir=root_dir)
    test_pairs = load_split_pairs(split_json, "test", root_dir=root_dir)

    train_ds = FloorPlanDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        class_mapping=mapping,
        image_size=image_size,
        augment=augment_train,
        file_pairs=train_pairs,
        seed=seed,
    )
    val_ds = FloorPlanDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        class_mapping=mapping,
        image_size=image_size,
        augment=False,
        file_pairs=val_pairs,
        seed=seed,
    )
    test_ds = FloorPlanDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        class_mapping=mapping,
        image_size=image_size,
        augment=False,
        file_pairs=test_pairs,
        seed=seed,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator,
            drop_last=False,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
    }


if __name__ == "__main__":
    loaders = create_dataloaders()
    for split_name, loader in loaders.items():
        imgs, masks = next(iter(loader))
        uniq = torch.unique(masks).tolist()
        print(
            f"[{split_name}] samples={len(loader.dataset)}, "
            f"batch_img={tuple(imgs.shape)} {imgs.dtype} [{imgs.min():.3f}, {imgs.max():.3f}], "
            f"batch_mask={tuple(masks.shape)} {masks.dtype} unique={uniq}, "
            f"fg_ratio={float((masks > 0).float().mean()):.4f}"
        )
