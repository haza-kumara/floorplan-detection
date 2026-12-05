"""Unit and integration tests for Anggota 1 (Dataset Audit, Class Mapping, Preprocessing, Splits, DataLoader)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.audit_dataset import pair_image_mask_files
from src.data.class_mapping import (
    BACKGROUND_RGB,
    WALL_RGB,
    ClassMapping,
    get_class_mapping,
)
from src.data.dataloader import create_dataloaders
from src.data.dataset import FloorPlanDataset
from src.data.preprocessing import (
    preprocess_pair,
    resize_image,
    resize_mask,
    synchronized_augment,
)


def test_pairing_matches_all_121_raw_files():
    pairs, x_only, y_only = pair_image_mask_files("dataset/raw/X", "dataset/raw/Y")
    assert len(pairs) == 121
    assert x_only == []
    assert y_only == []
    first_x, first_y = pairs[0]
    assert first_x.name == "1.png"
    assert first_y.name == "1 (2).png"


def test_class_mapping_binary_and_multiclass_encoding_and_decode():
    mask = np.zeros((4, 4, 3), dtype=np.uint8)
    mask[0, :] = WALL_RGB  # exact wall
    mask[1, 0] = (176, 215, 247)  # anti-aliased near-wall within tolerance
    mask[2, :] = (0, 142, 142)  # teal room
    mask[3, :] = (255, 142, 70)  # orange room

    m_bin = ClassMapping(mode="binary_wall")
    assert m_bin.num_output_channels == 1
    assert m_bin.num_classes == 2
    enc_bin = m_bin.encode_mask(mask)
    assert enc_bin.dtype == np.uint8
    assert set(np.unique(enc_bin).tolist()).issubset({0, 1})
    assert np.all(enc_bin[0, :] == 1)
    assert enc_bin[1, 0] == 1
    assert np.all(enc_bin[2:, :] == 0)

    dec_bin = m_bin.decode_mask(enc_bin)
    assert dec_bin.shape == (4, 4, 3)
    assert np.all(dec_bin[0, 0] == np.array(WALL_RGB, dtype=np.uint8))
    assert np.all(dec_bin[2, 0] == np.array(BACKGROUND_RGB, dtype=np.uint8))

    m_mc3 = ClassMapping(mode="multiclass_3")
    assert m_mc3.num_output_channels == 3
    enc_mc3 = m_mc3.encode_mask(mask)
    assert set(np.unique(enc_mc3).tolist()) == {0, 1, 2}
    assert np.all(enc_mc3[0, :] == 1)
    assert np.all(enc_mc3[2, :] == 2)
    assert np.all(enc_mc3[3, :] == 2)
    assert np.all(enc_mc3[1, 1:] == 0)

    custom = get_class_mapping({BACKGROUND_RGB: 0, WALL_RGB: 1})
    assert custom.mode == "custom"
    assert custom.encode_mask(mask)[0, 0] == 1


def test_resize_mask_preserves_discrete_ids_nearest_neighbor():
    rng = np.random.default_rng(7)
    mask = rng.integers(0, 3, size=(64, 64), dtype=np.uint8)
    resized = resize_mask(mask, (32, 48))
    assert resized.shape == (32, 48)
    assert set(np.unique(resized).tolist()).issubset({0, 1, 2})

    img = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img_res = resize_image(img, (32, 48))
    assert img_res.shape == (32, 48, 3)
    assert img_res.dtype == np.uint8


def test_synchronized_augment_keeps_geometry_identical():
    # Asymmetric L-shaped pattern in both image and mask
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    msk = np.zeros((32, 32), dtype=np.uint8)
    img[2:10, 4:14, :] = 200
    msk[2:10, 4:14] = 1

    rng = np.random.default_rng(123)
    for _ in range(15):
        aug_i, aug_m = synchronized_augment(
            img,
            msk,
            rng=rng,
            hflip_p=0.5,
            vflip_p=0.5,
            rot90_p=0.5,
            brightness_p=0.0,
        )
        # Pixel positions where img > 0 must match msk == 1 identically
        assert np.array_equal(aug_i[:, :, 0] > 0, aug_m == 1)
        assert set(np.unique(aug_m).tolist()) == {0, 1}


def test_preprocess_pair_supports_L_RGB_RGBA_samples():
    # Verify real dataset samples work end-to-end (including RGBA/L if present)
    img_chw, mask_hw = preprocess_pair(
        "dataset/raw/X/1.png",
        "dataset/raw/Y/1 (2).png",
        class_mapping="binary_wall",
        image_size=(256, 256),
        augment=False,
    )
    assert img_chw.shape == (3, 256, 256)
    assert img_chw.dtype == np.float32
    assert 0.0 <= float(img_chw.min()) <= float(img_chw.max()) <= 1.0
    assert mask_hw.shape == (256, 256)
    assert set(np.unique(mask_hw).tolist()).issubset({0, 1})

    # Sample 100 is RGBA in raw dataset
    img_rgba, mask_rgba = preprocess_pair(
        "dataset/raw/X/100.png",
        "dataset/raw/Y/100 (2).png",
        class_mapping="multiclass_3",
        image_size=(256, 256),
        augment=False,
    )
    assert img_rgba.shape == (3, 256, 256)
    assert set(np.unique(mask_rgba).tolist()).issubset({0, 1, 2})


def test_splits_manifest_zero_leakage_and_full_coverage():
    split_path = Path("dataset/splits/splits.json")
    assert split_path.exists(), "Run `python -m src.data.split_dataset` first."
    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    train_ids = {r["sample_id"] for r in data["splits"]["train"]}
    val_ids = {r["sample_id"] for r in data["splits"]["val"]}
    test_ids = {r["sample_id"] for r in data["splits"]["test"]}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == 121


def test_floorplan_dataset_and_dataloaders_tensor_contracts():
    ds_bin = FloorPlanDataset(
        "dataset/raw/X",
        "dataset/raw/Y",
        class_mapping="binary_wall",
        image_size=(128, 128),
        file_pairs=[
            ("dataset/raw/X/1.png", "dataset/raw/Y/1 (2).png"),
            ("dataset/raw/X/10.png", "dataset/raw/Y/10 (2).png"),
        ],
    )
    assert len(ds_bin) == 2
    img, msk = ds_bin[0]
    assert img.shape == (3, 128, 128) and img.dtype == torch.float32
    assert msk.shape == (1, 128, 128) and msk.dtype == torch.float32
    assert set(torch.unique(msk).tolist()).issubset({0.0, 1.0})

    loaders = create_dataloaders(image_size=(128, 128), batch_size=2, num_workers=0)
    assert set(loaders.keys()) == {"train", "val", "test"}
    b_img, b_msk = next(iter(loaders["val"]))
    assert b_img.shape == (2, 3, 128, 128) and b_img.dtype == torch.float32
    assert b_msk.shape == (2, 1, 128, 128) and b_msk.dtype == torch.float32

    loaders_mc = create_dataloaders(
        class_mapping="multiclass_3", image_size=(128, 128), batch_size=2
    )
    mc_img, mc_msk = next(iter(loaders_mc["val"]))
    assert mc_img.shape == (2, 3, 128, 128)
    assert mc_msk.shape == (2, 128, 128) and mc_msk.dtype == torch.int64
    assert set(torch.unique(mc_msk).tolist()).issubset({0, 1, 2})
