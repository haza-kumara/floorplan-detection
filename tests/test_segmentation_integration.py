"""Unit and integration tests for U-Net segmentation integration (`src/segmentation`).

Catatan: Model PyTorch ringan pada file test ini hanya digunakan untuk memverifikasi
kontrak pipeline integrasi, konsistensi preprocessing, resolusi output, penanganan error,
dan utilitas koreksi manual — bukan klaim performa model terlatih.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.segmentation import (
    CheckpointNotFoundError,
    FloorplanSegmenter,
    InvalidCheckpointError,
    InvalidFloorplanImageError,
    InvalidModelOutputError,
    ModelArchitectureUnavailableError,
    apply_brush_stroke,
    apply_correction_mask,
    apply_morphological_cleanup,
    apply_region_correction,
    clear_model_cache,
    export_inspection_bundle,
    load_corrected_mask,
    predict_floorplan,
    preprocess_for_unet,
    rethreshold_probability,
    validate_and_load_rgb,
)


class _DummyTorchUNet(nn.Module):
    """Minimal PyTorch nn.Module returning raw 1-channel logits (B, 1, H, W)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        with torch.no_grad():
            self.conv.weight.fill_(-1.5)
            self.conv.bias.fill_(2.5)  # Dark lines -> high positive logits; white bg -> negative

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _NaNLogitsModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), float("nan"))


def test_predict_floorplan_end_to_end_restores_original_resolution():
    model = _DummyTorchUNet(in_channels=3, num_classes=1)
    # Non-square high-res synthetic floorplan (H=480, W=720)
    img = np.full((480, 720, 3), 255, dtype=np.uint8)
    img[100:140, 120:600, :] = 0  # black wall bar

    res = predict_floorplan(
        image=img,
        model=model,
        image_size=(256, 256),
        threshold=0.5,
        generate_visualization=True,
    )

    assert set(res.keys()) == {"mask", "probability", "overlay", "visualization", "metadata"}
    assert res["mask"].shape == (480, 720)
    assert res["mask"].dtype == np.uint8
    assert set(np.unique(res["mask"]).tolist()) == {0, 1}

    assert res["probability"].shape == (480, 720)
    assert res["probability"].dtype == np.float32
    assert 0.0 <= float(res["probability"].min()) <= float(res["probability"].max()) <= 1.0

    assert res["overlay"].shape == (480, 720, 3)
    assert res["overlay"].dtype == np.uint8
    assert isinstance(res["visualization"], matplotlib.figure.Figure)

    # Dark wall region must be predicted as wall (1), white region as background (0)
    assert res["mask"][120, 300] == 1
    assert res["mask"][10, 10] == 0

    # Geometry warning and accuracy disclaimer must be present
    meta = res["metadata"]
    assert meta["original_size"] == (480, 720)
    assert meta["inference_size"] == (256, 256)
    assert "BUKAN luas permukaan vertikal" in meta["geometry_note"]
    assert "tidak diklaim akurat 100%" in meta["disclaimer"]


def test_predict_floorplan_on_real_dataset_x_sample():
    sample_x = Path("dataset/raw/X/1.png")
    if not sample_x.exists():
        pytest.skip("dataset/raw/X/1.png tidak tersedia")

    with Image.open(sample_x) as im:
        orig_w, orig_h = im.size

    model = _DummyTorchUNet(in_channels=3, num_classes=1)
    res = predict_floorplan(sample_x, model=model, image_size=(256, 256))
    assert res["mask"].shape == (orig_h, orig_w)
    assert res["probability"].shape == (orig_h, orig_w)
    assert res["overlay"].shape == (orig_h, orig_w, 3)


def test_rgba_composited_onto_white_consistent_with_training(tmp_path: Path):
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[:, :, :3] = 0
    rgba[:, :, 3] = 0  # fully transparent background
    rgba[10:20, 10:20, :] = [0, 0, 0, 255]  # opaque black wall

    p = tmp_path / "transparent_plan.png"
    Image.fromarray(rgba, mode="RGBA").save(p)

    rgb = validate_and_load_rgb(p)
    assert np.all(rgb[0, 0] == np.array([255, 255, 255], dtype=np.uint8))
    assert np.all(rgb[15, 15] == np.array([0, 0, 0], dtype=np.uint8))

    tensor = preprocess_for_unet(rgb, image_size=(64, 64), in_channels=3)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) == pytest.approx(0.0, abs=1e-5)
    assert float(tensor.max()) == pytest.approx(1.0, abs=1e-5)


def test_checkpoint_loading_caching_and_segmenter(tmp_path: Path):
    clear_model_cache()
    ckpt_path = tmp_path / "best_model.pth"
    dummy = _DummyTorchUNet(in_channels=3, num_classes=1)
    torch.save(
        {
            "model_state_dict": dummy.state_dict(),
            "in_channels": 3,
            "num_classes": 1,
            "image_size": (128, 128),
            "class_names": {0: "background", 1: "wall"},
        },
        ckpt_path,
    )

    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    img[60:80, 50:250, :] = 0

    res = predict_floorplan(
        image=img,
        checkpoint_path=ckpt_path,
        model_cls=_DummyTorchUNet,
        device="cpu",
    )
    assert res["metadata"]["inference_size"] == (128, 128)
    assert res["mask"].shape == (200, 300)

    segmenter = FloorplanSegmenter(
        checkpoint_path=ckpt_path,
        model_cls=_DummyTorchUNet,
        device="cpu",
    )
    res2 = segmenter.predict(img)
    assert np.array_equal(res["mask"], res2["mask"])
    clear_model_cache()


def test_error_handling_for_invalid_inputs_and_checkpoints(tmp_path: Path, monkeypatch):
    model = _DummyTorchUNet()
    valid_img = np.full((64, 64, 3), 255, dtype=np.uint8)

    with pytest.raises(InvalidFloorplanImageError):
        predict_floorplan(None, model=model)  # type: ignore[arg-type]

    with pytest.raises(InvalidFloorplanImageError):
        predict_floorplan(tmp_path / "missing.png", model=model)

    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_text("not-an-image", encoding="utf-8")
    with pytest.raises(InvalidFloorplanImageError):
        predict_floorplan(corrupt_img, model=model)

    with pytest.raises(InvalidFloorplanImageError):
        predict_floorplan(np.zeros((8, 8, 3), dtype=np.uint8), model=model)

    with pytest.raises(InvalidFloorplanImageError):
        predict_floorplan(np.full((64, 64, 3), np.nan, dtype=np.float32), model=model)

    with pytest.raises(CheckpointNotFoundError):
        predict_floorplan(valid_img, checkpoint_path=tmp_path / "nonexistent.pth")

    corrupt_ckpt = tmp_path / "bad_ckpt.pth"
    corrupt_ckpt.write_bytes(b"corrupted")
    with pytest.raises(InvalidCheckpointError):
        predict_floorplan(valid_img, checkpoint_path=corrupt_ckpt, model_cls=_DummyTorchUNet)

    # Valid checkpoint whose state_dict does not match the real UNet -> InvalidCheckpointError
    valid_ckpt = tmp_path / "valid.pth"
    torch.save({"model_state_dict": model.state_dict(), "in_channels": 3, "num_classes": 1}, valid_ckpt)
    with pytest.raises(InvalidCheckpointError):
        predict_floorplan(valid_img, checkpoint_path=valid_ckpt, use_cache=False)

    # Simulate src.models.unet being unavailable when model_cls is omitted
    import importlib

    predict_module = importlib.import_module("src.inference.predict")

    def _raise_import_error():
        raise ImportError("simulated missing src.models.unet")

    monkeypatch.setattr(predict_module, "_try_import_unet", _raise_import_error)
    with pytest.raises(ModelArchitectureUnavailableError):
        predict_floorplan(valid_img, checkpoint_path=valid_ckpt, use_cache=False)
    monkeypatch.undo()

    with pytest.raises(ValueError):
        predict_floorplan(valid_img, model=model, threshold=1.5)

    with pytest.raises(ValueError):
        predict_floorplan(valid_img, model=model, alpha=-0.1)

    with pytest.raises(InvalidModelOutputError):
        predict_floorplan(valid_img, model=_NaNLogitsModel())


def test_manual_correction_and_inspection_bundle_roundtrip(tmp_path: Path):
    model = _DummyTorchUNet()
    img = np.full((120, 160, 3), 255, dtype=np.uint8)
    img[40:55, 20:140, :] = 0

    segmenter = FloorplanSegmenter(model=model, image_size=(128, 128))
    res = segmenter.predict(img, generate_visualization=True)

    # 1. Threshold adjustment
    strict_mask = rethreshold_probability(res["probability"], threshold=0.8)
    assert strict_mask.shape == (120, 160)

    # 2. Brush add & region erase
    brushed = apply_brush_stroke(res["mask"], points=[(10, 10), (30, 10)], radius=3, value=1)
    assert brushed[10, 20] == 1
    erased = apply_region_correction(brushed, bbox=(0, 0, 35, 20), value=0)
    assert erased[10, 20] == 0

    # 3. Add/remove layer combination
    add_layer = np.zeros((120, 160), dtype=np.uint8)
    add_layer[90:100, 90:100] = 1
    rem_layer = np.zeros((120, 160), dtype=np.uint8)
    rem_layer[95:100, 95:100] = 1
    combined = apply_correction_mask(res["mask"], add_mask=add_layer, remove_mask=rem_layer)
    assert combined[91, 91] == 1
    assert combined[97, 97] == 0

    # 4. Morphological cleanup removes small 2x2 speck
    noisy = combined.copy()
    noisy[5:7, 5:7] = 1
    cleaned = apply_morphological_cleanup(noisy, min_component_pixels=20)
    assert cleaned[5, 5] == 0
    assert cleaned[47, 80] == 1

    # 5. Stateful correct_mask helper
    corrected_res = segmenter.correct_mask(
        img,
        res,
        brush_strokes=[{"points": [(10, 110), (40, 110)], "radius": 2, "value": 1}],
        min_component_pixels=10,
    )
    assert corrected_res["metadata"]["manually_corrected"] is True
    assert corrected_res["mask"][110, 25] == 1

    # 6. Export inspection bundle and reload mask
    saved = export_inspection_bundle(res, output_dir=tmp_path / "inspect", prefix="plan1")
    for key in ("mask", "probability", "overlay", "visualization", "metadata"):
        assert saved[key].exists()

    reloaded = load_corrected_mask(saved["mask"])
    assert np.array_equal(reloaded, res["mask"])
