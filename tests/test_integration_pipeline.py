"""End-to-end integration tests across inference, evaluation, segmentation, material estimation, and RAB."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.preprocessing import load_rgb_image
from src.estimation.wall_materials import WallMeasurementInput, estimate_wall_materials
from src.evaluation.evaluate import evaluate_dataloader, sweep_thresholds
from src.inference.predict import load_checkpoint, load_image, predict
from src.rab import (
    DEFAULT_PRICES_PATH,
    MaterialPriceDatabase,
    build_rab_items_from_estimation,
    calculate_rab,
    estimate_rab_from_wall_measurement,
    parse_estimation_json,
)
from src.segmentation import predict_floorplan

REPO_ROOT = Path(__file__).resolve().parents[1]
PRICES_CSV = REPO_ROOT / DEFAULT_PRICES_PATH
CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "best_model.pth"
SPLITS_PATH = REPO_ROOT / "dataset" / "splits" / "splits.json"


def test_load_image_rgba_matches_training_white_composite(tmp_path: Path):
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    # Semi-transparent blue square on fully transparent background
    rgba[8:24, 8:24] = [0, 100, 200, 128]
    png_path = tmp_path / "rgba_sample.png"
    Image.fromarray(rgba, mode="RGBA").save(png_path)

    from_predict = load_image(png_path)
    from_training = load_rgb_image(png_path)
    assert np.array_equal(from_predict, from_training)
    # Transparent border must be white (255, 255, 255), not black
    assert tuple(from_predict[0, 0]) == (255, 255, 255)


def test_real_wall_material_estimation_integrates_with_rab_unit_conversion():
    db = MaterialPriceDatabase.from_csv(PRICES_CSV)
    params = WallMeasurementInput(
        total_wall_length_m=10.0,
        wall_height_m=3.0,
        wall_thickness_m=0.12,
        opening_area_m2=5.0,
        wall_type="red_brick",
        finish_sides=2,
    )
    est = estimate_wall_materials(params)
    rab_items, assumptions, _ = build_rab_items_from_estimation(est, price_db=db)
    rab = calculate_rab(rab_items, assumptions=assumptions)

    assert len(rab["items"]) == 7
    by_name = {item["uraian_material"]: item for item in rab["items"]}

    assert by_name["Bata merah"]["unit_price"] == pytest.approx(1000.0)
    assert by_name["Semen mortar"]["satuan"] == "kg"
    assert by_name["Semen mortar"]["unit_price"] == pytest.approx(70000.0 / 50.0)
    assert by_name["Semen plester"]["unit_price"] == pytest.approx(70000.0 / 50.0)
    assert by_name["Pasir mortar"]["unit_price"] == pytest.approx(300000.0)
    assert by_name["Pasir plester"]["unit_price"] == pytest.approx(300000.0)
    assert by_name["Acian"]["satuan"] == "kg"
    assert by_name["Acian"]["unit_price"] == pytest.approx(90000.0 / 40.0)
    assert by_name["Cat"]["unit_price"] == pytest.approx(60000.0)

    # Quantities from estimate_wall_materials must remain untouched
    est_qty_by_name = {m["name"]: m["quantity"] for m in est["materials"]["items"]}
    for name, expected_qty in est_qty_by_name.items():
        assert by_name[name]["quantity"] == pytest.approx(expected_qty)

    expected_total = sum(i["quantity"] * i["unit_price"] for i in rab["items"])
    assert rab["summary"]["total_cost"] == pytest.approx(expected_total)


def test_incompatible_unit_sets_zero_price_and_warning_status():
    db = MaterialPriceDatabase.from_csv(PRICES_CSV)
    items, assumptions, _ = build_rab_items_from_estimation(
        {"materials": {"items": [{"name": "Pasir", "quantity": 100.0, "unit": "kg"}]}},
        price_db=db,
    )
    assert len(items) == 1
    assert items[0]["unit_price"] == 0.0
    assert "SATUAN TIDAK COCOK" in items[0]["status_harga"]
    assert any("satuan tidak cocok" in a.lower() for a in assumptions)


def test_estimate_rab_from_wall_measurement_validates_inputs():
    with pytest.raises(ValueError):
        estimate_rab_from_wall_measurement(
            measurement={
                "total_wall_length_m": 0.0,
                "wall_height_m": 3.0,
                "wall_thickness_m": 0.12,
            },
            price_db=MaterialPriceDatabase.from_csv(PRICES_CSV),
        )


def test_parse_estimation_json_supports_nested_materials_items():
    raw = json.dumps(
        {
            "measurement": {"net_wall_area_m2": 25.0},
            "materials": {
                "items": [
                    {"name": "Bata merah", "quantity": 1925.0, "unit": "buah"},
                    {"name": "Cat", "quantity": 6.6, "unit": "liter"},
                ]
            },
            "assumptions": {"wall_type": "red_brick"},
        }
    )
    parsed = parse_estimation_json(raw)
    assert len(parsed["materials"]["items"]) == 2


def test_evaluate_dataloader_sample_ids_and_sweep_thresholds():
    class _ConstantLogitModel:
        def __call__(self, x: np.ndarray) -> np.ndarray:
            b, _, h, w = x.shape
            logits = np.full((b, 1, h, w), -2.0, dtype=np.float32)
            # Top half has prob ~0.88 (logit +2.0), bottom half ~0.12
            logits[:, :, : h // 2, :] = 2.0
            return logits

    gt = np.zeros((16, 16), dtype=np.uint8)
    gt[:8, :] = 1
    loader = [
        (
            np.zeros((2, 3, 16, 16), dtype=np.float32),
            np.stack([gt, gt], axis=0),
        )
    ]

    eval_res = evaluate_dataloader(
        model=_ConstantLogitModel(),
        dataloader=loader,
        num_classes=2,
        threshold=0.5,
        sample_ids=["denah_a", "denah_b"],
    )
    assert [s["sample_id"] for s in eval_res["per_sample"]] == ["denah_a", "denah_b"]

    sweep = sweep_thresholds(
        model=_ConstantLogitModel(),
        dataloader=loader,
        thresholds=[0.1, 0.5, 0.95],
    )
    assert sweep["best_threshold_by_mean_iou"] == pytest.approx(0.5)
    by_t = {r["threshold"]: r for r in sweep["results"]}
    assert by_t[0.5]["mean_iou"] == pytest.approx(1.0, abs=1e-5)
    assert by_t[0.95]["mean_iou"] == pytest.approx(0.0, abs=1e-5)


def test_real_checkpoint_inference_and_segmentation_integrator():
    pytest.importorskip("torch")
    if not CHECKPOINT_PATH.exists() or not SPLITS_PATH.exists():
        pytest.skip("Real checkpoint or splits.json not present")

    model, meta = load_checkpoint(CHECKPOINT_PATH, device="cpu")
    assert int(meta["num_classes"]) == 1
    assert tuple(meta["image_size"]) == (128, 128)

    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)["splits"]
    first_test_img = REPO_ROOT / splits["test"][0]["image"]
    orig_rgb = load_image(first_test_img)

    pred_mask = predict(
        model=model,
        image=first_test_img,
        image_size=tuple(meta["image_size"]),
        in_channels=int(meta["in_channels"]),
        threshold=0.5,
        restore_original_size=True,
        device="cpu",
    )
    assert pred_mask.shape == orig_rgb.shape[:2]
    assert set(np.unique(pred_mask)).issubset({0, 1})

    seg_res = predict_floorplan(
        image=first_test_img,
        checkpoint_path=CHECKPOINT_PATH,
        threshold=0.5,
        device="cpu",
    )
    assert seg_res["mask"].shape == orig_rgb.shape[:2]
    assert set(np.unique(seg_res["mask"])).issubset({0, 1})
