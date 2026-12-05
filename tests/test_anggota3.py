"""Unit & integration tests for Anggota 3 (Inference, Evaluation, CLI, App).

Catatan: Model dummy di file ini HANYA untuk memverifikasi kebenaran kode
(shape, metrik, visualisasi, pipeline evaluasi) — bukan hasil training nyata.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.evaluate import analyze_failures, evaluate_dataloader, evaluate_pairs
from src.evaluation.metrics import calculate_metrics
from src.inference.predict import (
    colorize_mask,
    create_overlay,
    predict,
    predict_with_details,
    preprocess_image,
    visualize_prediction,
)


class _DummyBinaryModel:
    """Deterministic callable returning (B, 1, H, W) logits for testing."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        b, _, h, w = x.shape
        logits = np.full((b, 1, h, w), -4.0, dtype=np.float32)
        logits[:, :, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 4.0
        return logits


class _DummyMulticlassModel:
    """Deterministic callable returning (B, 3, H, W) logits for testing."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        b, _, h, w = x.shape
        logits = np.zeros((b, 3, h, w), dtype=np.float32)
        logits[:, 0, :, :] = 2.0  # default class 0
        logits[:, 1, : h // 2, : w // 2] = 5.0  # top-left class 1
        logits[:, 2, h // 2 :, w // 2 :] = 5.0  # bottom-right class 2
        return logits


def test_calculate_metrics_binary_exact():
    target = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=np.uint8)
    pred = np.array([[1, 0, 1, 0], [1, 0, 0, 0]], dtype=np.uint8)
    # TP=2, FP=1, FN=1, TN=4 -> Acc=6/8=0.75, Prec=2/3, Rec=2/3, F1=2/3, IoU=2/4=0.5, Dice=4/6=2/3
    m = calculate_metrics(pred, target, num_classes=2)
    assert m["task_type"] == "binary"
    assert m["counts"] == {"tp": 2, "fp": 1, "tn": 4, "fn": 1}
    assert np.isclose(m["pixel_accuracy"], 0.75, atol=1e-5)
    assert np.isclose(m["precision"], 2 / 3, atol=1e-5)
    assert np.isclose(m["recall"], 2 / 3, atol=1e-5)
    assert np.isclose(m["f1_score"], 2 / 3, atol=1e-5)
    assert np.isclose(m["iou"], 0.5, atol=1e-5)
    assert np.isclose(m["dice"], 2 / 3, atol=1e-5)


def test_calculate_metrics_multiclass_and_cm():
    target = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64)
    pred = np.array([[0, 1, 2], [0, 2, 2]], dtype=np.int64)
    m = calculate_metrics(
        pred,
        target,
        num_classes=3,
        class_names={0: "bg", 1: "wall", 2: "door"},
    )
    assert m["task_type"] == "multiclass"
    assert np.isclose(m["pixel_accuracy"], 5 / 6, atol=1e-5)
    assert np.asarray(m["confusion_matrix"]).shape == (3, 3)
    assert set(m["per_class"].keys()) == {"bg", "wall", "door"}


def test_calculate_metrics_shape_mismatch_raises():
    with pytest.raises(ValueError):
        calculate_metrics(np.zeros((8, 8)), np.zeros((16, 16)))


def test_preprocess_handles_gray_rgb_rgba():
    for img in [
        np.zeros((40, 60), dtype=np.uint8),
        np.zeros((40, 60, 3), dtype=np.uint8),
        np.zeros((40, 60, 4), dtype=np.uint8),
    ]:
        batch, orig = preprocess_image(img, image_size=(32, 32), in_channels=3)
        assert batch.shape == (1, 3, 32, 32)
        assert orig == (40, 60)


def test_predict_binary_and_multiclass():
    img = np.full((64, 80, 3), 200, dtype=np.uint8)

    pred_bin = predict(_DummyBinaryModel(), img, image_size=(32, 32))
    assert pred_bin.shape == (64, 80)
    assert set(np.unique(pred_bin)).issubset({0, 1})

    pred_mc, probs, meta = predict_with_details(_DummyMulticlassModel(), img, image_size=(32, 32))
    assert pred_mc.shape == (64, 80)
    assert probs.shape == (3, 32, 32)
    assert meta["task_type"] == "multiclass"
    assert set(np.unique(pred_mc)) == {0, 1, 2}


def test_visualize_prediction_saves_png(tmp_path: Path):
    img = np.full((64, 64, 3), 180, dtype=np.uint8)
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[16:48, 16:48] = 1
    pred = gt.copy()

    out_4panel = tmp_path / "vis_4panel.png"
    visualize_prediction(img, gt, pred, title="Test 4 Panel", save_path=out_4panel)
    assert out_4panel.exists() and out_4panel.stat().st_size > 0

    out_3panel = tmp_path / "vis_3panel.png"
    visualize_prediction(img, None, pred, title="Test 3 Panel", save_path=out_3panel)
    assert out_3panel.exists() and out_3panel.stat().st_size > 0

    overlay = create_overlay(img, pred)
    assert overlay.shape == (64, 64, 3)
    assert colorize_mask(pred).shape == (64, 64, 3)


def test_evaluate_pairs_and_dataloader(tmp_path: Path):
    model = _DummyBinaryModel()
    img = np.full((32, 32, 3), 220, dtype=np.uint8)
    gt_good = np.zeros((32, 32), dtype=np.uint8)
    gt_good[8:24, 8:24] = 1
    gt_bad = np.ones((32, 32), dtype=np.uint8)

    res = evaluate_pairs(
        model=model,
        pairs=[(img, gt_good, "good_1"), (img, gt_bad, "bad_1")],
        image_size=(32, 32),
        num_classes=2,
        output_dir=tmp_path / "eval_out",
    )
    assert res["summary"]["num_samples"] == 2
    assert res["failure_analysis"][0]["sample_id"] == "bad_1"
    assert Path(res["saved_files"]["summary_json"]).exists()
    assert Path(res["saved_files"]["per_sample_csv"]).exists()
    assert Path(res["saved_files"]["confusion_matrix_png"]).exists()

    # DataLoader integration check
    fake_loader = [
        (
            np.zeros((2, 3, 32, 32), dtype=np.float32),
            np.stack([gt_good, gt_bad], axis=0),
        )
    ]
    dl_res = evaluate_dataloader(model=model, dataloader=fake_loader, num_classes=2)
    assert dl_res["summary"]["num_samples"] == 2


def test_analyze_failures_diagnosis():
    samples = [
        {"sample_id": "a", "iou": 0.2, "dice": 0.3, "precision": 0.2, "recall": 0.9, "pixel_accuracy": 0.5},
        {"sample_id": "b", "iou": 0.4, "dice": 0.5, "precision": 0.9, "recall": 0.3, "pixel_accuracy": 0.7},
    ]
    failures = analyze_failures(samples, top_k=2)
    assert failures[0]["sample_id"] == "a"
    assert "Over-segmentation" in failures[0]["diagnosis"]
    assert "Under-segmentation" in failures[1]["diagnosis"]


def test_cmd_predict_uses_checkpoint_image_size(monkeypatch, tmp_path: Path):
    import argparse
    import main as cli

    seen = {}
    monkeypatch.setattr(
        cli,
        "load_checkpoint",
        lambda **_kwargs: (object(), {"in_channels": 3, "image_size": (128, 128)}),
    )
    monkeypatch.setattr(
        cli,
        "predict",
        lambda **kwargs: seen.update(kwargs) or np.zeros((8, 8), dtype=np.uint8),
    )
    monkeypatch.setattr(cli, "visualize_prediction", lambda **_kwargs: None)

    code = cli.cmd_predict(
        argparse.Namespace(
            checkpoint="unused.pth",
            image="unused.png",
            output=str(tmp_path / "prediction.png"),
            image_size=None,
            in_channels=None,
            num_classes=None,
            threshold=0.5,
        )
    )

    assert code == 0
    assert seen["image_size"] == (128, 128)


def test_cli_check_command():
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "main.py", "check"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["anggota_3_ready"]["predict.py"] is True
    assert payload["anggota_3_ready"]["metrics.py"] is True
    assert payload["anggota_3_ready"]["app.py"] is True
