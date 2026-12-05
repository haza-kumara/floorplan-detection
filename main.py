"""CLI Entrypoint — U-Net Semantic Segmentation pada Denah Arsitektur 2D.

Subcommands:
    python main.py check
    python main.py predict --checkpoint checkpoints/best_model.pth --image <path> --output <path>
    python main.py evaluate --checkpoint checkpoints/best_model.pth --image-dir <dir> --mask-dir <dir> --output-dir results/predictions
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.evaluation.evaluate import evaluate_directory
from src.inference.predict import (
    TORCH_AVAILABLE,
    load_checkpoint,
    predict,
    visualize_prediction,
)


def cmd_check(_args: argparse.Namespace) -> int:
    """Verify environment readiness, repository structure, and cross-member integration."""
    root = Path(".")
    checks = {
        "python_version": sys.version.split()[0],
        "torch_installed": TORCH_AVAILABLE,
        "directories": {
            "src/inference": (root / "src/inference").is_dir(),
            "src/evaluation": (root / "src/evaluation").is_dir(),
            "checkpoints": (root / "checkpoints").is_dir(),
            "results/predictions": (root / "results/predictions").is_dir(),
            "results/visualizations": (root / "results/visualizations").is_dir(),
            "docs": (root / "docs").is_dir(),
        },
        "anggota_1_ready": {
            "audit_dataset.py": (root / "src/data/audit_dataset.py").exists(),
            "class_mapping.py": (root / "src/data/class_mapping.py").exists(),
            "dataset.py": (root / "src/data/dataset.py").exists(),
            "dataloader.py": (root / "src/data/dataloader.py").exists(),
        },
        "anggota_2_ready": {
            "unet.py": (root / "src/models/unet.py").exists(),
            "train.py": (root / "src/training/train.py").exists(),
            "best_model.pth": (root / "checkpoints/best_model.pth").exists(),
        },
        "anggota_3_ready": {
            "predict.py": (root / "src/inference/predict.py").exists(),
            "metrics.py": (root / "src/evaluation/metrics.py").exists(),
            "evaluate.py": (root / "src/evaluation/evaluate.py").exists(),
            "app.py": (root / "app.py").exists(),
            "main.py": (root / "main.py").exists(),
        },
    }
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Run single-image inference and save visualization."""
    model, meta = load_checkpoint(
        checkpoint_path=args.checkpoint,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
    )
    saved_size = meta.get("image_size", (256, 256))
    image_size = tuple(saved_size) if args.image_size is None else (args.image_size, args.image_size)
    pred_mask = predict(
        model=model,
        image=args.image,
        image_size=image_size,
        in_channels=int(meta.get("in_channels", 3)),
        threshold=args.threshold,
        restore_original_size=True,
    )
    out_path = Path(args.output)
    visualize_prediction(
        image=args.image,
        target=None,
        prediction=pred_mask,
        class_names=meta.get("class_names"),
        color_map=meta.get("color_map"),
        title=f"Prediction: {Path(args.image).name}",
        save_path=out_path,
        show=False,
    )
    print(f"Visualisasi prediksi tersimpan di: {out_path}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Run batch evaluation on a directory of images and encoded masks."""
    model, meta = load_checkpoint(
        checkpoint_path=args.checkpoint,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
    )
    eff_num_classes = int(meta.get("num_classes", 1))
    result = evaluate_directory(
        model=model,
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        image_size=(args.image_size, args.image_size),
        in_channels=int(meta.get("in_channels", 3)),
        num_classes=2 if eff_num_classes == 1 else eff_num_classes,
        threshold=args.threshold,
        class_names=meta.get("class_names"),
        color_map=meta.get("color_map"),
        output_dir=args.output_dir,
        max_visualizations=args.max_vis,
    )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Floorplan 2D Semantic Segmentation (U-Net) — CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Cek kesiapan environment & integrasi tim")
    p_check.set_defaults(func=cmd_check)

    p_pred = sub.add_parser("predict", help="Jalankan inferensi pada 1 gambar denah")
    p_pred.add_argument("--checkpoint", required=True, help="Path ke checkpoints/best_model.pth")
    p_pred.add_argument("--image", required=True, help="Path ke gambar denah input")
    p_pred.add_argument(
        "--output",
        default="results/predictions/prediction.png",
        help="Path output visualisasi PNG",
    )
    p_pred.add_argument("--image-size", type=int, default=None, help="Override ukuran input checkpoint")
    p_pred.add_argument("--in-channels", type=int, default=None)
    p_pred.add_argument("--num-classes", type=int, default=None)
    p_pred.add_argument("--threshold", type=float, default=0.5)
    p_pred.set_defaults(func=cmd_predict)

    p_eval = sub.add_parser("evaluate", help="Jalankan evaluasi batch pada test set")
    p_eval.add_argument("--checkpoint", required=True, help="Path ke checkpoints/best_model.pth")
    p_eval.add_argument("--image-dir", required=True, help="Direktori gambar input")
    p_eval.add_argument("--mask-dir", required=True, help="Direktori ground truth mask (integer)")
    p_eval.add_argument("--output-dir", default="results/predictions")
    p_eval.add_argument("--image-size", type=int, default=256)
    p_eval.add_argument("--in-channels", type=int, default=None)
    p_eval.add_argument("--num-classes", type=int, default=None)
    p_eval.add_argument("--threshold", type=float, default=0.5)
    p_eval.add_argument("--max-vis", type=int, default=10)
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
