"""CLI Entrypoint — U-Net Semantic Segmentation & Material RAB Prototype.

Subcommands:
    python main.py check
    python main.py predict --checkpoint checkpoints/best_model.pth --image <path> --output <path>
    python main.py evaluate --checkpoint checkpoints/best_model.pth --split test --threshold 0.5 --output-dir results/predictions
    python main.py tune-threshold --checkpoint checkpoints/best_model.pth --split val --output-dir results/predictions/threshold_sweep
    python main.py integrate --checkpoint checkpoints/best_model.pth --image <path> --wall-length 40 --output-dir results/integration
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from src.evaluation.evaluate import (
    evaluate_dataloader,
    evaluate_directory,
    plot_threshold_sweep,
    sweep_thresholds,
)
from src.inference.predict import (
    TORCH_AVAILABLE,
    load_checkpoint,
    predict,
    visualize_prediction,
)


def cmd_check(_args: argparse.Namespace) -> int:
    """Verify environment readiness, repository structure, and module integration."""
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
        "segmentation_ready": {
            "integrator.py": (root / "src/segmentation/integrator.py").exists(),
            "validation.py": (root / "src/segmentation/validation.py").exists(),
            "correction.py": (root / "src/segmentation/correction.py").exists(),
        },
        "material_estimation_ready": {
            "wall_materials.py": (root / "src/estimation/wall_materials.py").exists(),
        },
        "rab_ready": {
            "material_prices.csv": (root / "data/material_prices.csv").exists(),
            "price_database.py": (root / "src/rab/price_database.py").exists(),
            "calculator.py": (root / "src/rab/calculator.py").exists(),
            "integration.py": (root / "src/rab/integration.py").exists(),
            "ui.py": (root / "src/rab/ui.py").exists(),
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
    """Run batch evaluation on a dataset split or a directory of images and masks."""
    model, meta = load_checkpoint(
        checkpoint_path=args.checkpoint,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
    )
    saved_size = meta.get("image_size", (256, 256))
    image_size = tuple(saved_size) if args.image_size is None else (args.image_size, args.image_size)
    eff_num_classes = int(meta.get("num_classes", 1))
    mapping_mode = (
        meta.get("class_mapping", {}).get("mode", "binary_wall")
        if isinstance(meta.get("class_mapping"), dict)
        else "binary_wall"
    )

    if args.split is not None:
        from src.data import ClassMapping, create_dataloaders

        mapping = ClassMapping(mode=mapping_mode)
        loaders = create_dataloaders(
            class_mapping=mapping,
            image_size=image_size,
            batch_size=args.batch_size,
            augment_train=False,
            seed=42,
        )
        loader = loaders[args.split]
        # val & test DataLoaders use shuffle=False; train uses shuffle=True
        sample_ids: Optional[List[str]] = (
            [Path(x).stem for x, _ in loader.dataset.pairs]
            if args.split in ("val", "test") and hasattr(loader.dataset, "pairs")
            else None
        )
        result = evaluate_dataloader(
            model=model,
            dataloader=loader,
            num_classes=2 if eff_num_classes == 1 else eff_num_classes,
            threshold=args.threshold,
            class_names=meta.get("class_names"),
            color_map=meta.get("color_map"),
            output_dir=args.output_dir,
            max_visualizations=args.max_vis,
            sample_ids=sample_ids,
        )
    else:
        if not args.image_dir or not args.mask_dir:
            raise ValueError(
                "Berikan `--split {train,val,test}` ATAU keduanya `--image-dir` dan `--mask-dir`."
            )
        mask_loader = None
        if not args.encoded_masks:
            from src.data import ClassMapping, load_rgb_mask

            mapping = ClassMapping(mode=mapping_mode)
            mask_loader = lambda p: mapping.encode_mask(load_rgb_mask(p))

        result = evaluate_directory(
            model=model,
            image_dir=args.image_dir,
            mask_dir=args.mask_dir,
            mask_loader=mask_loader,
            image_size=image_size,
            in_channels=int(meta.get("in_channels", 3)),
            num_classes=2 if eff_num_classes == 1 else eff_num_classes,
            threshold=args.threshold,
            class_names=meta.get("class_names"),
            color_map=meta.get("color_map"),
            output_dir=args.output_dir,
            max_visualizations=args.max_vis,
        )

    # Enrich saved evaluation_summary.json with run_config
    summary_json_path = Path(args.output_dir) / "evaluation_summary.json"
    if summary_json_path.exists():
        with open(summary_json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["run_config"] = {
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "threshold": float(args.threshold),
            "image_size": list(image_size),
        }
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    return 0


def cmd_tune_threshold(args: argparse.Namespace) -> int:
    """Sweep probability thresholds on train/val split (test split forbidden for tuning)."""
    from src.data import ClassMapping, create_dataloaders

    model, meta = load_checkpoint(checkpoint_path=args.checkpoint)
    saved_size = meta.get("image_size", (256, 256))
    image_size = (int(saved_size[0]), int(saved_size[1]))
    mapping_mode = (
        meta.get("class_mapping", {}).get("mode", "binary_wall")
        if isinstance(meta.get("class_mapping"), dict)
        else "binary_wall"
    )
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    loaders = create_dataloaders(
        class_mapping=ClassMapping(mode=mapping_mode),
        image_size=image_size,
        batch_size=args.batch_size,
        augment_train=False,
        seed=42,
    )
    sweep_res = sweep_thresholds(
        model=model,
        dataloader=loaders[args.split],
        thresholds=thresholds,
    )
    sweep_res["run_config"] = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "image_size": list(image_size),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "threshold_sweep.json"
    png_path = out_dir / "threshold_sweep.png"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sweep_res, f, indent=2, ensure_ascii=False)
    plot_threshold_sweep(
        sweep_res,
        save_path=png_path,
        title=f"Threshold Sweep ({args.split} split)",
    )
    print(
        json.dumps(
            {
                "best_threshold_by_mean_iou": sweep_res["best_threshold_by_mean_iou"],
                "best_metrics": sweep_res["best_metrics"],
                "saved_json": str(json_path),
                "saved_png": str(png_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_integrate(args: argparse.Namespace) -> int:
    """Run end-to-end integration: U-Net segmentation + manual wall material estimation + RAB."""
    from src.rab import (
        ILLUSTRATIVE_PRICE_DISCLAIMER,
        estimate_rab_from_wall_measurement,
        export_rab_to_csv,
    )
    from src.segmentation import (
        ACCURACY_DISCLAIMER,
        GEOMETRY_WARNING,
        predict_floorplan,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seg_vis_path = out_dir / "segmentation.png"
    overlay_path = out_dir / "overlay.png"
    rab_csv_path = out_dir / "rab.csv"
    summary_path = out_dir / "integration_summary.json"

    seg_res = predict_floorplan(
        image=args.image,
        checkpoint_path=args.checkpoint,
        threshold=args.threshold,
        generate_visualization=True,
        visualization_save_path=seg_vis_path,
    )
    Image.fromarray(seg_res["overlay"]).save(overlay_path)

    est_bundle = estimate_rab_from_wall_measurement(
        measurement={
            "total_wall_length_m": float(args.wall_length),
            "wall_height_m": float(args.wall_height),
            "wall_thickness_m": float(args.wall_thickness),
            "opening_area_m2": float(args.opening_area),
            "wall_type": "red_brick",
            "finish_sides": int(args.finish_sides),
        },
        coefficients={"waste_factor": float(args.waste_factor)},
    )
    export_rab_to_csv(est_bundle["rab"], output_path=rab_csv_path)

    # Filter out any non-JSON-serializable values in segmentation metadata
    seg_meta_clean: Dict[str, Any] = {}
    for k, v in seg_res["metadata"].items():
        try:
            json.dumps(v)
            seg_meta_clean[k] = v
        except TypeError:
            seg_meta_clean[k] = str(v)

    summary_payload = {
        "segmentation": seg_meta_clean,
        "measurement": est_bundle["estimation"]["measurement"],
        "materials": est_bundle["estimation"]["materials"],
        "rab_summary": est_bundle["rab"]["summary"],
        "excluded_cost_components": est_bundle["rab"]["excluded_cost_components"],
        "assumptions": est_bundle["rab"]["assumptions"],
        "disclaimers": {
            "geometry_warning": GEOMETRY_WARNING,
            "accuracy_disclaimer": ACCURACY_DISCLAIMER,
            "illustrative_price_disclaimer": ILLUSTRATIVE_PRICE_DISCLAIMER,
        },
        "artifacts": {
            "segmentation_png": str(seg_vis_path),
            "overlay_png": str(overlay_path),
            "rab_csv": str(rab_csv_path),
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print(
        json.dumps(
            {
                "wall_pixel_ratio": seg_meta_clean.get("wall_pixel_ratio"),
                "measurement": summary_payload["measurement"],
                "total_material_cost": summary_payload["rab_summary"]["total_material_cost"],
                "artifacts": summary_payload["artifacts"],
                "summary_json": str(summary_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Floorplan 2D Semantic Segmentation (U-Net) & Material RAB — CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Cek kesiapan environment & integrasi modul")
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

    p_eval = sub.add_parser("evaluate", help="Jalankan evaluasi batch pada split atau direktori")
    p_eval.add_argument("--checkpoint", required=True, help="Path ke checkpoints/best_model.pth")
    p_eval.add_argument("--split", choices=["train", "val", "test"], default=None)
    p_eval.add_argument("--image-dir", default=None, help="Direktori gambar input")
    p_eval.add_argument("--mask-dir", default=None, help="Direktori ground truth mask")
    p_eval.add_argument(
        "--encoded-masks",
        action="store_true",
        help="Gunakan flag ini jika mask di --mask-dir sudah berformat 2D integer",
    )
    p_eval.add_argument("--output-dir", default="results/predictions")
    p_eval.add_argument("--image-size", type=int, default=None, help="Override ukuran input checkpoint")
    p_eval.add_argument("--batch-size", type=int, default=4)
    p_eval.add_argument("--in-channels", type=int, default=None)
    p_eval.add_argument("--num-classes", type=int, default=None)
    p_eval.add_argument("--threshold", type=float, default=0.5)
    p_eval.add_argument("--max-vis", type=int, default=10)
    p_eval.set_defaults(func=cmd_evaluate)

    p_tune = sub.add_parser(
        "tune-threshold",
        help="Sweep threshold probabilitas pada train/val split (test dilarang untuk tuning)",
    )
    p_tune.add_argument("--checkpoint", required=True, help="Path ke checkpoints/best_model.pth")
    p_tune.add_argument("--split", choices=["train", "val"], default="val")
    p_tune.add_argument(
        "--thresholds",
        default="0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95",
        help="Daftar threshold dipisahkan koma",
    )
    p_tune.add_argument("--batch-size", type=int, default=4)
    p_tune.add_argument("--output-dir", default="results/predictions/threshold_sweep")
    p_tune.set_defaults(func=cmd_tune_threshold)

    p_int = sub.add_parser(
        "integrate",
        help="Jalankan integrasi penuh: segmentasi U-Net + estimasi material manual + RAB",
    )
    p_int.add_argument("--checkpoint", required=True, help="Path ke checkpoints/best_model.pth")
    p_int.add_argument("--image", required=True, help="Path ke gambar denah input")
    p_int.add_argument("--wall-length", type=float, required=True, help="Panjang dinding total manual (m)")
    p_int.add_argument("--wall-height", type=float, default=3.0, help="Tinggi dinding (m)")
    p_int.add_argument("--wall-thickness", type=float, default=0.12, help="Tebal dinding (m)")
    p_int.add_argument("--opening-area", type=float, default=0.0, help="Luas bukaan pintu/jendela (m2)")
    p_int.add_argument("--finish-sides", type=int, choices=[0, 1, 2], default=2)
    p_int.add_argument("--waste-factor", type=float, default=0.10)
    p_int.add_argument("--threshold", type=float, default=0.5)
    p_int.add_argument("--output-dir", default="results/integration")
    p_int.set_defaults(func=cmd_integrate)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
