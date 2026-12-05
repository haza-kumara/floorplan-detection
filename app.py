"""Streamlit Web Application — U-Net Semantic Segmentation pada Denah Arsitektur 2D.

Anggota 3 — Inference, Evaluation, Application & Documentation
KSM Computer Vision UPN Veteran Jakarta

Jalankan dengan:
    streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.evaluation.evaluate import plot_confusion_matrix
from src.evaluation.metrics import calculate_metrics
from src.inference.predict import (
    TORCH_AVAILABLE,
    colorize_mask,
    create_overlay,
    load_checkpoint,
    load_image,
    predict_with_details,
    visualize_prediction,
)
from src.rab.ui import render_rab_tab

DEFAULT_CHECKPOINT = Path("checkpoints/best_model.pth")


st.set_page_config(
    page_title="Floorplan U-Net Semantic Segmentation",
    page_icon="📐",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model U-Net dari checkpoint...")
def _cached_load_model(
    checkpoint_path: str,
    in_channels: Optional[int],
    num_classes: Optional[int],
) -> Tuple[Any, Dict[str, Any]]:
    return load_checkpoint(
        checkpoint_path=checkpoint_path,
        in_channels=in_channels,
        num_classes=num_classes,
    )


def _check_integration_status() -> Dict[str, bool]:
    root = Path(".")
    return {
        "Anggota 1 — Dataset Audit (`src/data/audit_dataset.py`)": (root / "src/data/audit_dataset.py").exists(),
        "Anggota 1 — Class Mapping (`src/data/class_mapping.py`)": (root / "src/data/class_mapping.py").exists(),
        "Anggota 1 — Dataset & Loader (`src/data/dataset.py`)": (root / "src/data/dataset.py").exists(),
        "Anggota 2 — Arsitektur U-Net (`src/models/unet.py`)": (root / "src/models/unet.py").exists(),
        "Anggota 2 — Training Script (`src/training/train.py`)": (root / "src/training/train.py").exists(),
        "Anggota 2 — Best Checkpoint (`checkpoints/best_model.pth`)": DEFAULT_CHECKPOINT.exists(),
        "Inference (`src/inference/predict.py`)": (root / "src/inference/predict.py").exists(),
        "Evaluation (`src/evaluation/metrics.py`)": (root / "src/evaluation/metrics.py").exists(),
        "Segmentation Integration (`src/segmentation/integrator.py`)": (root / "src/segmentation/integrator.py").exists(),
        "Wall Material Estimation (`src/estimation/wall_materials.py`)": (root / "src/estimation/wall_materials.py").exists(),
        "Database Harga Ilustratif (`data/material_prices.csv`)": (root / "data/material_prices.csv").exists(),
        "Kalkulator RAB (`src/rab/calculator.py`)": (root / "src/rab/calculator.py").exists(),
        "Streamlit App (`app.py`)": (root / "app.py").exists(),
    }


def _to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    st.title("📐 Semantic Segmentation Denah Arsitektur 2D (U-Net)")
    st.caption(
        "Proyek Akhir KSM Computer Vision — UPN Veteran Jakarta | "
        "Inference, Evaluasi Metrik, dan Visualisasi Segmentasi Struktural"
    )

    # Sidebar konfigurasi model
    with st.sidebar:
        st.header("⚙️ Konfigurasi Model")
        ckpt_input = st.text_input(
            "Path Checkpoint Model (.pth)",
            value=str(DEFAULT_CHECKPOINT),
            help="File weight hasil training Anggota 2.",
        )

        override_arch = st.checkbox(
            "Override in_channels / num_classes secara manual",
            value=False,
            help="Nonaktifkan untuk membaca otomatis dari metadata checkpoint.",
        )
        in_channels: Optional[int] = None
        num_classes: Optional[int] = None
        if override_arch:
            in_channels = int(st.selectbox("Input Channels", options=[3, 1], index=0))
            num_classes = int(
                st.number_input("Output Channels (num_classes)", min_value=1, max_value=32, value=1)
            )

        image_size_val = int(
            st.selectbox("Ukuran Input Model (H x W)", options=[256, 512, 128], index=0)
        )
        threshold = float(
            st.slider(
                "Threshold Binary Mask",
                min_value=0.1,
                max_value=0.9,
                value=0.5,
                step=0.05,
                help="Hanya digunakan jika model menggunakan binary segmentation (1 output channel).",
            )
        )
        overlay_alpha = float(
            st.slider("Opasitas Overlay", min_value=0.1, max_value=0.9, value=0.45, step=0.05)
        )

        st.divider()
        st.subheader("Status Checkpoint")
        ckpt_path = Path(ckpt_input)
        model = None
        model_meta: Dict[str, Any] = {}

        if not TORCH_AVAILABLE:
            st.error("PyTorch belum terpasang di environment Python ini.")
        elif not ckpt_path.exists():
            st.warning(
                f"Checkpoint `{ckpt_path}` belum tersedia. "
                "Training U-Net oleh Anggota 2 harus diselesaikan setelah audit dataset Anggota 1."
            )
        else:
            try:
                model, model_meta = _cached_load_model(
                    str(ckpt_path),
                    in_channels=in_channels,
                    num_classes=num_classes,
                )
                st.success("Model U-Net berhasil dimuat!")
                st.json(
                    {
                        "in_channels": model_meta.get("in_channels"),
                        "num_classes": model_meta.get("num_classes"),
                        "epoch": model_meta.get("epoch", "-"),
                        "val_loss": model_meta.get("val_loss", "-"),
                    }
                )
            except Exception as exc:
                st.error(f"Gagal memuat checkpoint: {exc}")

    tab_rab, tab_predict, tab_eval, tab_status = st.tabs(
        [
            "💰 RAB & Estimasi Material",
            "🔍 Prediksi Denah",
            "📊 Evaluasi dengan Ground Truth",
            "🧩 Status Integrasi & Alur Sistem",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 0: RAB & ESTIMASI MATERIAL
    # ------------------------------------------------------------------
    with tab_rab:
        render_rab_tab(
            model=model,
            model_meta=model_meta,
            checkpoint_path=str(ckpt_path),
            image_size=image_size_val,
            threshold=threshold,
        )

    # ------------------------------------------------------------------
    # TAB 1: INFERENCE
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Prediksi Mask Segmentasi dari Gambar Denah")
        uploaded_img = st.file_uploader(
            "Unggah gambar denah arsitektur 2D (PNG/JPG/JPEG)",
            type=["png", "jpg", "jpeg"],
            key="infer_upload",
        )

        if uploaded_img is not None:
            input_rgb = load_image(Image.open(uploaded_img))
            st.write(f"**Dimensi gambar asli:** `{input_rgb.shape[1]} x {input_rgb.shape[0]}` px")

            if model is None:
                st.image(input_rgb, caption="Preview Input Denah", width=480)
                st.info(
                    "Model belum dimuat karena checkpoint belum tersedia. "
                    "Setelah `checkpoints/best_model.pth` tersedia, prediksi segmentasi akan tampil di sini."
                )
            else:
                eff_in_ch = int(model_meta.get("in_channels", in_channels or 3))
                eff_size = tuple(model_meta["image_size"]) if "image_size" in model_meta else (image_size_val, image_size_val)
                class_names = model_meta.get("class_names")
                color_map = model_meta.get("color_map")

                with st.spinner("Menjalankan inferensi U-Net..."):
                    pred_mask, _, pred_meta = predict_with_details(
                        model=model,
                        image=input_rgb,
                        image_size=eff_size,
                        in_channels=eff_in_ch,
                        threshold=threshold,
                        restore_original_size=True,
                    )

                pred_rgb = colorize_mask(pred_mask, color_map=color_map)
                overlay_rgb = create_overlay(
                    input_rgb, pred_mask, alpha=overlay_alpha, color_map=color_map
                )

                c1, c2, c3 = st.columns(3)
                c1.image(input_rgb, caption="Input Denah", use_container_width=True)
                c2.image(pred_rgb, caption="Predicted Segmentation Mask", use_container_width=True)
                c3.image(overlay_rgb, caption="Overlay Prediksi", use_container_width=True)

                # Distribusi piksel kelas terdeteksi
                unique_ids, counts = np.unique(pred_mask, return_counts=True)
                total_px = pred_mask.size
                rows = []
                for cid, cnt in zip(unique_ids, counts):
                    cname = (
                        class_names.get(int(cid), f"Class {int(cid)}")
                        if isinstance(class_names, dict)
                        else ("Background" if int(cid) == 0 else f"Class {int(cid)}")
                    )
                    rows.append(
                        {
                            "Class ID": int(cid),
                            "Label": cname,
                            "Jumlah Piksel": int(cnt),
                            "Persentase (%)": round(float(cnt) / total_px * 100.0, 2),
                        }
                    )
                st.markdown("#### Distribusi Piksel Hasil Prediksi")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "⬇️ Unduh Predicted Mask (PNG)",
                    data=_to_png_bytes(pred_rgb),
                    file_name="predicted_mask.png",
                    mime="image/png",
                )
                dl2.download_button(
                    "⬇️ Unduh Overlay (PNG)",
                    data=_to_png_bytes(overlay_rgb),
                    file_name="prediction_overlay.png",
                    mime="image/png",
                )

    # ------------------------------------------------------------------
    # TAB 2: EVALUATION
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Evaluasi Kuantitatif (Prediksi vs Ground Truth)")
        st.markdown(
            "Unggah gambar input denah beserta ground truth mask berformat **integer class ID** "
            "(binary `0/1` atau `0/255`, maupun multiclass `0..C-1` hasil konversi Anggota 1)."
        )

        col_u1, col_u2 = st.columns(2)
        eval_img_file = col_u1.file_uploader(
            "1. Unggah Input Denah", type=["png", "jpg", "jpeg"], key="eval_img"
        )
        eval_mask_file = col_u2.file_uploader(
            "2. Unggah Ground Truth Mask (2D integer/binary)",
            type=["png", "jpg", "jpeg"],
            key="eval_mask",
        )

        if eval_img_file is not None and eval_mask_file is not None:
            rgb_eval = load_image(Image.open(eval_img_file))
            raw_gt = np.array(Image.open(eval_mask_file))

            if model is None:
                st.info("Muat checkpoint model terlebih dahulu di sidebar untuk menjalankan evaluasi.")
            else:
                eff_in_ch = int(model_meta.get("in_channels", in_channels or 3))
                eff_num_cls = int(model_meta.get("num_classes", num_classes or 1))
                eff_size = tuple(model_meta["image_size"]) if "image_size" in model_meta else (image_size_val, image_size_val)
                class_names = model_meta.get("class_names")
                color_map = model_meta.get("color_map")

                gt_mask: Optional[np.ndarray] = None
                if raw_gt.ndim == 3:
                    try:
                        from src.data.class_mapping import ClassMapping

                        mapping_mode = (
                            model_meta.get("class_mapping", {}).get("mode", "binary_wall")
                            if isinstance(model_meta.get("class_mapping"), dict)
                            else "binary_wall"
                        )
                        gt_mask = ClassMapping(mode=mapping_mode).encode_mask(raw_gt[:, :, :3])
                        st.info(
                            f"Mask Ground Truth RGB di-encode otomatis menggunakan `ClassMapping(mode='{mapping_mode}')`."
                        )
                    except ImportError:
                        st.warning(
                            "Ground Truth berformat RGB (3 channel), tetapi `src.data.class_mapping` tidak tersedia."
                        )
                else:
                    gt_mask = raw_gt.copy()
                    if eff_num_cls == 1 and gt_mask.max() > 1:
                        gt_mask = (gt_mask > 127).astype(np.uint8)

                if gt_mask is not None:
                    pred_mask, _, _ = predict_with_details(
                        model=model,
                        image=rgb_eval,
                        image_size=eff_size,
                        in_channels=eff_in_ch,
                        threshold=threshold,
                        restore_original_size=True,
                    )

                    if pred_mask.shape != gt_mask.shape:
                        pred_mask = cv2.resize(
                            pred_mask.astype(np.int32),
                            (gt_mask.shape[1], gt_mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(pred_mask.dtype)

                    metrics = calculate_metrics(
                        prediction=pred_mask,
                        target=gt_mask,
                        num_classes=2 if eff_num_cls == 1 else eff_num_cls,
                        class_names=class_names,
                    )

                    m1, m2, m3, m4, m5, m6 = st.columns(6)
                    m1.metric("Pixel Accuracy", f"{metrics['pixel_accuracy']:.4f}")
                    m2.metric("Precision", f"{metrics['precision']:.4f}")
                    m3.metric("Recall", f"{metrics['recall']:.4f}")
                    m4.metric("F1-Score", f"{metrics['f1_score']:.4f}")
                    m5.metric("IoU / mIoU", f"{metrics['iou']:.4f}")
                    m6.metric("Dice Score", f"{metrics['dice']:.4f}")

                    fig_vis = visualize_prediction(
                        image=rgb_eval,
                        target=gt_mask,
                        prediction=pred_mask,
                        class_names=class_names,
                        color_map=color_map,
                        alpha=overlay_alpha,
                        title=f"IoU: {metrics['iou']:.4f} | Dice: {metrics['dice']:.4f}",
                        show=False,
                    )
                    st.pyplot(fig_vis)

                    if "confusion_matrix" in metrics:
                        st.markdown("#### Confusion Matrix")
                        fig_cm = plot_confusion_matrix(
                            np.asarray(metrics["confusion_matrix"]),
                            class_names=class_names,
                            normalize=True,
                        )
                        st.pyplot(fig_cm)

                    if "per_class" in metrics:
                        st.markdown("#### Metrik Per Kelas")
                        df_cls = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
                        st.dataframe(df_cls, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: INTEGRATION STATUS & ARCHITECTURE
    # ------------------------------------------------------------------
    with tab_status:
        st.subheader("Status Kesiapan Pipeline Tim (3 Anggota)")
        status_map = _check_integration_status()
        status_rows = [
            {"Komponen": name, "Status": "✅ Tersedia" if ready else "⏳ Menunggu Integrasi"}
            for name, ready in status_map.items()
        ]
        st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

        st.markdown(
            """
            ### Alur Kerja End-to-End Sistem
            1. **Anggota 1 (Dataset & Data Engineering):** Audit `dataset/raw/X` & `Y`, validasi pasangan file,
               identifikasi format mask & `class_mapping`, preprocessing, augmentasi sinkron, dan `FloorPlanDataset` / `DataLoader`.
            2. **Anggota 2 (U-Net Model & Training):** Implementasi `UNet(in_channels, num_classes)`, loss function
               (BCE-Dice untuk binary / CrossEntropy untuk multiclass), training & validation loop, dan penyimpanan `checkpoints/best_model.pth`.
            3. **Anggota 3 (Inference, Evaluation, App & Docs):** Loading checkpoint, inferensi `predict()`,
               perhitungan metrik (`Pixel Accuracy`, `Precision`, `Recall`, `F1`, `IoU`, `Dice`, `Confusion Matrix`),
               analisis kegagalan, aplikasi Streamlit, dan dokumentasi akhir.
            """
        )


if __name__ == "__main__":
    main()
