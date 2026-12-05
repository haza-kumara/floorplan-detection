"""Komponen UI Streamlit untuk modul RAB dan Estimasi Material Konstruksi."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from PIL import Image

from .calculator import (
    RABValidationError,
    calculate_rab,
    export_rab_to_csv,
    format_rupiah,
)
from .integration import (
    build_rab_items_from_estimation,
    discover_external_modules,
    get_sample_estimation_payload,
    parse_estimation_json,
    run_segmentation_and_material_pipeline,
)
from .price_database import (
    DEFAULT_PRICES_PATH,
    ILLUSTRATIVE_PRICE_DISCLAIMER,
    MaterialPriceDatabase,
)


def _load_default_price_db() -> MaterialPriceDatabase:
    return MaterialPriceDatabase.from_csv(DEFAULT_PRICES_PATH)


def _items_to_editor_df(items: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in items:
        rows.append(
            {
                "material_id": item.get("material_id", ""),
                "Uraian Material": item.get("uraian_material", ""),
                "Volume": float(item.get("quantity", 0.0)),
                "Satuan": item.get("satuan", ""),
                "Harga Satuan (Rp)": float(item.get("unit_price", 0.0)),
                "Status Harga": item.get("status_harga", "ILUSTRATIF"),
            }
        )
    return pd.DataFrame(rows)


def _editor_df_to_items(df: pd.DataFrame, base_db: MaterialPriceDatabase) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        mat_id = str(row.get("material_id", "") or "").strip()
        uraian = str(row.get("Uraian Material", "") or "").strip()
        satuan = str(row.get("Satuan", "") or "").strip()
        volume = row.get("Volume")
        price = row.get("Harga Satuan (Rp)")

        # Deteksi apakah harga masih sama dengan harga ilustratif atau sudah diubah pengguna
        ref = base_db.get(mat_id or uraian)
        status_harga = str(row.get("Status Harga", "ILUSTRATIF") or "ILUSTRATIF")
        if ref is not None and isinstance(price, (int, float)) and abs(float(price) - ref.unit_price) > 1e-6:
            status_harga = "DIUBAH PENGGUNA"

        items.append(
            {
                "material_id": mat_id or uraian.lower().replace(" ", "_"),
                "uraian_material": uraian,
                "quantity": volume,
                "satuan": satuan,
                "unit_price": price,
                "status_harga": status_harga,
            }
        )
    return items


def render_rab_tab(
    model: Optional[Any] = None,
    model_meta: Optional[Dict[str, Any]] = None,
    checkpoint_path: str = "checkpoints/best_model.pth",
    image_size: int = 256,
    threshold: float = 0.5,
) -> None:
    """Render tab RAB & Estimasi Material di dalam aplikasi Streamlit."""
    st.subheader("💰 RAB & Estimasi Biaya Material Konstruksi (Prototype)")
    st.warning(ILLUSTRATIVE_PRICE_DISCLAIMER)

    price_db = _load_default_price_db()
    ext_status = discover_external_modules(checkpoint_path=checkpoint_path)

    # ------------------------------------------------------------------
    # 1. Sumber Data Kuantitas Material
    # ------------------------------------------------------------------
    st.markdown("### 1. Sumber Data Estimasi Material")
    source_mode = st.radio(
        "Pilih sumber kuantitas material:",
        options=[
            "Contoh Simulasi (8 Material Dasar)",
            "Unggah JSON Output Modul Estimasi Material",
            "Integrasi Langsung (Segmentasi -> Estimasi Material -> RAB)",
        ],
        horizontal=True,
    )

    extra_assumptions: List[str] = []

    if "rab_editor_df" not in st.session_state:
        sample_payload = get_sample_estimation_payload()
        sample_items, _, _ = build_rab_items_from_estimation(sample_payload, price_db=price_db)
        st.session_state["rab_editor_df"] = _items_to_editor_df(sample_items)
        st.session_state["rab_source_label"] = "Contoh Simulasi (8 Material Dasar)"

    if source_mode == "Contoh Simulasi (8 Material Dasar)":
        col_btn1, col_btn2 = st.columns([1, 3])
        if col_btn1.button("🔄 Muat Ulang Data Contoh & Harga Ilustratif"):
            sample_payload = get_sample_estimation_payload()
            sample_items, _, _ = build_rab_items_from_estimation(sample_payload, price_db=price_db)
            st.session_state["rab_editor_df"] = _items_to_editor_df(sample_items)
            st.session_state["rab_source_label"] = "Contoh Simulasi (8 Material Dasar)"
            st.rerun()
        col_btn2.caption(
            "Menampilkan 8 material dasar (bata merah, bata ringan, semen, pasir, mortar, "
            "bahan plester, acian, cat) dengan kuantitas contoh dan harga awal ilustratif."
        )
        extra_assumptions.append(
            "Data kuantitas saat ini berasal dari contoh simulasi untuk uji coba antarmuka RAB."
        )

    elif source_mode == "Unggah JSON Output Modul Estimasi Material":
        uploaded_json = st.file_uploader(
            "Unggah file JSON hasil modul estimasi material",
            type=["json"],
            key="rab_json_upload",
        )
        with st.expander("Lihat format JSON yang didukung"):
            st.code(
                """{
  "assumptions": ["Tinggi dinding 3.0 m", "Faktor waste 5%"],
  "materials": [
    {"material_id": "bata_merah", "name": "Bata Merah", "quantity": 1200, "unit": "buah"},
    {"material_id": "semen", "name": "Semen", "quantity": 15, "unit": "sak"}
  ]
}""",
                language="json",
            )
        if uploaded_json is not None:
            try:
                payload = parse_estimation_json(uploaded_json.getvalue())
                parsed_items, parsed_assumptions, _ = build_rab_items_from_estimation(
                    payload, price_db=price_db
                )
                st.session_state["rab_editor_df"] = _items_to_editor_df(parsed_items)
                st.session_state["rab_source_label"] = f"JSON: {uploaded_json.name}"
                extra_assumptions.extend(parsed_assumptions)
                st.success(f"Berhasil memuat {len(parsed_items)} item material dari `{uploaded_json.name}`.")
            except Exception as exc:
                st.error(f"Gagal membaca JSON estimasi material: {exc}")

    else:
        st.info(
            "Mode ini menghubungkan hasil segmentasi (`src/inference/predict.py`) ke "
            "modul estimasi material eksternal (`estimate_materials(pred_mask)`) lalu ke kalkulator RAB."
        )
        c_s1, c_s2 = st.columns(2)
        c_s1.write(
            f"- **Model & Checkpoint:** {'✅ Siap' if model is not None else '⏳ Belum dimuat'}"
        )
        c_s2.write(
            f"- **Modul Estimasi Material Eksternal:** "
            f"{'✅ ' + str(ext_status['material_estimator_source']) if ext_status['material_estimator_available'] else '⏳ Belum tersedia di repo'}"
        )

        if model is not None and ext_status["material_estimator_available"]:
            pipe_img = st.file_uploader(
                "Unggah gambar denah 2D untuk pipeline penuh",
                type=["png", "jpg", "jpeg"],
                key="rab_pipeline_img",
            )
            if pipe_img is not None and st.button("▶️ Jalankan Pipeline Segmentasi → Material → RAB"):
                try:
                    eff_in_ch = int((model_meta or {}).get("in_channels", 3))
                    eff_size = (
                        tuple(model_meta["image_size"])
                        if model_meta and "image_size" in model_meta
                        else (image_size, image_size)
                    )
                    pipe_res = run_segmentation_and_material_pipeline(
                        image=Image.open(pipe_img),
                        material_estimator=ext_status["material_estimator_callable"],
                        model=model,
                        price_db=price_db,
                        image_size=eff_size,
                        in_channels=eff_in_ch,
                        threshold=threshold,
                    )
                    st.session_state["rab_editor_df"] = _items_to_editor_df(
                        pipe_res["rab"]["items"]
                    )
                    st.session_state["rab_source_label"] = f"Pipeline: {pipe_img.name}"
                    st.success("Pipeline berhasil dijalankan dan tabel RAB diperbarui.")
                except Exception as exc:
                    st.error(f"Gagal menjalankan pipeline terintegrasi: {exc}")
        else:
            st.caption(
                "Gunakan mode *Contoh Simulasi* atau *Unggah JSON* sambil menunggu modul "
                "estimasi material eksternal dan checkpoint U-Net terintegrasi."
            )

    # ------------------------------------------------------------------
    # 2. Editor Harga Satuan & Kuantitas Material (Editable)
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### 2. Edit Harga Satuan & Kuantitas Material")
    st.caption(
        "Ubah nilai pada kolom **Volume** atau **Harga Satuan (Rp)** di bawah ini. "
        "Anda juga dapat menambah atau menghapus baris material. Harga awal bertanda **ILUSTRATIF**."
    )

    edited_df = st.data_editor(
        st.session_state["rab_editor_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "material_id": st.column_config.TextColumn("ID Material", width="small"),
            "Uraian Material": st.column_config.TextColumn("Uraian Material", required=True),
            "Volume": st.column_config.NumberColumn("Volume", min_value=0.0, step=1.0, format="%.2f"),
            "Satuan": st.column_config.TextColumn("Satuan", required=True, width="small"),
            "Harga Satuan (Rp)": st.column_config.NumberColumn(
                "Harga Satuan (Rp)", min_value=0.0, step=1000.0, format="%.0f"
            ),
            "Status Harga": st.column_config.TextColumn("Status Harga", disabled=True, width="medium"),
        },
        key="rab_data_editor_widget",
    )

    # Validasi & Kalkulasi RAB
    try:
        items_input = _editor_df_to_items(edited_df, base_db=price_db)
        rab_result = calculate_rab(items_input, assumptions=extra_assumptions)
    except RABValidationError as exc:
        st.error(f"Validasi input gagal: {exc}")
        return
    except Exception as exc:
        st.error(f"Terjadi kesalahan saat menghitung RAB: {exc}")
        return

    summary = rab_result["summary"]

    # ------------------------------------------------------------------
    # 3. Ringkasan Total Kebutuhan Material & Biaya
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### 3. Ringkasan Total Kebutuhan Material & Biaya")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Biaya Material", format_rupiah(summary["total_material_cost"]))
    k2.metric("Item Material Aktif", f"{summary['active_items']} / {summary['total_items']}")
    top_mat = summary.get("highest_cost_material")
    k3.metric(
        "Komponen Biaya Terbesar",
        top_mat["uraian_material"] if top_mat else "-",
        format_rupiah(top_mat["jumlah_harga"]) if top_mat else None,
    )
    k4.metric("Cakupan Total", "Hanya Material", "Tanpa upah/overhead/pajak", delta_color="off")

    vol_by_unit = summary.get("volume_by_unit", {})
    if vol_by_unit:
        vol_df = pd.DataFrame(
            [{"Satuan": u, "Total Volume": round(float(v), 2)} for u, v in vol_by_unit.items()]
        )
        with st.expander("Ringkasan Total Volume per Satuan", expanded=False):
            st.dataframe(vol_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # 4. Tabel RAB Resmi (6 Kolom Wajib) & Ekspor CSV
    # ------------------------------------------------------------------
    st.markdown("### 4. Tabel Rencana Anggaran Biaya (RAB) — Material")
    rab_display_rows = [
        {
            "Nomor": row["nomor"],
            "Uraian Material": row["uraian_material"],
            "Volume": round(float(row["volume"]), 2),
            "Satuan": row["satuan"],
            "Harga Satuan (Rp)": format_rupiah(row["harga_satuan"]),
            "Jumlah Harga (Rp)": format_rupiah(row["jumlah_harga"]),
        }
        for row in rab_result["table"]
    ]
    rab_display_rows.append(
        {
            "Nomor": "",
            "Uraian Material": "TOTAL BIAYA MATERIAL",
            "Volume": "",
            "Satuan": "",
            "Harga Satuan (Rp)": "",
            "Jumlah Harga (Rp)": format_rupiah(summary["total_material_cost"]),
        }
    )
    st.dataframe(pd.DataFrame(rab_display_rows), use_container_width=True, hide_index=True)

    csv_str = export_rab_to_csv(rab_result)
    st.download_button(
        label="⬇️ Ekspor Tabel RAB ke CSV",
        data=csv_str.encode("utf-8-sig"),
        file_name="rab_estimasi_material.csv",
        mime="text/csv",
    )

    # ------------------------------------------------------------------
    # 5. Pemisahan Komponen Biaya Non-Material
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### 5. Pemisahan Komponen Biaya (Material vs Non-Material)")
    comp_rows = [
        {
            "Komponen Biaya": "Biaya Material",
            "Nilai": format_rupiah(summary["total_material_cost"]),
            "Masuk ke Total?": "Ya",
            "Keterangan": "Dihitung dari Volume × Harga Satuan.",
        }
    ]
    for comp in rab_result["excluded_cost_components"]:
        comp_rows.append(
            {
                "Komponen Biaya": comp["komponen"],
                "Nilai": comp["status"],
                "Masuk ke Total?": "Tidak",
                "Keterangan": comp["keterangan"],
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # 6. Asumsi & Batasan Perhitungan
    # ------------------------------------------------------------------
    st.markdown("### 6. Asumsi & Batasan Perhitungan")
    for assumption in rab_result["assumptions"]:
        st.markdown(f"- {assumption}")
