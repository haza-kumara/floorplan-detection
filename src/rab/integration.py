"""Adapter integrasi antara modul segmentation, modul estimasi material, dan modul RAB.

Prinsip pemisahan tanggung jawab:
- Modul ini TIDAK mengubah implementasi U-Net.
- Modul ini TIDAK menulis ulang rumus kalkulasi kebutuhan material.
- Modul ini hanya menghubungkan output mask segmentasi -> fungsi estimasi material
  eksternal (via interface yang disepakati) -> tabel RAB & harga satuan.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from src.inference.predict import (
    TORCH_AVAILABLE,
    ImageInput,
    load_checkpoint,
    predict,
)

from .calculator import calculate_rab
from .price_database import DEFAULT_PRICES_PATH, MaterialPriceDatabase

# Nama modul kandidat tempat modul estimasi material terpisah dapat berada
_MATERIAL_MODULE_CANDIDATES = [
    ("src.estimation.material_estimator", "estimate_materials"),
    ("src.estimation.materials", "estimate_materials"),
    ("src.material.estimator", "estimate_materials"),
    ("src.materials.estimator", "estimate_materials"),
    ("src.material_estimation", "estimate_materials"),
]


def discover_external_modules(
    checkpoint_path: Union[str, Path] = Path("checkpoints/best_model.pth"),
) -> Dict[str, Any]:
    """Deteksi ketersediaan modul segmentasi dan modul estimasi material terpisah."""
    unet_available = False
    try:
        importlib.import_module("src.models.unet")
        unet_available = True
    except ImportError:
        unet_available = False

    material_module_found: Optional[str] = None
    material_fn: Optional[Callable[..., Any]] = None
    for mod_name, fn_name in _MATERIAL_MODULE_CANDIDATES:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                material_module_found = f"{mod_name}.{fn_name}"
                material_fn = fn
                break
        except ImportError:
            continue

    ckpt_exists = Path(checkpoint_path).exists()
    wall_mat_available = importlib.util.find_spec("src.estimation.wall_materials") is not None
    return {
        "torch_available": TORCH_AVAILABLE,
        "inference_module_available": True,
        "unet_module_available": unet_available,
        "checkpoint_available": ckpt_exists,
        "checkpoint_path": str(checkpoint_path),
        "wall_material_module_available": wall_mat_available,
        "material_estimator_available": material_fn is not None,
        "material_estimator_source": material_module_found,
        "material_estimator_callable": material_fn,
    }


def get_sample_estimation_payload() -> Dict[str, Any]:
    """Contoh payload input (simulasi output modul estimasi material) untuk uji coba UI.

    Kuantitas di bawah ini semata-mata contoh ilustratif untuk demonstrasi alur RAB,
    bukan hasil pengukuran denah aktual.
    """
    return {
        "source": "contoh_simulasi_estimasi_material",
        "is_sample": True,
        "measurements": {
            "catatan": "Data contoh ilustratif (bukan hasil pengukuran aktual dari denah)."
        },
        "assumptions": [
            "Kuantitas pada mode contoh adalah angka simulasi untuk menguji tabel RAB dan ekspor CSV.",
            "Ganti dengan output modul estimasi material aktual atau unggah file JSON hasil estimasi.",
        ],
        "materials": [
            {"material_id": "bata_merah", "name": "Bata Merah", "quantity": 1500.0, "unit": "buah"},
            {"material_id": "bata_ringan", "name": "Bata Ringan", "quantity": 250.0, "unit": "buah"},
            {"material_id": "semen", "name": "Semen", "quantity": 18.0, "unit": "sak"},
            {"material_id": "pasir", "name": "Pasir", "quantity": 2.5, "unit": "m3"},
            {"material_id": "mortar", "name": "Mortar", "quantity": 10.0, "unit": "sak"},
            {"material_id": "bahan_plester", "name": "Bahan Plester", "quantity": 12.0, "unit": "sak"},
            {"material_id": "acian", "name": "Acian", "quantity": 8.0, "unit": "sak"},
            {"material_id": "cat", "name": "Cat", "quantity": 15.0, "unit": "liter"},
        ],
    }


def parse_estimation_json(raw_json: Union[str, bytes]) -> Dict[str, Any]:
    """Parse JSON output dari modul estimasi material terpisah."""
    text = raw_json.decode("utf-8") if isinstance(raw_json, bytes) else raw_json
    data = json.loads(text)
    if isinstance(data, list):
        return {"materials": data, "assumptions": [], "measurements": {}}
    if isinstance(data, dict):
        if "materials" in data and isinstance(data["materials"], dict) and isinstance(data["materials"].get("items"), list):
            return data
        if "materials" not in data and "items" in data:
            data = {**data, "materials": data["items"]}
        if "materials" not in data or not isinstance(data["materials"], list):
            raise ValueError(
                "JSON estimasi material harus memiliki field list `materials` (atau `materials.items` / `items`)."
            )
        return data
    raise ValueError("Format JSON estimasi material harus berupa object atau list.")


def build_rab_items_from_estimation(
    estimation_output: Union[Dict[str, Any], List[Dict[str, Any]]],
    price_db: Optional[MaterialPriceDatabase] = None,
    price_overrides: Optional[Dict[str, float]] = None,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    """Konversi output modul estimasi material menjadi daftar item siap hitung RAB.

    Interface yang diterima per item material:
        - `material_id` (opsional)
        - `name` / `uraian_material` / `material`
        - `quantity` / `volume`
        - `unit` / `satuan`
        - `unit_price` / `harga_satuan` (opsional; jika tidak ada, diambil dari `price_db`)
    """
    db = price_db if price_db is not None else MaterialPriceDatabase.from_csv(DEFAULT_PRICES_PATH)
    overrides = price_overrides or {}

    if isinstance(estimation_output, list):
        raw_materials = estimation_output
        assumptions: List[str] = []
        meta: Dict[str, Any] = {}
    elif isinstance(estimation_output, dict):
        materials_field = estimation_output.get("materials")
        if isinstance(materials_field, dict) and isinstance(materials_field.get("items"), list):
            raw_materials = materials_field["items"]
        elif isinstance(materials_field, list):
            raw_materials = materials_field
        else:
            raw_materials = estimation_output.get("items") or []

        raw_assumptions = estimation_output.get("assumptions")
        if isinstance(raw_assumptions, dict):
            assumptions = [f"{k}: {v}" for k, v in raw_assumptions.items()]
        elif isinstance(raw_assumptions, list):
            assumptions = [str(a) for a in raw_assumptions]
        else:
            assumptions = []

        measurement = estimation_output.get("measurement")
        if isinstance(measurement, dict) and measurement:
            meas_text = ", ".join(f"{k}={v}" for k, v in measurement.items())
            assumptions.append(
                f"Pengukuran dinding (dari modul estimasi material): {meas_text}"
            )

        meta = {
            k: v
            for k, v in estimation_output.items()
            if k not in ("materials", "items", "assumptions")
        }
    else:
        raise TypeError("Output estimasi material harus berupa dict atau list.")

    rab_items: List[Dict[str, Any]] = []
    for raw in raw_materials:
        mat_id = str(raw.get("material_id") or "").strip()
        name = str(
            raw.get("uraian_material") or raw.get("name") or raw.get("material") or mat_id
        ).strip()
        lookup_key = mat_id or name
        db_entry = db.get(lookup_key) or db.get(name)

        resolved_id = db_entry.material_id if db_entry else (mat_id or name.lower().replace(" ", "_"))
        resolved_name = name or (db_entry.uraian_material if db_entry else resolved_id)
        resolved_unit = str(
            raw.get("satuan") or raw.get("unit") or (db_entry.satuan if db_entry else "")
        ).strip()
        quantity = raw.get("quantity", raw.get("volume", 0.0))

        # Prioritas harga: override pengguna -> harga eksplisit di payload -> database harga ilustratif
        if resolved_id in overrides:
            unit_price = float(overrides[resolved_id])
            status_harga = "DIUBAH PENGGUNA"
        elif name in overrides:
            unit_price = float(overrides[name])
            status_harga = "DIUBAH PENGGUNA"
        elif "unit_price" in raw or "harga_satuan" in raw:
            unit_price = float(raw.get("unit_price", raw.get("harga_satuan", 0.0)))
            status_harga = str(raw.get("status_harga", "INPUT ESTIMASI"))
        elif db_entry is not None:
            if resolved_unit.lower() == db_entry.satuan.lower():
                unit_price = db_entry.unit_price
                status_harga = db_entry.status_harga
            elif resolved_unit.lower() == "kg" and db_entry.kg_per_unit is not None and db_entry.kg_per_unit > 0:
                unit_price = db_entry.unit_price / db_entry.kg_per_unit
                kg_label = int(db_entry.kg_per_unit) if float(db_entry.kg_per_unit).is_integer() else db_entry.kg_per_unit
                status_harga = f"ILUSTRATIF (dikonversi dari per {db_entry.satuan} {kg_label} kg)"
                assumptions.append(
                    f"Konversi harga satuan '{resolved_name}': Rp {db_entry.unit_price:,.0f}/{db_entry.satuan} "
                    f"({kg_label} kg) -> Rp {unit_price:,.2f}/kg."
                )
            else:
                unit_price = 0.0
                status_harga = "SATUAN TIDAK COCOK - ISI HARGA MANUAL"
                assumptions.append(
                    f"Peringatan satuan tidak cocok untuk '{resolved_name}': output estimasi memakai '{resolved_unit}', "
                    f"sedangkan database harga memakai '{db_entry.satuan}'. Harga diset Rp 0 — isi manual."
                )
        else:
            unit_price = 0.0
            status_harga = "BELUM DIISI"

        rab_items.append(
            {
                "material_id": resolved_id,
                "uraian_material": resolved_name,
                "quantity": quantity,
                "satuan": resolved_unit,
                "unit_price": unit_price,
                "status_harga": status_harga,
            }
        )

    return rab_items, assumptions, meta


def estimate_rab_from_wall_measurement(
    measurement: Dict[str, Any],
    coefficients: Optional[Dict[str, Any]] = None,
    price_db: Optional[MaterialPriceDatabase] = None,
    price_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Hitung estimasi material dinding (modul eksternal) lalu bangun RAB material.

    Memanggil ``src.estimation.wall_materials.estimate_wall_materials`` tanpa
    menulis ulang rumus estimasi material.
    """
    try:
        from src.estimation.wall_materials import (
            PrototypeCoefficients,
            WallMeasurementInput,
            estimate_wall_materials,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Modul estimasi material `src/estimation/wall_materials.py` belum tersedia."
        ) from exc

    params = WallMeasurementInput(**measurement)
    coeff_obj = PrototypeCoefficients(**coefficients) if coefficients is not None else None
    estimation = estimate_wall_materials(params, coeff_obj)

    rab_items, est_assumptions, _ = build_rab_items_from_estimation(
        estimation_output=estimation,
        price_db=price_db,
        price_overrides=price_overrides,
    )
    rab_result = calculate_rab(rab_items, assumptions=est_assumptions)
    return {
        "estimation": estimation,
        "rab": rab_result,
    }


def run_segmentation_and_material_pipeline(
    image: ImageInput,
    material_estimator: Callable[..., Union[Dict[str, Any], List[Dict[str, Any]]]],
    model: Optional[Any] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    price_db: Optional[MaterialPriceDatabase] = None,
    price_overrides: Optional[Dict[str, float]] = None,
    estimator_kwargs: Optional[Dict[str, Any]] = None,
    image_size: Tuple[int, int] = (256, 256),
    in_channels: int = 3,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Jalankan integrasi end-to-end: Gambar Denah -> Segmentasi -> Estimasi Material -> RAB.

    Args:
        image: Input denah arsitektur 2D.
        material_estimator: Fungsi eksternal dari modul estimasi material dengan
            signature ``material_estimator(pred_mask, **estimator_kwargs)``.
        model: Instance model segmentasi (opsional jika ``checkpoint_path`` diberikan).
        checkpoint_path: Path ke checkpoint U-Net (``checkpoints/best_model.pth``).
        price_db: Instance ``MaterialPriceDatabase``.
        price_overrides: Dictionary override harga satuan dari pengguna.
        estimator_kwargs: Argumen tambahan untuk ``material_estimator`` (mis. skala/tinggi dinding).
    """
    ckpt_meta: Dict[str, Any] = {}
    if model is None:
        if checkpoint_path is None:
            raise ValueError("Berikan salah satu dari `model` atau `checkpoint_path`.")
        model, ckpt_meta = load_checkpoint(checkpoint_path)
        in_channels = int(ckpt_meta.get("in_channels", in_channels))
        if "image_size" in ckpt_meta:
            sz = ckpt_meta["image_size"]
            image_size = (int(sz[0]), int(sz[1]))

    pred_mask = predict(
        model=model,
        image=image,
        image_size=image_size,
        in_channels=in_channels,
        threshold=threshold,
        restore_original_size=True,
    )

    estimation_output = material_estimator(pred_mask, **(estimator_kwargs or {}))
    rab_items, est_assumptions, est_meta = build_rab_items_from_estimation(
        estimation_output=estimation_output,
        price_db=price_db,
        price_overrides=price_overrides,
    )
    rab_result = calculate_rab(rab_items, assumptions=est_assumptions)

    return {
        "pred_mask": pred_mask,
        "checkpoint_meta": ckpt_meta,
        "estimation_meta": est_meta,
        "rab": rab_result,
    }
