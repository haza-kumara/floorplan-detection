"""Kalkulator RAB material, validasi input, dan ekspor CSV.

Aturan perhitungan:
    subtotal = quantity * unit_price
    total_cost = sum(item["subtotal"] for item in items)

Pemisahan komponen biaya:
    Total hanya mencakup BIAYA MATERIAL.
    Upah tenaga kerja, overhead, dan pajak dipisahkan secara eksplisit dan
    TIDAK dimasukkan ke dalam total selama belum dihitung.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .price_database import ILLUSTRATIVE_PRICE_DISCLAIMER

RAB_COLUMNS = [
    "nomor",
    "uraian_material",
    "volume",
    "satuan",
    "harga_satuan",
    "jumlah_harga",
]

RAB_CSV_HEADERS = [
    "Nomor",
    "Uraian Material",
    "Volume",
    "Satuan",
    "Harga Satuan (Rp)",
    "Jumlah Harga (Rp)",
]

EXCLUDED_COST_COMPONENTS: List[Dict[str, Any]] = [
    {
        "komponen": "Upah Tenaga Kerja",
        "status": "Belum dihitung",
        "included_in_total": False,
        "keterangan": "Tidak dimasukkan ke total biaya material.",
    },
    {
        "komponen": "Overhead & Profit",
        "status": "Belum dihitung",
        "included_in_total": False,
        "keterangan": "Tidak dimasukkan ke total biaya material.",
    },
    {
        "komponen": "Pajak (PPN / PPh)",
        "status": "Belum dihitung",
        "included_in_total": False,
        "keterangan": "Tidak dimasukkan ke total biaya material.",
    },
]


class RABValidationError(ValueError):
    """Error validasi input item RAB (kuantitas, harga satuan, atau label)."""


def format_rupiah(amount: float) -> str:
    """Format angka ke string mata uang Rupiah (contoh: Rp 1.250.000)."""
    rounded = round(float(amount))
    return f"Rp {rounded:,.0f}".replace(",", ".")


def _parse_non_negative_number(value: Any, field_label: str, item_label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise RABValidationError(f"{field_label} pada '{item_label}' harus berupa angka valid.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise RABValidationError(
            f"{field_label} pada '{item_label}' tidak valid: {value!r}."
        ) from exc

    if math.isnan(num) or math.isinf(num):
        raise RABValidationError(
            f"{field_label} pada '{item_label}' tidak boleh NaN atau tak terhingga."
        )
    if num < 0:
        raise RABValidationError(
            f"{field_label} pada '{item_label}' tidak boleh negatif ({num})."
        )
    return num


def validate_rab_item(item: Dict[str, Any], index: int = 1) -> Dict[str, Any]:
    """Validasi satu item input RAB dan kembalikan bentuk ternormalisasi."""
    if not isinstance(item, dict):
        raise RABValidationError(f"Item ke-{index} harus berupa dictionary.")

    name = str(
        item.get("uraian_material") or item.get("name") or item.get("material") or ""
    ).strip()
    if not name:
        raise RABValidationError(f"Uraian material pada baris ke-{index} tidak boleh kosong.")

    unit = str(item.get("satuan") or item.get("unit") or "").strip()
    if not unit:
        raise RABValidationError(f"Satuan pada '{name}' tidak boleh kosong.")

    raw_qty = item.get("quantity", item.get("volume"))
    raw_price = item.get("unit_price", item.get("harga_satuan"))

    quantity = _parse_non_negative_number(raw_qty, "Kuantitas/Volume", name)
    unit_price = _parse_non_negative_number(raw_price, "Harga satuan", name)

    return {
        "material_id": str(item.get("material_id", "")).strip() or name.lower().replace(" ", "_"),
        "uraian_material": name,
        "quantity": quantity,
        "satuan": unit,
        "unit_price": unit_price,
        "status_harga": str(item.get("status_harga", "ILUSTRATIF")).strip() or "ILUSTRATIF",
    }


def validate_rab_items(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validasi seluruh daftar item RAB."""
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise RABValidationError("Daftar item RAB harus berupa list/sequence.")
    return [validate_rab_item(item, index=i) for i, item in enumerate(items, start=1)]


def calculate_rab(
    items: Sequence[Dict[str, Any]],
    assumptions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Hitung RAB biaya material berdasarkan daftar item tervalidasi.

    Menggunakan rumus:
        subtotal = quantity * unit_price
        total_cost = sum(item["subtotal"] for item in items)
    """
    validated = validate_rab_items(items)

    calculated_items: List[Dict[str, Any]] = []
    table_rows: List[Dict[str, Any]] = []
    volume_by_unit: Dict[str, float] = {}

    for idx, item in enumerate(validated, start=1):
        quantity = item["quantity"]
        unit_price = item["unit_price"]
        subtotal = quantity * unit_price

        enriched = {
            **item,
            "nomor": idx,
            "volume": quantity,
            "harga_satuan": unit_price,
            "subtotal": subtotal,
            "jumlah_harga": subtotal,
        }
        calculated_items.append(enriched)

        table_rows.append(
            {
                "nomor": idx,
                "uraian_material": item["uraian_material"],
                "volume": quantity,
                "satuan": item["satuan"],
                "harga_satuan": unit_price,
                "jumlah_harga": subtotal,
            }
        )

        unit = item["satuan"]
        volume_by_unit[unit] = volume_by_unit.get(unit, 0.0) + quantity

    total_cost = sum(item["subtotal"] for item in calculated_items)
    active_items = [item for item in calculated_items if item["quantity"] > 0]
    highest_cost_item = (
        max(active_items, key=lambda x: x["subtotal"]) if active_items else None
    )

    default_assumptions = [
        ILLUSTRATIVE_PRICE_DISCLAIMER,
        "Kuantitas material berasal dari modul estimasi material terpisah atau input simulasi pengguna.",
        "Total biaya hanya mencakup BIAYA MATERIAL; upah tenaga kerja, overhead, dan pajak belum dihitung dan tidak dimasukkan ke total.",
        "Hasil RAB ini bersifat estimasi awal (prototype) dan tidak menggantikan perhitungan quantity surveyor profesional.",
    ]
    if assumptions:
        default_assumptions.extend(assumptions)

    return {
        "items": calculated_items,
        "table": table_rows,
        "summary": {
            "total_material_cost": float(total_cost),
            "total_cost": float(total_cost),
            "total_items": len(calculated_items),
            "active_items": len(active_items),
            "volume_by_unit": volume_by_unit,
            "highest_cost_material": (
                {
                    "uraian_material": highest_cost_item["uraian_material"],
                    "jumlah_harga": highest_cost_item["subtotal"],
                }
                if highest_cost_item
                else None
            ),
            "cost_scope": "material_only",
        },
        "excluded_cost_components": EXCLUDED_COST_COMPONENTS,
        "assumptions": default_assumptions,
    }


def export_rab_to_csv(
    rab_result: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
    include_notes: bool = True,
) -> str:
    """Ekspor tabel RAB ke format CSV (mengembalikan string CSV dan opsional menulis file)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(RAB_CSV_HEADERS)
    for row in rab_result.get("table", []):
        writer.writerow(
            [
                row["nomor"],
                row["uraian_material"],
                f"{float(row['volume']):.2f}",
                row["satuan"],
                f"{float(row['harga_satuan']):.2f}",
                f"{float(row['jumlah_harga']):.2f}",
            ]
        )

    total_cost = float(rab_result.get("summary", {}).get("total_material_cost", 0.0))
    writer.writerow(["", "TOTAL BIAYA MATERIAL", "", "", "", f"{total_cost:.2f}"])

    if include_notes:
        writer.writerow([])
        writer.writerow(["CATATAN & BATASAN"])
        writer.writerow(["Status Harga", "Harga awal bersifat ILUSTRATIF (bukan harga pasar terverifikasi) kecuali diubah pengguna."])
        writer.writerow(["Cakupan Total", "Hanya Biaya Material. Upah Tenaga Kerja, Overhead, dan Pajak BELUM dihitung dan TIDAK masuk total."])
        writer.writerow(["Disclaimer", "Estimasi prototype otomatis, tidak dijamin 100% akurat terhadap kondisi lapangan."])

    csv_content = buffer.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(csv_content, encoding="utf-8-sig")

    return csv_content
