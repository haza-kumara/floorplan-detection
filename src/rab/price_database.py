"""Database harga satuan material konstruksi sederhana (harga awal ilustratif)."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

DEFAULT_PRICES_PATH = Path("data/material_prices.csv")

ILLUSTRATIVE_PRICE_DISCLAIMER = (
    "PERHATIAN: Seluruh harga satuan awal pada database ini adalah HARGA ILUSTRATIF "
    "untuk keperluan simulasi prototype, BUKAN harga pasar aktual atau terverifikasi. "
    "Pengguna wajib menyesuaikan harga satuan sesuai lokasi, merek, dan survei pasar terbaru."
)


@dataclass(frozen=True)
class MaterialPriceEntry:
    """Satu baris referensi harga satuan material."""

    material_id: str
    uraian_material: str
    satuan: str
    unit_price: float
    is_illustrative: bool = True
    status_harga: str = "ILUSTRATIF"
    catatan: str = ""
    kg_per_unit: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


MATERIAL_ALIASES: Dict[str, str] = {
    "semen mortar": "semen",
    "semen plester": "semen",
    "pasir mortar": "pasir",
    "pasir plester": "pasir",
}


def _normalize_key(text: str) -> str:
    return " ".join(text.strip().lower().replace("_", " ").replace("-", " ").split())


class MaterialPriceDatabase:
    """Pengelola database harga material sederhana berbasis CSV dengan dukungan edit harga."""

    def __init__(self, entries: List[MaterialPriceEntry]) -> None:
        self._entries: Dict[str, MaterialPriceEntry] = {}
        self._name_index: Dict[str, str] = {}
        for entry in entries:
            self._register(entry)

    def _register(self, entry: MaterialPriceEntry) -> None:
        self._entries[entry.material_id] = entry
        self._name_index[_normalize_key(entry.material_id)] = entry.material_id
        self._name_index[_normalize_key(entry.uraian_material)] = entry.material_id

    @classmethod
    def from_csv(cls, csv_path: Union[str, Path] = DEFAULT_PRICES_PATH) -> "MaterialPriceDatabase":
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Database harga material tidak ditemukan: {path}")

        entries: List[MaterialPriceEntry] = []
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                material_id = str(row["material_id"]).strip()
                uraian = str(row["uraian_material"]).strip()
                satuan = str(row["satuan"]).strip()
                price = float(row["harga_satuan_ilustratif"])
                status = str(row.get("status_harga", "ILUSTRATIF")).strip() or "ILUSTRATIF"
                catatan = str(row.get("catatan", "")).strip()
                raw_kg = str(row.get("kg_per_satuan", "") or "").strip()
                kg_per_unit = float(raw_kg) if raw_kg else None
                entries.append(
                    MaterialPriceEntry(
                        material_id=material_id,
                        uraian_material=uraian,
                        satuan=satuan,
                        unit_price=price,
                        is_illustrative=(status.upper() == "ILUSTRATIF"),
                        status_harga=status,
                        catatan=catatan,
                        kg_per_unit=kg_per_unit,
                    )
                )
        return cls(entries)

    def list_entries(self) -> List[MaterialPriceEntry]:
        return list(self._entries.values())

    def get(self, identifier: str) -> Optional[MaterialPriceEntry]:
        if identifier in self._entries:
            return self._entries[identifier]
        norm = _normalize_key(identifier)
        mat_id = self._name_index.get(norm)
        if mat_id is None:
            alias_id = MATERIAL_ALIASES.get(norm)
            if alias_id and alias_id in self._entries:
                return self._entries[alias_id]
        return self._entries.get(mat_id) if mat_id else None

    def get_unit_price(self, identifier: str, default: float = 0.0) -> float:
        entry = self.get(identifier)
        return entry.unit_price if entry is not None else float(default)

    def update_unit_price(
        self,
        identifier: str,
        new_price: float,
        mark_as_custom: bool = True,
    ) -> MaterialPriceEntry:
        """Perbarui harga satuan untuk material tertentu di memori."""
        if not isinstance(new_price, (int, float)) or isinstance(new_price, bool):
            raise ValueError("Harga satuan harus berupa angka.")
        if new_price < 0:
            raise ValueError("Harga satuan tidak boleh bernilai negatif.")

        entry = self.get(identifier)
        if entry is None:
            raise KeyError(f"Material '{identifier}' tidak ditemukan di database harga.")

        updated = MaterialPriceEntry(
            material_id=entry.material_id,
            uraian_material=entry.uraian_material,
            satuan=entry.satuan,
            unit_price=float(new_price),
            is_illustrative=not mark_as_custom,
            status_harga="DIUBAH PENGGUNA" if mark_as_custom else entry.status_harga,
            catatan="Harga disesuaikan oleh pengguna" if mark_as_custom else entry.catatan,
            kg_per_unit=entry.kg_per_unit,
        )
        self._register(updated)
        return updated

    def to_records(self) -> List[Dict[str, object]]:
        return [e.to_dict() for e in self._entries.values()]
