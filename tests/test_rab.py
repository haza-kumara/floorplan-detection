"""Unit & integration tests untuk modul RAB dan prototype estimasi material."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.rab import (
    DEFAULT_PRICES_PATH,
    RAB_COLUMNS,
    MaterialPriceDatabase,
    RABValidationError,
    build_rab_items_from_estimation,
    calculate_rab,
    export_rab_to_csv,
    get_sample_estimation_payload,
    parse_estimation_json,
    run_segmentation_and_material_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRICES_CSV = REPO_ROOT / DEFAULT_PRICES_PATH


def test_price_database_contains_all_8_required_illustrative_materials():
    db = MaterialPriceDatabase.from_csv(PRICES_CSV)
    required_ids = {
        "bata_merah",
        "bata_ringan",
        "semen",
        "pasir",
        "mortar",
        "bahan_plester",
        "acian",
        "cat",
    }
    entries = {e.material_id: e for e in db.list_entries()}
    assert required_ids.issubset(entries.keys())
    for mid in required_ids:
        assert entries[mid].is_illustrative is True
        assert entries[mid].status_harga == "ILUSTRATIF"
        assert entries[mid].unit_price > 0


def test_price_database_user_can_edit_unit_price_and_negative_rejected():
    db = MaterialPriceDatabase.from_csv(PRICES_CSV)
    updated = db.update_unit_price("semen", 75500)
    assert updated.unit_price == 75500.0
    assert updated.is_illustrative is False
    assert updated.status_harga == "DIUBAH PENGGUNA"
    assert db.get_unit_price("Semen") == 75500.0

    with pytest.raises(ValueError):
        db.update_unit_price("semen", -1000)


def test_calculate_rab_formula_columns_and_excluded_components():
    items = [
        {"uraian_material": "Bata Merah", "quantity": 1000, "satuan": "buah", "unit_price": 1000},
        {"uraian_material": "Semen", "quantity": 10, "satuan": "sak", "unit_price": 70000},
        {"uraian_material": "Pasir", "quantity": 2.5, "satuan": "m3", "unit_price": 300000},
    ]
    res = calculate_rab(items)

    # Verifikasi subtotal = quantity * unit_price dan total_cost = sum(subtotal)
    assert res["items"][0]["subtotal"] == 1_000_000.0
    assert res["items"][1]["subtotal"] == 700_000.0
    assert res["items"][2]["subtotal"] == 750_000.0
    assert res["summary"]["total_cost"] == 2_450_000.0
    assert res["summary"]["total_material_cost"] == 2_450_000.0
    assert res["summary"]["cost_scope"] == "material_only"

    # Verifikasi 6 kolom tabel RAB wajib
    for idx, row in enumerate(res["table"], start=1):
        assert list(row.keys()) == RAB_COLUMNS
        assert row["nomor"] == idx

    # Verifikasi pemisahan biaya non-material (tidak masuk total)
    excluded = {c["komponen"]: c for c in res["excluded_cost_components"]}
    assert "Upah Tenaga Kerja" in excluded
    assert "Overhead & Profit" in excluded
    assert "Pajak (PPN / PPh)" in excluded
    assert all(c["included_in_total"] is False for c in excluded.values())


@pytest.mark.parametrize(
    "bad_item",
    [
        {"uraian_material": "", "quantity": 10, "satuan": "sak", "unit_price": 50000},
        {"uraian_material": "Semen", "quantity": 10, "satuan": "", "unit_price": 50000},
        {"uraian_material": "Semen", "quantity": -1, "satuan": "sak", "unit_price": 50000},
        {"uraian_material": "Semen", "quantity": 10, "satuan": "sak", "unit_price": -500},
        {"uraian_material": "Semen", "quantity": math.nan, "satuan": "sak", "unit_price": 50000},
        {"uraian_material": "Semen", "quantity": 10, "satuan": "sak", "unit_price": math.inf},
        {"uraian_material": "Semen", "quantity": "abc", "satuan": "sak", "unit_price": 50000},
    ],
)
def test_calculate_rab_input_validation(bad_item):
    with pytest.raises(RABValidationError):
        calculate_rab([bad_item])


def test_export_rab_to_csv(tmp_path: Path):
    db = MaterialPriceDatabase.from_csv(PRICES_CSV)
    payload = get_sample_estimation_payload()
    rab_items, assumptions, _ = build_rab_items_from_estimation(payload, price_db=db)
    rab_res = calculate_rab(rab_items, assumptions=assumptions)

    out_csv = tmp_path / "rab_export.csv"
    csv_text = export_rab_to_csv(rab_res, output_path=out_csv)
    assert out_csv.exists() and out_csv.stat().st_size > 0

    rows = list(csv.reader(io.StringIO(csv_text)))
    assert rows[0] == [
        "Nomor",
        "Uraian Material",
        "Volume",
        "Satuan",
        "Harga Satuan (Rp)",
        "Jumlah Harga (Rp)",
    ]
    assert any("TOTAL BIAYA MATERIAL" in r for r in rows)
    assert any("ILUSTRATIF" in " ".join(r) for r in rows)
    assert any("Upah Tenaga Kerja" in " ".join(r) for r in rows)


def test_parse_estimation_json_and_price_override():
    db = MaterialPriceDatabase.from_csv(PRICES_CSV)
    raw = json.dumps(
        {
            "assumptions": ["Tinggi dinding 3 m"],
            "materials": [
                {"material_id": "cat", "name": "Cat", "quantity": 12, "unit": "liter"},
                {"material_id": "acian", "name": "Acian", "quantity": 5, "unit": "sak"},
            ],
        }
    )
    parsed = parse_estimation_json(raw)
    items, assumptions, _ = build_rab_items_from_estimation(
        parsed,
        price_db=db,
        price_overrides={"cat": 80000.0},
    )
    assert assumptions == ["Tinggi dinding 3 m"]
    assert items[0]["unit_price"] == 80000.0
    assert items[0]["status_harga"] == "DIUBAH PENGGUNA"
    assert items[1]["unit_price"] == db.get_unit_price("acian")


def test_end_to_end_pipeline_integration_with_external_estimator():
    class _MockSegModel:
        def __call__(self, x: np.ndarray) -> np.ndarray:
            b, _, h, w = x.shape
            logits = np.full((b, 1, h, w), -2.0, dtype=np.float32)
            logits[:, :, 4:20, 4:20] = 3.0
            return logits

    def _mock_material_estimator(pred_mask: np.ndarray):
        wall_pixels = int(np.sum(pred_mask > 0))
        return {
            "assumptions": [f"Terdeteksi {wall_pixels} piksel dinding dari mask segmentasi."],
            "materials": [
                {"material_id": "bata_merah", "name": "Bata Merah", "quantity": 500, "unit": "buah"},
                {"material_id": "semen", "name": "Semen", "quantity": 6, "unit": "sak"},
            ],
        }

    db = MaterialPriceDatabase.from_csv(PRICES_CSV)
    img = np.full((32, 32, 3), 240, dtype=np.uint8)
    out = run_segmentation_and_material_pipeline(
        image=img,
        material_estimator=_mock_material_estimator,
        model=_MockSegModel(),
        price_db=db,
        image_size=(32, 32),
    )
    assert out["pred_mask"].shape == (32, 32)
    assert out["rab"]["summary"]["total_material_cost"] == 500 * 1000 + 6 * 70000
    assert len(out["rab"]["table"]) == 2
