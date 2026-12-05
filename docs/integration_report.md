# Laporan Integrasi & Percobaan End-to-End

Dokumen ini mencatat proses penggabungan seluruh branch fitur tim ke `feat/evaluation-app`, perbaikan kompatibilitas yang dilakukan, serta hasil pengujian dan percobaan aktual pada checkpoint terlatih.

---

## 1. Branch yang Diintegrasikan

| Branch Remote | Commit Hash | Cakupan Utama |
|---|---|---|
| `origin/feat/segmentation-integration` | `8c3d658` | `src/segmentation/` (`predict_floorplan`, `FloorplanSegmenter`, koreksi manual) + `src/rab/` (dari `feat/rab-app` `9a27af7`) |
| `origin/feat/unet-training` | `8aa48c0` | `src/data/` (identik dengan `feat/dataset-audit` `ee60798`), `src/models/unet.py`, `src/training/`, `checkpoints/best_model.pth`, `dataset/splits/splits.json` |
| `origin/feat/material-estimation` | `982e407` | `src/estimation/wall_materials.py` (`WallMeasurementInput`, `estimate_wall_materials`) |

### Resolusi Konflik Merge

1. **Merge `origin/feat/segmentation-integration`:** Fast-forward bersih (`25fbd08..8c3d658`).
2. **Merge `origin/feat/unet-training` (`0f760c6`):**
   - `app.py`: mempertahankan versi dengan tab RAB (`--ours`), lalu diperluas untuk auto-encode mask RGB dan status modul baru.
   - `main.py`, `tests/test_anggota3.py`, `README.md`: mengambil pembaruan baseline (`--theirs`) lalu ditambahkan subcommand evaluasi split, threshold tuning, dan integrasi penuh.
   - `.gitignore`: digabung (union) agar mengabaikan `venv/`, `.venv/`, `.venv-*/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.ipynb_checkpoints/`.
3. **Merge `origin/feat/material-estimation` (`208ce06`):** Konflik hanya pada `.gitignore` → diselesaikan dengan isi union yang sama.

---

## 2. Perbaikan Kompatibilitas Integrasi

1. **Test pasca-merge `UNet` (`tests/test_segmentation_integration.py`, commit `9a1fbf4`):**
   - Test `test_error_handling_for_invalid_inputs_and_checkpoints` awalnya mengasumsikan `src/models/unet.py` belum ada sehingga mengharapkan `ModelArchitectureUnavailableError` saat memuat checkpoint dummy. Setelah `UNet` di-merge, loading memicu `InvalidCheckpointError` (mismatch `state_dict`). Test diperbaiki menggunakan `monkeypatch` pada `src.inference.predict._try_import_unet` agar kedua jalur error (`InvalidCheckpointError` dan `ModelArchitectureUnavailableError`) teruji tanpa mengubah kode produksi `src/segmentation`.
2. **Konsistensi RGBA pada Inference (`src/inference/predict.py`):**
   - `load_image()` diperbarui dengan `_pil_to_rgb_white()` dan komposit alpha ndarray di atas latar putih `(255, 255, 255)` agar konsisten dengan `src/data/preprocessing.py::load_rgb_image()`.
3. **Kompatibilitas Checkpoint Lintas-OS Windows (`src/inference/predict.py`):**
   - `checkpoints/best_model.pth` dilatih di Linux dan menyimpan `pathlib.PosixPath` di metadata `config`. Pada Windows, `torch.load` gagal dengan `NotImplementedError: cannot instantiate 'PosixPath' on your system`. `load_checkpoint()` kini memetakan `PosixPath → WindowsPath` sementara saat `torch.load` di Windows.
4. **Adapter Output & Konversi Satuan RAB (`src/rab/`):**
   - `build_rab_items_from_estimation()` diperbarui untuk menerima output nyata `estimate_wall_materials()` (`materials: {"items": [...]}`, `assumptions: dict`, `measurement: dict`).
   - Ditambahkan kolom `kg_per_satuan` pada `data/material_prices.csv` (`semen: 50`, `mortar/bahan_plester/acian: 40`) dan `MATERIAL_ALIASES` (`semen mortar`, `semen plester`, `pasir mortar`, `pasir plester`) sehingga satuan `kg` otomatis terkonversi ke harga per `kg` tanpa mengubah kuantitas dari modul estimasi material.

---

## 3. Hasil Pengujian & Percobaan Terintegrasi

Environment: Python `3.12.16` (`.venv-py312`), `torch 2.15.0+cpu`, `opencv-python 5.1.0`, `streamlit 1.68.0`.

### 3.1. Unit, Integration & Streamlit Smoke Tests

```powershell
.\.venv-py312\Scripts\python.exe -m pytest -q
```

- **Hasil:** **`50 passed in 11.35s`** (mencakup seluruh test `src/data`, `src/models`, `src/training`, `src/segmentation`, `src/estimation`, `src/inference`, `src/evaluation`, `src/rab`, `tests/test_integration_pipeline.py`, dan `tests/test_app_smoke.py`).

### 3.2. Verifikasi CLI & DataLoader

```powershell
.\.venv-py312\Scripts\python.exe main.py check
.\.venv-py312\Scripts\python.exe -m src.data.dataloader
```

- Seluruh komponen pada `main.py check` berstatus `true`.
- DataLoader menghasilkan `train = 73`, `val = 21`, `test = 27` dengan nilai gambar `[0.0, 1.0]` dan mask `{0.0, 1.0}`.

### 3.3. Evaluasi Baseline & Tuning Threshold (`val` → `test`)

```powershell
# Reproduksi baseline test set (t = 0.50)
.\.venv-py312\Scripts\python.exe main.py evaluate --checkpoint checkpoints/best_model.pth --split test --threshold 0.5 --output-dir results/predictions/test_t050

# Tuning threshold pada validation set saja (test dilarang untuk tuning)
.\.venv-py312\Scripts\python.exe main.py tune-threshold --checkpoint checkpoints/best_model.pth --split val --output-dir results/predictions/threshold_sweep

# Evaluasi held-out test set menggunakan threshold terbaik dari val (t* = 0.60)
.\.venv-py312\Scripts\python.exe main.py evaluate --checkpoint checkpoints/best_model.pth --split test --threshold 0.6 --output-dir results/predictions/test_tuned
```

| Eksperimen | Split | Threshold | Pixel Acc | Precision | Recall | F1 / Dice | Mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline reproduksi | `test` (27) | `0.50` | `0.8289` | `0.0436` | `0.4967` | `0.0793` | `0.0423` |
| Validation sweep terbaik | `val` (21) | `0.60` | — | `0.0666` | `0.4031` | `0.1140` | `0.0621` |
| Evaluasi tuned | `test` (27) | `0.60` | `0.9063` | `0.0503` | `0.2950` | `0.0827` | `0.0451` |

### 3.4. Demo Prediksi & Integrasi End-to-End (`dataset/raw/X/9.png`)

```powershell
.\.venv-py312\Scripts\python.exe main.py predict --checkpoint checkpoints/best_model.pth --image dataset/raw/X/9.png --threshold 0.6 --output results/predictions/demo_9_prediction.png

.\.venv-py312\Scripts\python.exe main.py integrate --checkpoint checkpoints/best_model.pth --image dataset/raw/X/9.png --wall-length 40 --wall-height 3 --wall-thickness 0.12 --opening-area 8 --finish-sides 2 --threshold 0.6 --output-dir results/integration/demo_9
```

- **Segmentasi visual `9.png` (`t = 0.60`):** `wall_pixel_ratio = 23,56%` (statistik inspeksi 2D, bukan luas dinding vertikal).
- **Pengukuran manual ilustratif (`40 m × 3 m`, bukaan `8 m²`, tebal `0,12 m`, 2 sisi, waste `10%`):**
  - `gross_wall_area_m2 = 120,00 m²`, `net_wall_area_m2 = 112,00 m²`, `wall_volume_m3 = 13,44 m³`.
- **Total Biaya Material (harga ilustratif, tanpa upah/overhead/pajak):** `Rp 18.812.640` (`7` item material tersimpan di `results/integration/demo_9/rab.csv`).

---

## 4. Batasan & Pekerjaan Manual yang Tersisa

- **Kualitas model baseline:** Metrik foreground (`Mean IoU = 0.0451`) masih rendah karena model dilatih singkat (10 epoch CPU, `128 × 128`); perlu retraining resolusi lebih tinggi (`256–512 px`) di GPU jika ingin meningkatkan akurasi segmentasi.
- **Luaran non-kode KSM:** Pembuatan dokumen akhir `docs/final_report.pdf` (ekspor dari `docs/methodology.md`), poster/slide presentasi (dari `docs/presentation_outline.md`), dan rekaman video demo 3–5 menit masih perlu dikerjakan secara manual oleh tim.
