# Integrasi Inferensi U-Net ke Prototype Estimasi Material (`src/segmentation`)

Modul ini menghubungkan model **U-Net** hasil penelitian (*Semantic Segmentation pada Denah Arsitektur 2D Menggunakan U-Net untuk Deteksi Elemen Struktural*) ke pipeline prototype estimasi material konstruksi tanpa mengubah arsitektur model, hasil evaluasi, maupun aplikasi Streamlit utama.

---

## 1. Struktur Modul

- `src/segmentation/__init__.py` — Ekspor antarmuka publik.
- `src/segmentation/integrator.py` — Fungsi utama `predict_floorplan()`, kelas `FloorplanSegmenter`, caching checkpoint, dan generator visualisasi 4-panel.
- `src/segmentation/validation.py` — Validasi input gambar & parameter serta preprocessing yang konsisten dengan pipeline training.
- `src/segmentation/correction.py` — Utilitas inspeksi, penyesuaian threshold, koreksi manual mask (brush/region/add-remove/cleanup), dan ekspor bundle file.
- `src/segmentation/exceptions.py` — Hirarki exception deskriptif untuk error gambar, checkpoint, dan output model.

---

## 2. Cara Penggunaan Cepat

```python
from src.segmentation import predict_floorplan

result = predict_floorplan(
    image="dataset/raw/X/1.png",
    checkpoint_path="checkpoints/best_model.pth",
    generate_visualization=True,
    visualization_save_path="results/predictions/denah_1_seg.png",
)

binary_mask = result["mask"]            # np.ndarray (H_orig, W_orig), uint8 {0, 1}
probability_map = result["probability"] # np.ndarray (H_orig, W_orig), float32 [0.0, 1.0]
overlay_image = result["overlay"]       # np.ndarray (H_orig, W_orig, 3), uint8 RGB
vis_figure = result["visualization"]    # matplotlib.figure.Figure (4 panel)
meta = result["metadata"]
```

Atau menggunakan kelas stateful `FloorplanSegmenter` untuk memproses beberapa gambar tanpa memuat ulang checkpoint:

```python
from src.segmentation import FloorplanSegmenter

segmenter = FloorplanSegmenter(checkpoint_path="checkpoints/best_model.pth")
result = segmenter.predict("dataset/raw/X/10.png")
```

---

## 3. Kontrak Output

| Key | Tipe Data | Shape | Rentang / Nilai | Keterangan |
|---|---|---|---|---|
| `mask` | `np.ndarray (uint8)` | `(orig_H, orig_W)` | `{0, 1}` | `0 = background/non-wall`, `1 = wall` pada resolusi asli |
| `probability` | `np.ndarray (float32)` | `(orig_H, orig_W)` | `[0.0, 1.0]` | Peta probabilitas dinding (sigmoid) pada resolusi asli |
| `overlay` | `np.ndarray (uint8)` | `(orig_H, orig_W, 3)` | `[0, 255]` | Overlay mask dinding di atas gambar RGB asli |
| `visualization` | `Figure \| None` | — | — | Visualisasi 4-panel (Denah Asli, Probability Map, Binary Mask, Overlay) |
| `metadata` | `dict` | — | — | Resolusi asli/inferensi, rasio piksel dinding, catatan geometri & disclaimer |

---

## 4. Konsistensi Preprocessing & Penanganan Resolusi

1. **Normalisasi Format Gambar:** Input `str`/`Path`, `PIL.Image.Image`, atau `np.ndarray` divalidasi (`min_size=(16, 16)`). Gambar grayscale (`L`) dikonversi ke 3 channel RGB, dan PNG `RGBA` di-composite ke latar belakang putih `(255, 255, 255)` (konsisten dengan `src/data/preprocessing.py`).
2. **Resize Input:** Menggunakan `cv2.INTER_AREA` saat mengecilkan dan `cv2.INTER_LINEAR` saat memperbesar ke ukuran inferensi (default `(256, 256)` atau dari metadata checkpoint).
3. **Normalisasi Tensor:** `float32` dengan shape `(1, 3, H, W)` pada rentang `[0.0, 1.0]`.
4. **Pengembalian ke Resolusi Asli:**
   - `mask` dikembalikan ke `(orig_H, orig_W)` menggunakan **`cv2.INTER_NEAREST`** agar nilai tetap diskrit `{0, 1}`.
   - `probability` dikembalikan ke `(orig_H, orig_W)` menggunakan **`cv2.INTER_LINEAR`** agar transisi probabilitas tetap halus.

---

## 5. Penanganan Error

| Exception | Kondisi Pemicu |
|---|---|
| `InvalidFloorplanImageError` | Input `None`, path kosong/tidak ditemukan, file rusak, array kosong/`NaN`/`Inf`, ukuran `< 16x16` |
| `CheckpointNotFoundError` | File `checkpoints/best_model.pth` tidak ditemukan |
| `ModelArchitectureUnavailableError` | Kelas `UNet` di `src/models/unet.py` belum tersedia dan argumen `model`/`model_cls` tidak diberikan |
| `InvalidCheckpointError` | File checkpoint korup atau `state_dict` tidak cocok |
| `InvalidModelOutputError` | Output model mengandung `NaN`/`Inf` atau jumlah channel output tidak valid |

---

## 6. Inspeksi & Koreksi Manual Mask

Karena segmentasi berbasis deep learning bersifat probabilistik, modul menyediakan utilitas di `src/segmentation/correction.py`:

```python
from src.segmentation import (
    export_inspection_bundle,
    load_corrected_mask,
    rethreshold_probability,
)

# 1. Ubah threshold tanpa mengulang inferensi U-Net
mask_strict = rethreshold_probability(result["probability"], threshold=0.6)

# 2. Koreksi langsung via FloorplanSegmenter (brush, region, cleanup)
corrected = segmenter.correct_mask(
    image="dataset/raw/X/1.png",
    result=result,
    brush_strokes=[{"points": [(50, 50), (150, 50)], "radius": 6, "value": 1}],
    min_component_pixels=25,
)

# 3. Ekspor mask/overlay/heatmap agar dapat diperiksa & diedit pengguna di luar aplikasi
paths = export_inspection_bundle(corrected, output_dir="results/predictions/inspect")
edited_mask = load_corrected_mask(paths["mask"])
```

---

## 7. Batasan Teknis & Aturan Geometri

- **Bukan Luas Permukaan Vertikal Dinding:** Nilai `wall_pixel_count` pada metadata hanyalah statistik inspeksi luas piksel 2D dari atas (*top-down*). **Jangan pernah** menggunakan luas area piksel mask sebagai luas permukaan vertikal dinding pada perhitungan material. Modul estimasi material wajib mengekstrak panjang dinding (misalnya via *skeletonization* / garis tengah kontur) dan mengalikannya dengan faktor skala denah (meter/piksel) serta tinggi dinding.
- **Akurasi Probabilistik:** Hasil segmentasi tidak diklaim akurat sempurna. Selalu tampilkan overlay kepada pengguna untuk verifikasi sebelum menghasilkan estimasi material akhir.

---

## 8. Pengujian

Jalankan unit & integration tests dengan:

```powershell
.\venv\Scripts\python.exe -m pytest -v tests/test_segmentation_integration.py tests/test_anggota3.py tests/test_rab.py
```
