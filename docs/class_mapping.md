# Dokumentasi Validated Class Mapping — Anggota 1

**Implementasi:** [`src/data/class_mapping.py`](../src/data/class_mapping.py)  
**Laporan Audit:** [`docs/dataset_report.md`](./dataset_report.md)

---

## 1. Mengapa Mapping 6-Kelas Fixed-RGB Ditolak

Berdasarkan audit lengkap terhadap 121 mask `dataset/raw/Y`, warna poligon ruangan dan elemen sekunder bergeser per gambar akibat urutan elemen di file SVG asli (FusionCharts palette). Sebagai contoh, warna ruangan terbesar bernilai `(0, 142, 142)` pada 59 gambar, `(255, 142, 70)` pada 59 gambar, `(246, 189, 15)` pada gambar `40`, `(139, 186, 0)` pada gambar `67`, dan `(214, 70, 70)` pada gambar `85`. Oleh sebab itu, memetakan warna-warna tersebut ke kelas tetap (*room*, *door*, *window*) akan menghasilkan label palsu dan dilarang digunakan untuk supervised training.

---

## 2. Mode Class Mapping Tervalidasi

### Mode A: `binary_wall` (Default & Rekomendasi Utama)

| Class ID | Nama Kelas | RGB Sumber di `Y` | Hex | Warna Visualisasi (`color_map`) | Keterangan |
|---|---|---|---|---|---|
| `0` | `background` | Semua piksel selain dinding | `#000000` | `(0, 0, 0)` | Area non-dinding |
| `1` | `wall` | `(175, 216, 248)` (± toleransi Euclidean `35.0`) | `#AFD8F8` | `(175, 216, 248)` | Dinding struktural (invarian 121/121 gambar) |

- **Output U-Net:** `num_output_channels = 1` (tensor target shape `(B, 1, H, W)`, `torch.float32`, nilai `{0.0, 1.0}`).
- **Loss yang disarankan:** `BCEWithLogitsLoss(pos_weight=...) + DiceLoss`.

### Mode B: `multiclass_3` (Opsional)

| Class ID | Nama Kelas | RGB Sumber di `Y` | Warna Visualisasi (`color_map`) | Keterangan |
|---|---|---|---|---|
| `0` | `background` | `(0, 0, 0)` (± toleransi `35.0`) | `(0, 0, 0)` | Latar belakang luar denah |
| `1` | `wall` | `(175, 216, 248)` (± toleransi `35.0`) | `(175, 216, 248)` | Dinding struktural |
| `2` | `interior_other` | Semua piksel non-hitam & non-dinding | `(0, 142, 142)` | Gabungan ruang interior/bukaan yang teranotasi |

- **Output U-Net:** `num_output_channels = 3` (tensor target shape `(B, H, W)`, `torch.int64`, nilai `{0, 1, 2}`).
- **Loss yang disarankan:** `CrossEntropyLoss` (opsional dengan class weights).

---

## 3. Penanganan Anti-Aliasing (*Tolerance Snapping*)

Sekitar `0.125%` piksel di tepi poligon mask `Y` merupakan piksel *anti-aliasing* SVG (misalnya `(176, 215, 247)` di pinggir dinding `(175, 216, 248)`). `ClassMapping.encode_mask()` menggunakan jarak Euclidean RGB dengan ambang default **`tolerance = 35.0`**:
- Jarak Euclidean dari `(175, 216, 248)` ke warna kanonik terdekat berikutnya dalam palet tetap sangat jauh (`> 100` unit RGB), sehingga toleransi `35.0` aman menangkap piksel tepi dinding tanpa pernah mencampur kelas lain.
- Saat resize ke ukuran training (`256×256` atau `512×512`), encoding dilakukan pada mask resolusi penuh terlebih dahulu, lalu di-resize menggunakan **`cv2.INTER_NEAREST`** agar tidak memunculkan nilai kelas pecahan.

---

## 4. Kontrak Interface Antaranggota

### Untuk Anggota 2 (`src/training/`)
```python
from src.data import ClassMapping, create_dataloaders

mapping = ClassMapping(mode="binary_wall")
loaders = create_dataloaders(
    class_mapping=mapping,
    image_size=(256, 256),
    batch_size=4,
    seed=42,
)
# images: (B, 3, H, W) torch.float32 in [0.0, 1.0]
# masks : (B, 1, H, W) torch.float32 in {0.0, 1.0}
```
Saat menyimpan `checkpoints/best_model.pth`, sertakan `mapping.to_metadata()` (`in_channels=3`, `num_classes=1`, `class_names`, `color_map`) agar otomatis terbaca oleh `load_checkpoint()` milik Anggota 3.

### Untuk Anggota 3 (`src/inference/` & `src/evaluation/`)
- `evaluate_dataloader()` kompatibel langsung dengan `loaders["test"]` (karena target binary berbentuk `(B, 1, H, W)` disqueeze ke `(H, W)` oleh `evaluate_dataloader`).
- Untuk `evaluate_directory()` pada folder mentah `dataset/raw/Y` (mask RGB), gunakan `mask_loader` dari `ClassMapping`:
  ```python
  from src.data import ClassMapping, load_rgb_mask
  mapping = ClassMapping(mode="binary_wall")
  mask_loader = lambda p: mapping.encode_mask(load_rgb_mask(p))
  ```
