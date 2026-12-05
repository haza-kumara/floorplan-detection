# Laporan Audit Dataset (X & Y) — Anggota 1

**Sumber Dataset:** `asutoshprad/floor-plan-dataset` (Kaggle, turunan rasterisasi SVG dari CVC-FP)  
**Direktori:** `dataset/raw/X` dan `dataset/raw/Y`  
**Artefak Audit:** [`results/audit/audit_summary.json`](../results/audit/audit_summary.json)  
**Skrip Audit:** [`src/data/audit_dataset.py`](../src/data/audit_dataset.py)

---

## 1. Ringkasan Eksekutif & Keputusan Validitas

| Pemeriksaan | Hasil Audit Terukur | Status |
|---|---|---|
| Jumlah file X & Y | `X = 121`, `Y = 121` | Valid |
| File pairing (`<id>.png` ↔ `<id> (2).png`) | `121 / 121` cocok (`x_only = []`, `y_only = []`) | Valid |
| File korup / tidak terbaca | `0` (`unreadable = []`) | Valid |
| Kecocokan dimensi spasial `(W, H)` X vs Y | `0` mismatch (`121 / 121` identik) | Valid |
| Format & tipe data gambar | `X`: 117 PNG + 4 JPEG (`uint8`); `Y`: 121 PNG (`uint8`) | Valid |
| Variasi channel warna `X` | `L`: 13, `RGB`: 91, `RGBA`: 17 (alpha 100% opaque = 255) | Perlu normalisasi ke RGB |
| Channel warna `Y` | `RGB`: 121 | Valid |
| Semantik label `Y` untuk **multiclass 6-warna fixed RGB** | **TIDAK VALID** (terjadi *per-image FusionCharts palette shifting*) | Ditolak |
| Semantik label `Y` untuk **`binary_wall` (`#AFD8F8`)** | **VALID** pada `121 / 121` gambar | **Disetujui (Utama)** |
| Semantik label `Y` untuk **`multiclass_3` (`bg`, `wall`, `interior_other`)** | **VALID** pada `121 / 121` gambar | Disetujui (Opsional) |

---

## 2. Audit Kuantitas, Dimensi, Format, dan Channel

- **Pairing:** Seluruh 121 gambar input pada `dataset/raw/X` bernama `<id>.png` (`1.png`–`121.png`), dan pasangannya pada `dataset/raw/Y` bernama `<id> (2).png` (`1 (2).png`–`121 (2).png`). Fungsi `pair_image_mask_files()` menormalkan akhiran ` (2)` sehingga seluruh 121 pasangan cocok 1-to-1.
- **Dimensi Spasial:**
  - Lebar (`width`): minimum `1027 px`, median `2480.0 px`, maksimum `5671 px`.
  - Tinggi (`height`): minimum `1229 px`, median `3508.0 px`, maksimum `7383 px`.
  - Seluruh 121 pasang memiliki ukuran `(W, H)` antara `X` dan `Y` yang persis sama (`dimension_mismatches = []`).
- **Format & Channel:**
  - `X`: 117 file ter-encode sebagai PNG dan 4 file berekstensi `.png` sebenarnya berformat internal JPEG. Mode warna bervariasi: `L` (grayscale, 13 gambar), `RGB` (91 gambar), dan `RGBA` (17 gambar, seluruhnya memiliki alpha minimum = 255 / 0% transparan). Oleh karena itu, preprocessing wajib mengonversi seluruh input `X` menjadi `(H, W, 3)` RGB `uint8` sebelum normalisasi.
  - `Y`: 121/121 bertipe `PNG`, mode `RGB`, `uint8`.

---

## 3. Analisis Warna Unik & Temuan Kritis *Palette Shifting* pada `Y`

### 3.1. Anti-Aliasing Rasterisasi SVG
- Jumlah nilai RGB unik mentah per gambar `Y` berkisar antara **538** hingga **2.363** (median **1.137** warna unik).
- Namun **99,875%** (`0.99875`) dari total seluruh piksel pada 121 mask `Y` berasal dari tepat **8 warna kanonik palet FusionCharts**, sedangkan **0,125%** (`0.00125`) sisanya adalah piksel transisi *anti-aliasing* di sepanjang batas poligon SVG.

### 3.2. Distribusi Warna Global pada 121 Mask `Y`

| RGB | Hex | Persentase Piksel Global | Keterangan Audit |
|---|---|---|---|
| `(0, 0, 0)` | `#000000` | `86.5956%` | Background / luar bangunan (invarian 121/121 gambar) |
| `(0, 142, 142)` | `#008E8E` | `5.7909%` | Warna bergeser (*shifted*): dominan di 59 gambar |
| `(255, 142, 70)` | `#FF8E46` | `4.8834%` | Warna bergeser (*shifted*): dominan di 59 gambar |
| `(175, 216, 248)` | `#AFD8F8` | `1.5994%` | **Dinding / Wall** (invarian 121/121 gambar, SVG index 0) |
| `(246, 189, 15)` | `#F6BD0F` | `0.5100%` | Warna bergeser (*shifted*): dominan di 1 gambar (`40`) |
| `(139, 186, 0)` | `#8BBA00` | `0.3057%` | Warna bergeser (*shifted*): dominan di 1 gambar (`67`) |
| `(214, 70, 70)` | `#D64646` | `0.1895%` | Warna bergeser (*shifted*): dominan di 1 gambar (`85`) |
| `anti_aliasing_other` | — | `0.1250%` | Piksel tepi anti-aliasing SVG |
| `(142, 70, 142)` | `#8E468E` | `0.0004%` | Warna bergeser (*shifted*) tambahan (terlihat pada sampel `85`) |

### 3.3. Bukti *Per-Image Palette Shifting*
Skrip konversi SVG-ke-PNG pada dataset Kaggle menetapkan palet warna FusionCharts **berdasarkan urutan kemunculan elemen di dalam masing-masing file SVG**, bukan berdasarkan kelas semantik tetap:

- **Warna dominan non-hitam (area ruangan interior terbesar) tidak konsisten antar gambar:**
  - `(0, 142, 142)` Teal: dominan pada **59 gambar** (contoh: ID `1`).
  - `(255, 142, 70)` Orange: dominan pada **59 gambar** (contoh: ID `10`, `100`).
  - `(246, 189, 15)` Yellow: dominan pada **1 gambar** (ID `40`).
  - `(139, 186, 0)` Green: dominan pada **1 gambar** (ID `67`).
  - `(214, 70, 70)` Red: dominan pada **1 gambar** (ID `85`).

**Konsekuensi:** Jika label kelas dikarang dengan mengasumsikan `(0,142,142) = Room` dan `(255,142,70) = Door`, maka lebih dari setengah dataset (`62/121` gambar) akan memiliki label yang tertukar secara fatal.

### 3.4. Invariansi Kelas Dinding (`(175, 216, 248)` / `#AFD8F8`)
Sebaliknya, warna biru muda `(175, 216, 248)` selalu berada pada indeks pertama SVG dan **terbukti secara konsisten merepresentasikan dinding struktural pada 121/121 gambar**:
- Hadir pada **121 / 121** gambar (`wall_present_in_images = 121`).
- Persentase piksel dinding per gambar (setelah *tolerance snapping* `35.0`): min `0.2999%`, median `2.5060%`, max `5.8143%`.
- Median estimasi ketebalan kontur dinding: `27.28 px` (`18.06 px` pada ID `1` hingga `40.99 px` pada scan beresolusi tinggi ID `100`).

### 3.5. Sampel Representatif Bukti Audit

| ID | Resolusi `(W×H)` | Mode `X` | Warna Dominan Room (`Y`) | Wall `#AFD8F8` (`encoded %`) | Estimasi Tebal Dinding |
|---|---|---|---|---|---|
| `1` | `1950 × 1867` | `L` | `(0,142,142)` Teal | `3.6014%` | `18.06 px` |
| `10` | `3508 × 2480` | `RGB` | `(255,142,70)` Orange | `2.7103%` | `27.97 px` |
| `40` | `3508 × 2479` | `RGB` | `(246,189,15)` Yellow | `3.7582%` | `30.15 px` |
| `67` | `2479 × 3508` | `RGB` | `(139,186,0)` Green | `2.2107%` | `26.58 px` |
| `85` | `2479 × 3508` | `RGB` | `(214,70,70)` Red | `4.0474%` | `28.26 px` |
| `100` | `5671 × 7383` | `RGBA` | `(255,142,70)` Orange | `0.9945%` | `40.99 px` |

---

## 4. Bukti Visualisasi

Tiga figur audit otomatis telah dihasilkan di `results/visualizations/audit/`:
1. [`sample_pairs_overlay.png`](../results/visualizations/audit/sample_pairs_overlay.png) — Perbandingan 4 panel (`Input X`, `Raw Y`, `Extracted Wall #AFD8F8`, `Wall Overlay on X`) pada sampel normal & outlier (`1`, `10`, `40`, `67`, `85`, `100`).
2. [`palette_shift_evidence.png`](../results/visualizations/audit/palette_shift_evidence.png) — Grafik jumlah gambar per warna dominan (bukti *palette shifting*) serta distribusi piksel global.
3. [`class_distribution_and_dimensions.png`](../results/visualizations/audit/class_distribution_and_dimensions.png) — Sebaran dimensi `Width × Height` dan histogram persentase piksel dinding pada 121 gambar.

---

## 5. Audit Duplikasi & Strategi Split Anti-Leakage

- **Duplikasi persis (MD5):** `0` grup (`exact_md5_duplicate_groups = []`).
- **Near-duplicate struktural (MAD grayscale 16×16 < 3.0):** terdeteksi kemiripan tata letak pada pasangan `5`–`6` serta klaster denah resolusi ultra-tinggi (`100`–`106`, `108`–`117`).
- **Solusi anti-leakage (`src/data/split_dataset.py`):** seluruh pasangan near-duplicate digabungkan menggunakan *Union-Find* ke dalam `105` grup independen sebelum dilakukan split deterministik (`seed = 42`, stratifikasi berdasarkan tier resolusi).
- **Hasil Split ([`dataset/splits/splits.json`](../dataset/splits/splits.json)):**
  - `train`: **73** pasangan (`std_res: 6`, `high_res: 66`, `ultra_hires: 1`)
  - `val`: **21** pasangan (`std_res: 2`, `high_res: 14`, `ultra_hires: 5`)
  - `test`: **27** pasangan (`std_res: 1`, `high_res: 14`, `ultra_hires: 12`)
  - Irisan antar split: **0** (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`).

---

## 6. Rekomendasi untuk Anggota 2 (Model & Training)

1. Gunakan mode **`binary_wall`** sebagai model utama (valid 100%, selaras dengan judul *Deteksi Elemen Struktural*, dan kompatibel langsung dengan pipeline evaluasi & Streamlit Anggota 3).
2. Konfigurasi model & loss yang direkomendasikan dari statistik piksel `binary_wall`:
   - `in_channels = 3` (seluruh `L`/`RGB`/`RGBA` sudah diseragamkan menjadi `(3, H, W)` `float32` `[0, 1]`).
   - `num_classes = 1` (logit tunggal per piksel).
   - Proporsi piksel global: `background (0) = 98.3525%`, `wall (1) = 1.6475%`.
   - Ketidakseimbangan kelas cukup tinggi → gunakan kombinasi **BCEWithLogitsLoss + Dice Loss** dengan **`pos_weight` sekitar `59.7`** (atau versi terklip `15.0–30.0` + Dice Loss untuk stabilitas gradien).
3. Mulai baseline di resolusi `256 × 256` (atau `512 × 512` jika waktu & memori memadai karena dinding tipis pada gambar `5671×7383` lebih terjaga di `512 × 512`).
