# Metodologi Teknis — Semantic Segmentation Denah Arsitektur 2D Menggunakan U-Net

> Dokumen ini merupakan bahan inti untuk **Laporan Akhir Teknis (`docs/final_report.pdf`)** berdasarkan hasil audit dataset, pelatihan baseline, dan eksperimen evaluasi aktual pada repository ini.

---

## 1. Latar Belakang & Rumusan Masalah

Denah arsitektur 2D memuat informasi spasial elemen struktural bangunan (khususnya dinding struktural). Ekstraksi manual elemen struktural dari gambar raster denah memakan waktu dan rentan kesalahan. Proyek ini membangun sistem *semantic segmentation* berbasis **U-Net** (PyTorch) untuk memetakan piksel dinding pada denah 2D secara otomatis, lengkap dengan validasi dataset, evaluasi metrik kuantitatif, analisis kegagalan, integrasi prototype estimasi material & RAB, serta aplikasi web **Streamlit**.

## 2. Dataset & Hasil Audit (`src/data/`)

- **Sumber Dataset:** Kaggle — Floor Plan Dataset (`asutoshprad/floor-plan-dataset`, turunan rasterisasi SVG dari CVC-FP).
- **Struktur Mentah:** `dataset/raw/X/` (`1.png`–`121.png`) dan `dataset/raw/Y/` (`1 (2).png`–`121 (2).png`).
- **Hasil Audit Terukur (`docs/dataset_report.md`, `results/audit/audit_summary.json`):**
  - **Pasangan valid:** `121 / 121` cocok 1-to-1, `0` file tidak terbaca, `0` ketidakcocokan dimensi `(W, H)` antara `X` dan `Y`.
  - **Dimensi spasial:** lebar `1.027–5.671 px` (median `2.480 px`), tinggi `1.229–7.383 px` (median `3.508 px`).
  - **Channel warna `X`:** `L` (13 gambar), `RGB` (91 gambar), `RGBA` (17 gambar) → dinormalisasi ke 3-channel RGB (dengan komposit latar putih untuk gambar transparan).
  - **Temuan kritis *palette shifting* pada `Y`:** Warna interior ruangan berubah-ubah antar gambar akibat urutan elemen SVG palet FusionCharts (`(0,142,142)` dominan di 59 gambar, `(255,142,70)` di 59 gambar, sisanya kuning/hijau/merah). Oleh karena itu, mapping multiclass fixed-RGB **ditolak** karena menciptakan label palsu.
  - **Label tervalidasi (`binary_wall`):** Warna dinding `#AFD8F8` / `(175, 216, 248)` hadir secara invarian pada `121 / 121` gambar (proporsi global piksel dinding `1,6475%`, background `98,3525%`). Encoding menggunakan jarak Euclidean RGB dengan toleransi `35.0` untuk menangani piksel *anti-aliasing* SVG (`0,125%`).
  - **Split anti-leakage (`dataset/splits/splits.json`, `seed = 42`):** Pengelompokan *near-duplicate* menghasilkan `105` grup independen yang dibagi menjadi **`train = 73`**, **`val = 21`**, **`test = 27`** dengan `0` irisan antar split.

## 3. Preprocessing & Augmentasi

- **Input Image (`X`):** Konversi konsisten ke `(H, W, 3)` uint8 RGB (RGBA dikomposit di atas latar putih `(255, 255, 255)` baik pada training maupun inference), resize menggunakan `cv2.INTER_AREA` (downscale) atau `cv2.INTER_LINEAR` (upscale), dan normalisasi ke `float32` `[0, 1]` berbentuk `(3, H, W)`.
- **Ground Truth Mask (`Y`):** Encoding `binary_wall` dilakukan pada resolusi penuh terlebih dahulu, lalu di-resize menggunakan **nearest-neighbor (`cv2.INTER_NEAREST`)** agar nilai kelas tetap diskrit `{0, 1}`.
- **Augmentasi Geometris Sinkron:** Flip horizontal/vertikal dan rotasi 90° diterapkan secara identik pada `(X, Y)` khusus untuk split `train`, ditambah jitter kecerahan ringan hanya pada `X`.

## 4. Arsitektur U-Net & Pelatihan (`src/models/unet.py`, `src/training/`)

- **Arsitektur:** U-Net simetris (`features = (32, 64, 128, 256)`) terdiri dari 4 tahap Encoder (`DoubleConv: Conv2d → BatchNorm2d → ReLU × 2` + `MaxPool2d`), Bottleneck (`512` channel), 4 tahap Decoder (`ConvTranspose2d` + skip connection concatenation + `DoubleConv`), dan Output Head `Conv2d(32, 1, kernel_size=1)`.
- **Konfigurasi & Hasil Training Baseline:**

| Parameter | Nilai Aktual |
|---|---|
| Task | Binary Wall Segmentation (`binary_wall`) |
| Input / Output | RGB `128 × 128` (`in_channels=3`) → `num_classes=1` logit |
| Split | `train = 73`, `val = 21`, `test = 27` (`seed = 42`) |
| Loss Function | `BCEWithLogitsLoss(pos_weight=20.0) + Dice Loss` |
| Optimizer & LR | `Adam`, `lr = 1e-3`, `batch_size = 4` |
| Device & Epoch | CPU, `10` epoch (checkpoint terbaik: **epoch 9**) |
| Best Validation Loss | `1.504650` (`checkpoints/best_model.pth`) |
| Grafik Loss | `results/training/training_history.png` |

## 5. Pipeline Inference, Evaluasi & Analisis Kegagalan (`src/inference/`, `src/evaluation/`)

### 5.1. Inference (`src/inference/predict.py`)

1. Memuat `checkpoints/best_model.pth` beserta metadata (`in_channels=3`, `num_classes=1`, `image_size=(128, 128)`, `class_names`, `color_map`), termasuk dukungan lintas-platform Windows untuk metadata path dari Linux.
2. Menjalankan preprocessing konsisten (komposit RGBA putih + resize `INTER_AREA`/`INTER_LINEAR`).
3. Forward pass dalam mode `model.eval()` dan `torch.no_grad()`, lalu konversi logit binary via sigmoid dan threshold $\tau$.
4. Mengembalikan mask ke dimensi asli via `cv2.INTER_NEAREST` dan membuat visualisasi 4-panel (Input, Ground Truth, Predicted Mask, Overlay).

### 5.2. Metrik Evaluasi (`src/evaluation/metrics.py`)

- **Pixel Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$
- **Precision:** $\frac{TP}{TP + FP}$
- **Recall:** $\frac{TP}{TP + FN}$
- **F1-Score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
- **IoU (Jaccard):** $\frac{TP}{TP + FP + FN}$
- **Dice Score:** $\frac{2TP}{2TP + FP + FN}$

### 5.3. Hasil Evaluasi Test Set & Tuning Threshold pada Validation Set

Tuning threshold dilakukan **khusus pada validation set (`val`, 21 gambar)** melalui `main.py tune-threshold` (`t ∈ {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95}`). Threshold terbaik berdasarkan mean IoU validasi adalah **`t* = 0.60`** (`val mean_iou = 0.062090`, `val mean_dice = 0.113983`, `val micro_iou = 0.082476`).

Evaluasi pada **held-out test set (`27` gambar)**:

| Metrik | Test (`t = 0.50`) | Test (`t* = 0.60`) |
|---|---:|---:|
| Pixel Accuracy | `0.828864` (± `0.125593`) | `0.906270` (± `0.084883`) |
| Precision | `0.043588` (± `0.033312`) | `0.050267` (± `0.051408`) |
| Recall | `0.496661` (± `0.352048`) | `0.295000` (± `0.303671`) |
| F1-Score | `0.079305` (± `0.060329`) | `0.082658` (± `0.082378`) |
| Dice Score | `0.079305` (± `0.060329`) | `0.082658` (± `0.082378`) |
| Mean IoU | `0.042313` (± `0.032589`) | `0.045065` (± `0.045490`) |
| Confusion Matrix `[[TN, FP], [FN, TP]]` | `[[361653, 73479], [2226, 5010]]` | `[[397384, 37748], [3715, 3521]]` |

### 5.4. Analisis Kegagalan

- **Over-segmentation pada `t = 0.50`:** Kombinasi `pos_weight = 20.0` dan training singkat menghasilkan `73.479` piksel False Positive (`Precision = 0.0436`). Menaikkan threshold ke `t* = 0.60` memangkas False Positive menjadi `37.748` piksel dan menaikkan Mean IoU ke `0.0451`, tetapi menurunkan Recall dari `0.4967` menjadi `0.2950`.
- **Kegagalan total pada sampel ultra-high-res (`IoU = 0.0`):** Lima sampel uji dengan skor terendah adalah ID **`104`, `108`, `109`, `110`, `111`** (semuanya memiliki `Pixel Accuracy > 99%` namun `IoU = 0.0`). Sampel-sampel tersebut beresolusi sangat besar (`~5671 × 7383 px`) dengan garis dinding tipis (`< 1%` total piksel), sehingga ketika diperkecil ke `128 × 128` detail dinding hampir hilang.
- **Kesimpulan objektif:** Pipeline end-to-end tervalidasi berjalan konsisten dan bebas data leakage, tetapi performa baseline 10 epoch CPU (`128 × 128`) masih rendah untuk produksi; peningkatan utama membutuhkan resolusi `256–512 px` dan durasi training lebih panjang pada GPU.

## 6. Aplikasi Streamlit & Integrasi Estimasi Material / RAB (`app.py`, `src/rab/`)

Aplikasi Streamlit (`app.py`) mengintegrasikan empat antarmuka utama:
1. **RAB & Estimasi Material:** Menghubungkan inspeksi visual overlay U-Net (`src/segmentation`) dengan modul estimasi material dinding berbasis input panjang manual (`src/estimation/wall_materials.py`), konversi otomatis harga satuan ilustratif (`sak → kg`), tabel RAB 6 kolom, pemisahan komponen biaya non-material (upah, overhead, pajak), dan ekspor CSV.
2. **Prediksi Denah:** Unggah denah 2D → tampilkan Input, Predicted Mask, Overlay, distribusi piksel, dan tombol unduh PNG.
3. **Evaluasi dengan Ground Truth:** Mendukung mask 2D maupun mask RGB mentah (auto-encoded dengan `ClassMapping`) → hitung 6 metrik evaluasi, visualisasi 4-panel, dan Confusion Matrix.
4. **Status Integrasi & Alur Sistem:** Memantau ketersediaan seluruh modul secara transparan.

## 7. Export ke PDF (`docs/final_report.pdf`)

Dokumen ini sudah berisi seluruh angka audit, konfigurasi training, dan evaluasi aktual. Untuk pengumpulan akhir, ekspor dokumen ini (bersama figur di `results/training/training_history.png`, `results/predictions/threshold_sweep/threshold_sweep.png`, dan `results/predictions/test_tuned/`) menjadi `docs/final_report.pdf` menggunakan VS Code Markdown PDF, Pandoc, atau Google Docs/Word.
