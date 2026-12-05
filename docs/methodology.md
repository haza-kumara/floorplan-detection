# Metodologi Teknis — Semantic Segmentation Denah Arsitektur 2D Menggunakan U-Net

> Dokumen ini merupakan bahan inti untuk **Laporan Akhir Teknis (`docs/final_report.pdf`)**.
> Bagian bertanda `[DIISI SETELAH ...]` wajib diisi menggunakan hasil aktual dari audit Anggota 1 dan eksperimen training Anggota 2 (tidak boleh mengarang angka).

---

## 1. Latar Belakang & Rumusan Masalah

Denah arsitektur 2D memuat informasi spasial elemen struktural bangunan (seperti dinding, bukaan, dan ruang). Ekstraksi manual elemen struktural dari gambar raster denah memakan waktu dan rentan kesalahan. Proyek ini membangun sistem *semantic segmentation* berbasis **U-Net** untuk memetakan setiap piksel pada gambar denah ke kelas semantiknya secara otomatis.

## 2. Dataset & Protokol Audit (Anggota 1)

- **Sumber Dataset:** Kaggle — Floor Plan Dataset (`asutoshprad/floor-plan-dataset`).
- **Struktur Mentah:** Pasangan folder `dataset/raw/X/` (input denah) dan `dataset/raw/Y/` (kandidat anotasi).
- **Aturan Validasi Wajib Sebelum Training:**
  1. Verifikasi kecocokan jumlah dan pasangan nama file `X` dan `Y` (termasuk pola suffix seperti `1.png` ↔ `1 (2).png`).
  2. Pemeriksaan dimensi, jumlah channel (grayscale / RGB / RGBA), dan tipe data.
  3. Analisis distribusi warna unik pada `Y` untuk memastikan apakah `Y` berupa binary mask, multiclass mask, atau memerlukan kuantisasi/pembersihan warna terlebih dahulu.
  4. Pembentukan `class_mapping` tervalidasi dan visualisasi overlay `X + Y`.
  5. Pembagian dataset menjadi **Train / Validation / Test** dengan random seed tetap tanpa *data leakage*.

- **Ringkasan Hasil Audit:** `[DIISI SETELAH docs/dataset_report.md & docs/class_mapping.md DARI ANGGOTA 1 SELESAI]`

## 3. Preprocessing & Augmentasi

- **Input Image (`X`):** Konversi konsisten ke RGB (atau grayscale sesuai `in_channels`), resize menggunakan interpolasi citra (`cv2.INTER_AREA` untuk downscale, `cv2.INTER_LINEAR` untuk upscale), dan normalisasi ke rentang `[0, 1]`.
- **Ground Truth Mask (`Y`):** Resize wajib menggunakan **nearest-neighbor (`cv2.INTER_NEAREST`)** agar nilai class ID tidak terinterpolasi menjadi nilai fiktif.
- **Augmentasi Geometris:** Flip horizontal/vertikal atau rotasi diterapkan dengan parameter identik pada pasangan `(X, Y)` khusus pada split *training*.

## 4. Arsitektur U-Net & Pelatihan (Anggota 2)

- **Arsitektur:** U-Net simetris terdiri dari:
  - **Encoder (Contracting Path):** Blok konvolusi ganda (`Conv2d → BatchNorm → ReLU`) diikuti *MaxPooling 2×2*.
  - **Bottleneck:** Representasi fitur terdalam berdimensi spasial terkecil.
  - **Decoder (Expanding Path):** *Upsampling / ConvTranspose2d* diikuti penggabungan (**Skip Connections**) dari fitur Encoder yang bersesuaian untuk mempertahankan detail tepi tipis pada denah.
  - **Output Head:** Konvolusi `1×1` menghasilkan `num_classes` channel logits (`1` untuk binary, `C` untuk multiclass).
- **Loss Function:**
  - Binary: `BCEWithLogitsLoss` atau kombinasi `BCE + Dice Loss`.
  - Multiclass: `CrossEntropyLoss` (opsional kombinasi dengan Multiclass Dice).
- **Konfigurasi & Hasil Training:** `[DIISI SETELAH TRAINING ANGGOTA 2 SELESAI — sertakan learning rate, batch size, epochs, device, best val_loss, dan grafik results/training/training_history.png]`

## 5. Pipeline Inference & Evaluasi (Anggota 3)

### 5.1. Inference (`src/inference/predict.py`)

1. Memuat `checkpoints/best_model.pth` beserta metadata (`in_channels`, `num_classes`, `image_size`, `class_names`).
2. Menjalankan preprocessing yang konsisten dengan pipeline training.
3. Melakukan forward pass dalam mode `model.eval()` dan `torch.no_grad()`.
4. Mengonversi logits menjadi mask prediksi:
   - Binary: $\hat{y} = \mathbb{I}(\sigma(z) \ge \tau)$ dengan threshold $\tau = 0.5$.
   - Multiclass: $\hat{y} = \arg\max_c \text{softmax}(z)_c$.
5. Mengembalikan resolusi mask ke dimensi asli menggunakan *nearest-neighbor* dan menyusun visualisasi 4-panel (Input, Ground Truth, Predicted Mask, Overlay).

### 5.2. Metrik Evaluasi (`src/evaluation/metrics.py`)

Untuk setiap kelas (atau foreground pada binary):

- **Pixel Accuracy:**
  $$\text{Pixel Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
- **Precision:**
  $$\text{Precision} = \frac{TP}{TP + FP}$$
- **Recall:**
  $$\text{Recall} = \frac{TP}{TP + FN}$$
- **F1-Score:**
  $$\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **Intersection over Union (IoU / Jaccard Index):**
  $$\text{IoU} = \frac{TP}{TP + FP + FN}$$
- **Dice Similarity Coefficient:**
  $$\text{Dice} = \frac{2TP}{2TP + FP + FN}$$

Untuk tugas multiclass, dihitung juga **Confusion Matrix** ukuran $C \times C$ serta rata-rata makro (*mIoU*, *Macro Dice*, *Macro F1*) pada kelas yang muncul.

### 5.3. Analisis Kegagalan (`src/evaluation/evaluate.py`)

Pipeline secara otomatis mengurutkan sampel uji dengan nilai IoU terendah (`analyze_failures`) dan mengklasifikasikan pola error dominan:
- **Over-segmentation:** Precision jauh lebih rendah dari Recall (prediksi melebar / banyak False Positive).
- **Under-segmentation:** Recall jauh lebih rendah dari Precision (elemen struktural tipis terlewat / banyak False Negative).
- **Boundary mismatch:** Error terkonsentrasi pada tepi garis tipis denah.

- **Hasil Evaluasi Test Set:** `[DIISI SETELAH EVALUASI CHECKPOINT TERLATIH PADA TEST SET]`

## 6. Aplikasi Web Streamlit (`app.py`)

Aplikasi menyediakan tiga antarmuka utama:
1. **Prediksi Denah:** Unggah denah 2D → tampilkan Input, Predicted Mask, Overlay, distribusi piksel, dan tombol unduh PNG.
2. **Evaluasi dengan Ground Truth:** Unggah pasangan denah & mask ground truth → hitung 6 metrik evaluasi, visualisasi 4-panel, dan Confusion Matrix secara langsung.
3. **Status Integrasi & Alur Sistem:** Memantau kesiapan file dari Anggota 1, 2, dan 3 secara transparan.

## 7. Export ke PDF (`docs/final_report.pdf`)

Setelah seluruh tabel hasil audit dan evaluasi diisi dengan data aktual, ekspor dokumen ini menjadi `docs/final_report.pdf` menggunakan VS Code Markdown PDF, Pandoc, atau Google Docs/Word.
