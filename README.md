# SmartPlan — Sistem Deteksi Denah Rumah dan Estimasi Kebutuhan Material Bangunan Berbasis Computer Vision

**SmartPlan** adalah sistem berbasis **Computer Vision klasik menggunakan OpenCV** (tanpa *Deep Learning*, YOLO, maupun proses *training* model) yang seluruh alur kerjanya dijalankan melalui satu **Jupyter Notebook** (`notebooks/SmartPlan.ipynb`).

---

## Struktur Proyek

```text
floorplan-detection/
│
├── notebooks/
│   └── SmartPlan.ipynb              # Implementasi utama SmartPlan (8 Bagian)
│
├── dataset/
│   └── raw/
│       ├── X/                       # 121 gambar denah rumah asli (untuk evaluasi)
│       └── Y/                       # 121 anotasi Ground Truth (untuk evaluasi)
│
├── data/
│   └── material_prices.csv          # Daftar referensi harga satuan material
│
├── outputs/
│   ├── preprocessing_stages.png     # Perbandingan 6 tahap preprocessing OpenCV
│   ├── detection_result.png         # Visualisasi perbandingan deteksi dinding & ruangan
│   ├── rooms_summary.csv            # Tabel estimasi dimensi & luas tiap ruangan
│   ├── room_areas_chart.png         # Grafik batang luas setiap ruangan
│   ├── material_cost.csv            # Tabel kebutuhan material & estimasi biaya
│   ├── evaluation_ground_truth.png  # Perbandingan Input X vs Ground Truth Y vs OpenCV
│   ├── evaluation_area_1.csv        # Perbandingan luas OpenCV vs angka tertulis denah 1.png
│   └── benchmark_10_denah.csv       # Hasil benchmark 10 pasangan denah (IoU, Precision, Recall)
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Pembagian Tugas Tim (3 Anggota — Bobot Seimbang)

1. **Anggota 1 (`adnan`) — Setup, Input Upload & Preprocessing OpenCV (~32% kode)**
   - **Notebook**: **Bagian 1–3** (Persiapan, upload gambar `ipywidgets.FileUpload`, validasi & kalibrasi skala, *preprocessing* OpenCV: *Grayscale, Gaussian Blur, Thresholding, Morphological Operations*).
   - **File**: `dataset/raw/X/`, `requirements.txt`, `.gitignore`, `outputs/preprocessing_stages.png`.
2. **Anggota 2 (`haza`) — Deteksi Dinding/Ruangan & Pengukuran Dimensi/Luas (~34% kode)**
   - **Notebook**: **Bagian 4–5** (Deteksi garis dinding `cv2.HoughLinesP`, segmentasi ruangan *Flood Fill + Contour Detection + Bounding Rectangle*, konversi piksel ke meter & meter persegi, grafik luas ruangan).
   - **File**: `outputs/detection_result.png`, `outputs/rooms_summary.csv`, `outputs/room_areas_chart.png`.
3. **Anggota 3 (`ripi`) — Kalkulator Material, Estimasi Biaya, Evaluasi Ground Truth & Dokumentasi (~34% kode)**
   - **Notebook**: **Bagian 6–8** (Kalkulasi kebutuhan keramik lantai & cat dinding, estimasi biaya dari `data/material_prices.csv`, evaluasi *Ground Truth* `IoU/Precision/Recall`, evaluasi luas tertulis `1.png`, benchmark 10 pasangan denah, kesimpulan).
   - **File**: `dataset/raw/Y/`, `data/material_prices.csv`, `outputs/material_cost.csv`, `outputs/evaluation_ground_truth.png`, `outputs/evaluation_area_1.csv`, `outputs/benchmark_10_denah.csv`, `README.md`.

---

## Demo Web

Jalankan dari root proyek:

```bash
.venv-py312/bin/python -m pip install -r requirements.txt
.venv-py312/bin/python -m streamlit run app.py
```

Buka `http://localhost:8501`. Tombol **Analisis denah** langsung memakai `dataset/raw/X/1.png`; upload gambar sendiri bila diperlukan, lalu isi kalibrasi pixel dan meter dari ukuran referensi pada denah.

## Cara Menjalankan Notebook

1. Pasang dependensi Python yang diperlukan:
   ```bash
   pip install -r requirements.txt
   ```
2. Buka `notebooks/SmartPlan.ipynb` di VS Code atau melalui Jupyter Notebook:
   ```bash
   jupyter notebook notebooks/SmartPlan.ipynb
   ```
3. Jalankan **Restart Kernel and Run All Cells** (atau unggah gambar denah Anda melalui tombol **Unggah Denah** pada Bagian 2, sesuaikan nilai `reference_length_px` dan `reference_length_m`, lalu jalankan sel-sel berikutnya).
