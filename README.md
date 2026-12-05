# Semantic Segmentation pada Denah Arsitektur 2D Menggunakan U-Net untuk Deteksi Elemen Struktural

Proyek Akhir **KSM Computer Vision — UPN Veteran Jakarta**.

Sistem Computer Vision berbasis Deep Learning menggunakan arsitektur **U-Net** (PyTorch) untuk melakukan *semantic segmentation* pada gambar denah arsitektur 2D, lengkap dengan validasi dataset, pipeline training, evaluasi metrik kuantitatif, analisis kegagalan, dan aplikasi web interaktif berbasis **Streamlit**.

---

## 1. Alur Arsitektur Sistem

```text
Dataset X + Y
      │
      ▼
Dataset Audit & Validasi Label (Anggota 1)
      │
      ▼
Class Mapping & Preprocessing (Resize Image: Bilinear/Area, Resize Mask: Nearest)
      │
      ▼
Augmentasi Geometris Sinkron (X & Y) → Split Train / Val / Test
      │
      ▼
U-Net Architecture (Encoder – Bottleneck – Decoder + Skip Connections) (Anggota 2)
      │
      ▼
Training & Validation Loop → Best Model Checkpoint (`checkpoints/best_model.pth`)
      │
      ▼
Inference (`src/inference/predict.py`) → Predicted Segmentation Mask (Anggota 3)
      │
      ▼
Evaluasi Metrik & Failure Analysis (`src/evaluation/`) → Streamlit App (`app.py`)
```

---

## 2. Pembagian Kerja Tim (3 Anggota)

| Anggota | Peran Utama | Branch Git | Direktori / File Utama |
|---|---|---|---|
| **Anggota 1** | Dataset & Data Engineering | `feat/dataset-audit` | `src/data/*`, `docs/dataset_report.md`, `docs/class_mapping.md` |
| **Anggota 2** | U-Net Model & Training | `feat/unet-training` | `src/models/unet.py`, `src/training/*`, `checkpoints/best_model.pth`, `results/training/` |
| **Anggota 3** | Inference, Evaluation, App & Docs | `feat/evaluation-app` | `src/inference/predict.py`, `src/evaluation/*`, `app.py`, `main.py`, `README.md`, `requirements.txt`, `docs/methodology.md` |

---

## 3. Struktur Repository

```text
floorplan-detection/
├── dataset/
│   └── raw/
│       ├── X/                  # Gambar input denah arsitektur 2D
│       └── Y/                  # Gambar anotasi / kandidat mask
├── src/
│   ├── data/                   # Anggota 1: audit, class mapping, preprocessing, dataset, dataloader
│   ├── models/                 # Anggota 2: unet.py
│   ├── training/               # Anggota 2: losses.py, engine.py, train.py, config.py
│   ├── inference/              # Anggota 3: predict.py
│   └── evaluation/             # Anggota 3: metrics.py, evaluate.py
├── checkpoints/                # Weight hasil training (best_model.pth)
├── results/
│   ├── training/               # Grafik training_history.png
│   ├── predictions/            # Laporan evaluasi JSON/CSV & confusion matrix
│   └── visualizations/         # Visualisasi 4-panel (Input, GT, Pred, Overlay)
├── docs/                       # Dokumentasi teknis, laporan akhir, outline presentasi
├── tests/                      # Unit & integration tests (pytest)
├── app.py                      # Aplikasi Streamlit
├── main.py                     # CLI entrypoint
├── requirements.txt
└── README.md
```

---

## 4. Instalasi & Cara Menjalankan

### 4.1. Setup Environment

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

### 4.2. Cek Kesiapan Integrasi & Environment

```bash
python main.py check
```

### 4.3. Menjalankan Inferensi pada 1 Gambar (CLI)

```bash
python main.py predict \
  --checkpoint checkpoints/best_model.pth \
  --image dataset/raw/X/1.png \
  --output results/predictions/sample_1_pred.png
```

### 4.4. Menjalankan Evaluasi Batch pada Test Set (CLI)

```bash
python main.py evaluate \
  --checkpoint checkpoints/best_model.pth \
  --image-dir dataset/test/X \
  --mask-dir dataset/test/Y_encoded \
  --output-dir results/predictions
```

### 4.5. Menjalankan Aplikasi Streamlit

```bash
streamlit run app.py
```

### 4.6. Menjalankan Unit Test (Anggota 3)

```bash
pytest -v tests/test_anggota3.py
```

---

## 5. Interface Antaranggota

- **Anggota 1** (`src/data/dataset.py`):
  `FloorPlanDataset(image_dir, mask_dir, class_mapping)` → `__getitem__(idx)` mengembalikan `(image, mask)`.
- **Anggota 2** (`src/models/unet.py`):
  `UNet(in_channels, num_classes)` → `forward(x)` mengembalikan logits `(B, num_classes, H, W)`.
- **Anggota 3** (`src/inference/predict.py`, `src/evaluation/metrics.py`):
  - `predict(model, image)` → 2D integer mask `(H, W)`
  - `calculate_metrics(prediction, target)` → dict (`pixel_accuracy`, `precision`, `recall`, `f1_score`, `iou`, `dice`, `confusion_matrix`)
  - `visualize_prediction(image, target, prediction)` → Matplotlib Figure 4-panel

---

## 6. Checklist 6 Luaran Wajib KSM

- [ ] Repository GitHub publik dengan source code & `requirements.txt`
- [ ] Laporan akhir teknis PDF (`docs/final_report.pdf`)
- [ ] Video demo proyek (3–5 menit)
- [ ] Poster atau slide presentasi
- [ ] Model weights / artifacts hasil training (`checkpoints/best_model.pth`)
- [ ] Produk siap pakai berupa aplikasi Streamlit (`app.py`)
