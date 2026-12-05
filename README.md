# Semantic Segmentation Denah Arsitektur 2D dengan U-Net

Proyek akhir KSM Computer Vision UPN Veteran Jakarta.

Sistem menerima gambar denah arsitektur 2D lalu memprediksi mask piksel dinding struktural menggunakan U-Net. Implementasi mencakup audit dataset, preprocessing, split anti-leakage, training, checkpoint, inference, evaluasi, visualisasi, CLI, dan aplikasi Streamlit.

## Status

Baseline end-to-end berjalan dan sudah diuji.

- Task: binary semantic segmentation untuk `wall`.
- Model: U-Net.
- Input: RGB `128 x 128`.
- Output: satu raw logit per piksel dinding.
- Device eksperimen: CPU.
- Checkpoint terbaik: epoch 9 dari 10 epoch.
- Checkpoint: `checkpoints/best_model.pth`.
- Catatan: ini baseline singkat. Metrik foreground masih rendah. Jangan gunakan Pixel Accuracy sebagai bukti utama kualitas segmentasi dinding.

## Fitur

- Audit 121 pasangan input-mask X/Y.
- Validasi pairing, ukuran, format, channel, warna mask, dan duplikasi.
- Class mapping tervalidasi `binary_wall`.
- Preprocessing RGB, resize citra, dan resize mask nearest-neighbor.
- Augmentasi geometris sinkron untuk citra dan mask.
- Split train/validation/test anti-leakage.
- U-Net dengan encoder, bottleneck, decoder, dan skip connection.
- BCE-Dice Loss dengan `pos_weight` untuk foreground dinding yang sparse.
- Best-checkpoint berdasarkan validation loss.
- Inference, overlay prediksi, Pixel Accuracy, Precision, Recall, F1, Dice, IoU, confusion matrix, dan failure analysis.
- Aplikasi Streamlit.

## Dataset dan Keputusan Label

Dataset: [Kaggle — asutoshprad/floor-plan-dataset](https://www.kaggle.com/datasets/asutoshprad/floor-plan-dataset)

Struktur dataset:

```text
dataset/raw/
├── X/       # gambar denah input
└── Y/       # annotation raster RGB
```

Hasil audit:

| Pemeriksaan | Hasil |
|---|---:|
| Pasangan X/Y | 121 / 121 valid |
| Ukuran pasangan identik | 121 / 121 |
| File tidak terbaca | 0 |
| Split train/validation/test | 73 / 21 / 27 |
| Label multiclass fixed-RGB | Ditolak |
| Label binary wall | Valid 121 / 121 |

Mask `Y` bukan multiclass fixed-RGB yang aman: warna interior berubah antar gambar karena FusionCharts palette shifting. Karena itu, memetakan warna interior menjadi room/door/window akan menciptakan label palsu.

Target valid yang digunakan:

| ID | Kelas | Aturan encoding |
|---:|---|---|
| 0 | background | semua piksel selain dinding |
| 1 | wall | RGB `#AFD8F8` / `(175, 216, 248)`, tolerance Euclidean `35.0` |

Dokumen lengkap:

- [Audit dataset](docs/dataset_report.md)
- [Class mapping](docs/class_mapping.md)
- [Split manifest](dataset/splits/splits.json)

## Kontrak Tensor

```text
image: float32, (B, 3, H, W), nilai [0, 1]
mask : float32, (B, 1, H, W), nilai {0.0, 1.0}
logit: float32, (B, 1, H, W)
```

Binary segmentation memakai `BCEWithLogitsLoss + Dice Loss`. Training baseline memakai `pos_weight=20` untuk menangani ketidakseimbangan foreground dinding.

## Struktur Proyek

```text
floorplan-detection/
├── dataset/
│   ├── raw/X/                         # input denah
│   ├── raw/Y/                         # mask RGB sumber
│   └── splits/splits.json             # split deterministik
├── src/
│   ├── data/                          # audit, mapping, dataset, dataloader
│   ├── models/unet.py                 # arsitektur U-Net
│   ├── training/                      # config, loss, engine, train
│   ├── inference/predict.py           # load checkpoint dan prediksi
│   └── evaluation/                    # metrik dan evaluasi
├── checkpoints/best_model.pth
├── results/
│   ├── audit/
│   ├── training/training_history.png
│   ├── predictions/
│   └── visualizations/audit/
├── docs/
├── app.py                             # Streamlit
├── main.py                            # CLI
├── requirements.txt
└── tests/
```

## Instalasi

Kebutuhan:

- Python 3.12
- Git
- Ruang disk untuk dataset dan PyTorch

Buat environment lalu pasang dependency:

```bash
python3.12 -m venv .venv-py312
.venv-py312/bin/python -m pip install -r requirements.txt
```

Jika environment dibuat dengan `uv` tanpa `pip`:

```bash
# Linux / macOS
uv venv .venv-py312 --python 3.12
uv pip install --python .venv-py312/bin/python -r requirements.txt

# Windows PowerShell
uv venv .venv-py312 --python 3.12
uv pip install --python .venv-py312\Scripts\python.exe -r requirements.txt
```

Verifikasi:

```bash
# Linux / macOS
.venv-py312/bin/python -c "import torch, cv2, streamlit; print(torch.__version__)"

# Windows PowerShell
.\.venv-py312\Scripts\python.exe -c "import torch, cv2, streamlit; print(torch.__version__)"
```

## Dataset

Dataset saat ini tersedia pada `dataset/raw/`. Bila belum ada, jalankan:

```bash
.venv-py312/bin/python download_dataset.py
```

Script memakai `kagglehub`; akses Kaggle yang valid mungkin diperlukan pada komputer baru. Setelah download, audit ulang sebelum training:

```bash
.venv-py312/bin/python -m src.data.audit_dataset
.venv-py312/bin/python -m src.data.dataloader
```

Expected DataLoader contract:

```text
[train] samples=73, batch_img=(4, 3, 256, 256), batch_mask=(4, 1, 256, 256)
[val]   samples=21, batch_img=(4, 3, 256, 256), batch_mask=(4, 1, 256, 256)
[test]  samples=27, batch_img=(4, 3, 256, 256), batch_mask=(4, 1, 256, 256)
```

## Training

Training baseline yang menghasilkan checkpoint saat ini:

```bash
.venv-py312/bin/python -m src.training.train \
  --epochs 10 \
  --image-size 128 \
  --batch-size 4 \
  --pos-weight 20
```

Output:

```text
checkpoints/best_model.pth
results/training/training_history.png
```

Checkpoint menyimpan `in_channels`, `num_classes`, `image_size`, task, class mapping, nama kelas, color map, `pos_weight`, epoch terbaik, validation loss, dan model state.

## Hasil Eksperimen Baseline

Konfigurasi:

| Parameter | Nilai |
|---|---|
| Model | U-Net |
| Task | binary wall segmentation |
| Input | RGB 128 x 128 |
| Train / validation / test | 73 / 21 / 27 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | BCE-Dice Loss |
| `pos_weight` | 20 |
| Epoch dijalankan | 10 |
| Checkpoint terbaik | epoch 9 |
| Device | CPU |
| Best validation loss | 1.504650 |

Evaluasi pada held-out test set, 27 gambar (perbandingan threshold default `0.50` vs threshold hasil tuning pada validation set `t* = 0.60`):

| Metrik | Test (`t = 0.50`) | Test (`t* = 0.60`, tuned di `val`) |
|---|---:|---:|
| Pixel Accuracy | 0.828864 | 0.906270 |
| Precision | 0.043588 | 0.050267 |
| Recall | 0.496661 | 0.295000 |
| F1-Score | 0.079305 | 0.082658 |
| Dice Score | 0.079305 | 0.082658 |
| Mean IoU | 0.042313 | 0.045065 |

Catatan validation sweep (`val`, 21 gambar): `t* = 0.60` menghasilkan `mean_iou = 0.062090`, `mean_dice = 0.113983`, dan `micro_iou = 0.082476`. Pada test set, menaikkan threshold ke `0.60` memangkas False Positive hampir setengahnya (`73.479 → 37.748` piksel), tetapi kualitas segmentasi foreground masih rendah karena baseline hanya dilatih 10 epoch pada resolusi `128 × 128` di CPU (terutama pada denah ultra-high-res seperti sampel `104`, `108`, `109`, `110`, `111`).

Confusion matrix pixel-level (`t = 0.50` / `t = 0.60`):

```text
t = 0.50:                t = 0.60:
[[361653, 73479],        [[397384, 37748],
 [  2226,  5010]]         [  3715,  3521]]
```

Artefak hasil:

- `checkpoints/best_model.pth`
- `results/training/training_history.png`
- `results/predictions/test_t050/` (evaluasi test `t = 0.50`)
- `results/predictions/threshold_sweep/` (`threshold_sweep.json` & `threshold_sweep.png` pada `val`)
- `results/predictions/test_tuned/` (evaluasi test `t = 0.60`)
- `results/predictions/demo_9_prediction.png`
- `results/integration/demo_9/` (`segmentation.png`, `overlay.png`, `rab.csv`, `integration_summary.json`)

## Interpretasi Hasil dan Batasan

Baseline menemukan sebagian dinding, tetapi belum akurat untuk penggunaan produksi. IoU dan Dice rendah karena foreground dinding sangat kecil, resolusi training 128 x 128 menghilangkan detail dinding tipis, dan training hanya 10 epoch CPU.

Pixel Accuracy `0.828864` tinggi terutama karena background mendominasi. Untuk task dinding sparse, IoU, Dice, Precision, dan Recall harus menjadi metrik utama.

Peningkatan realistis bila ada waktu/komputasi:

1. Train lebih lama, pilih checkpoint tetap dari validation loss.
2. Naikkan resolusi ke 256 atau 512 untuk menjaga dinding tipis.
3. Tuning `pos_weight`, threshold inference, learning rate, dan augmentasi pada validation set saja.
4. Jangan memakai test set untuk tuning.
5. Tetap gunakan `binary_wall` sampai anotasi multiclass dengan class identity konsisten tersedia.

## Inference CLI

Prediksi satu gambar:

```bash
.venv-py312/bin/python main.py predict \
  --checkpoint checkpoints/best_model.pth \
  --image dataset/raw/X/1.png \
  --output results/predictions/sample_1_prediction.png
```

CLI mengambil ukuran input dari metadata checkpoint secara otomatis. Gunakan `--image-size` hanya bila sengaja override.

Cek kesiapan integrasi:

```bash
.venv-py312/bin/python main.py check
```

## Evaluasi Checkpoint, Threshold Tuning, dan Integrasi End-to-End (CLI)

Evaluasi langsung pada split test (memakai `image_size` dari metadata checkpoint secara otomatis):

```bash
python main.py evaluate \
  --checkpoint checkpoints/best_model.pth \
  --split test \
  --threshold 0.5 \
  --output-dir results/predictions/test_t050
```

Sweep threshold probabilitas pada validation set (test set tidak pernah dipakai untuk tuning):

```bash
python main.py tune-threshold \
  --checkpoint checkpoints/best_model.pth \
  --split val \
  --output-dir results/predictions/threshold_sweep
```

Integrasi penuh **Segmentasi U-Net (`src/segmentation`) → Estimasi Material Dinding Manual (`src/estimation/wall_materials.py`) → RAB Material (`src/rab`)**:

```bash
python main.py integrate \
  --checkpoint checkpoints/best_model.pth \
  --image dataset/raw/X/9.png \
  --wall-length 40 --wall-height 3 --wall-thickness 0.12 \
  --opening-area 8 --finish-sides 2 --threshold 0.6 \
  --output-dir results/integration/demo_9
```

> **Catatan integrasi:** Panjang dinding (`--wall-length`) adalah input manual dari pengukuran denah berskala, bukan diturunkan dari luas piksel mask 2D. Seluruh harga awal di `data/material_prices.csv` bersifat **ILUSTRATIF** dan total RAB hanya mencakup **Biaya Material** (belum termasuk upah tenaga kerja, overhead, dan pajak). Dokumentasi rinci tersedia di [`docs/integration_report.md`](docs/integration_report.md) dan [`docs/rab_app.md`](docs/rab_app.md).

## Streamlit

Jalankan aplikasi:

```bash
# Linux / macOS
.venv-py312/bin/streamlit run app.py

# Windows PowerShell
.\.venv-py312\Scripts\streamlit.exe run app.py
```

Aplikasi mendukung:

- Tab **RAB & Estimasi Material**: simulasi 8 material dasar, unggah JSON estimasi, dan integrasi langsung (verifikasi overlay U-Net + form pengukuran dinding manual → konversi satuan `sak → kg` otomatis → tabel RAB 6 kolom + ekspor CSV).
- Tab **Prediksi Denah**: upload gambar denah, load `checkpoints/best_model.pth`, predicted mask, overlay, dan unduh PNG.
- Tab **Evaluasi dengan Ground Truth**: auto-encode mask RGB menggunakan `ClassMapping`, 6 metrik evaluasi, visualisasi 4-panel, dan confusion matrix.
- Tab **Status Integrasi & Alur Sistem**.

## Pengujian

Jalankan seluruh test:

```bash
# Linux / macOS
.venv-py312/bin/python -m pytest -q

# Windows PowerShell
.\.venv-py312\Scripts\python.exe -m pytest -q
```

Verifikasi terakhir:

```text
50 passed
```

## Pembagian Tugas

| Anggota | Tanggung jawab | Output utama |
|---|---|---|
| 1 | Data engineering | Audit, mapping, preprocessing, Dataset, DataLoader, split |
| 2 | Model dan training | U-Net, BCE-Dice, training loop, checkpoint, history plot |
| 3 | Inference dan aplikasi | Prediksi, metrik, evaluasi, CLI, Streamlit, dokumentasi |

## Reproduksibilitas

- Random seed: `42`.
- Split tersimpan di `dataset/splits/splits.json`.
- Augmentasi hanya diterapkan pada train split.
- Test split tidak dipakai untuk memilih hyperparameter.
- Checkpoint terbaik dipilih berdasarkan validation loss.

## Lisensi dan Dataset

Kode proyek mengikuti lisensi repository ini bila ditambahkan. Dataset berasal dari Kaggle; periksa lisensi dan ketentuan penggunaan pada halaman sumber sebelum redistribusi.
