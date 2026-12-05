# Outline Slide Presentasi / Poster & Naskah Video Demo (3–5 Menit)

Dokumen kerja Anggota 3 untuk menyelesaikan Luaran KSM #3 (Video Demo) dan #4 (Poster/Slide).

---

## A. Struktur Slide Presentasi (8–10 Slide)

1. **Judul & Tim** — *Semantic Segmentation pada Denah Arsitektur 2D Menggunakan U-Net*, anggota tim (Anggota 1, 2, 3), KSM Computer Vision UPN Veteran Jakarta.
2. **Masalah & Tujuan** — Kenapa deteksi elemen struktural pada denah 2D penting dan kenapa menggunakan semantic segmentation (U-Net).
3. **Dataset & Audit (Anggota 1)** — Jumlah gambar (`121` pasang X/Y), temuan audit (resolusi bervariasi, channel campuran, struktur warna Y), validasi class mapping, dan contoh overlay.
4. **Preprocessing & Split Data** — Resize citra vs nearest-neighbor mask, augmentasi sinkron, split Train/Val/Test tanpa data leakage.
5. **Arsitektur U-Net (Anggota 2)** — Diagram Encoder–Bottleneck–Decoder + Skip Connections, input/output channels, loss function, optimizer.
6. **Hasil Training** — Grafik `results/training/training_history.png` (train loss vs val loss) & konfigurasi hyperparameter aktual.
7. **Hasil Evaluasi & Visualisasi (Anggota 3)** — Tabel 6 metrik (Pixel Accuracy, Precision, Recall, F1, IoU, Dice), visualisasi 4-panel (Input, GT, Pred, Overlay), Confusion Matrix.
8. **Analisis Kegagalan** — 2–3 contoh sampel dengan IoU terendah + diagnosis penyebab (over/under-segmentation, garis tipis, resolusi).
9. **Demo Aplikasi Streamlit** — Screenshot/live demo `app.py` (upload denah → hasil mask & overlay → download).
10. **Kesimpulan & Pengembangan Lanjutan** — Ringkasan capaian objektif, keterbatasan, dan saran perbaikan.

---

## B. Naskah Video Demo (Durasi Target: 3,5 – 4,5 Menit)

| Waktu | Bagian | Konten yang Ditampilkan |
|---|---|---|
| 0:00 – 0:30 | Pembukaan | Perkenalan tim, judul proyek, dan tujuan sistem. |
| 0:30 – 1:15 | Dataset & Arsitektur | Tunjukkan struktur repo, hasil audit dataset Anggota 1, dan ringkasan U-Net Anggota 2. |
| 1:15 – 2:30 | Demo Live Streamlit | Jalankan `streamlit run app.py`, unggah gambar denah, tunjukkan Predicted Mask + Overlay + tombol unduh. |
| 2:30 – 3:30 | Demo Evaluasi Metrik | Pindah ke tab Evaluasi, unggah pasangan X & Y, tampilkan 6 metrik, 4-panel visualisasi, dan Confusion Matrix. |
| 3:30 – 4:15 | Analisis & Penutup | Bahas hasil evaluasi jujur + failure analysis, tutup dengan tautan GitHub & terima kasih. |
