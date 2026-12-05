# Dokumentasi Aplikasi RAB & Estimasi Material Konstruksi (Prototype)

Modul ini menyediakan kalkulator **Rencana Anggaran Biaya (RAB) Material**, database harga satuan ilustratif, ekspor CSV, dan antarmuka interaktif berbasis **Streamlit** yang terintegrasi ke dalam `app.py`.

---

## 1. Struktur Modul

- `data/material_prices.csv` — Database harga satuan awal (berlabel **ILUSTRATIF**, bukan harga pasar terverifikasi) untuk 8 material dasar:
  - Bata Merah (`buah`)
  - Bata Ringan (`buah`)
  - Semen (`sak`)
  - Pasir (`m3`)
  - Mortar (`sak`)
  - Bahan Plester (`sak`)
  - Acian (`sak`)
  - Cat (`liter`)
- `src/rab/price_database.py` — Loader dan pengelola database harga material serta override harga oleh pengguna.
- `src/rab/calculator.py` — Validasi input kuantitas & harga, kalkulasi `subtotal = quantity * unit_price` dan `total_cost = sum(item["subtotal"] for item in items)`, pemisahan biaya non-material, serta ekspor CSV.
- `src/rab/integration.py` — Adapter penghubung ke modul segmentasi (`src/inference/predict.py`) dan modul estimasi material terpisah tanpa mengubah implementasi U-Net maupun menulis ulang rumus material.
- `src/rab/ui.py` & `app.py` — Antarmuka Streamlit dengan tab **💰 RAB & Estimasi Material**.

---

## 2. Cara Menjalankan Aplikasi

1. Pastikan dependensi terpasang:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
3. Buka tab **💰 RAB & Estimasi Material**:
   - Pilih sumber kuantitas: **Contoh Simulasi**, **Unggah JSON** hasil modul estimasi material, atau **Integrasi Langsung** (Segmentasi → Modul Estimasi Material → RAB).
   - Edit kolom **Volume** atau **Harga Satuan (Rp)** langsung pada tabel editor.
   - Tinjau ringkasan biaya material, tabel RAB 6 kolom, pemisahan biaya non-material, serta asumsi perhitungan.
   - Klik **⬇️ Ekspor Tabel RAB ke CSV** untuk mengunduh file `rab_estimasi_material.csv`.

---

## 3. Interface Integrasi Modul Estimasi Material

Modul RAB menerima output dari fungsi estimasi material terpisah (`estimate_materials(pred_mask, ...)`) dalam format dictionary/JSON:

```json
{
  "assumptions": ["Tinggi dinding 3.0 m", "Faktor waste 5%"],
  "materials": [
    {"material_id": "bata_merah", "name": "Bata Merah", "quantity": 1500, "unit": "buah"},
    {"material_id": "semen", "name": "Semen", "quantity": 18, "unit": "sak"}
  ]
}
```

---

## 4. Batasan & Disclaimer

- Seluruh harga awal di `data/material_prices.csv` adalah **harga ilustratif** dan **bukan harga pasar aktual terverifikasi**.
- **Total Biaya** hanya mencakup **Biaya Material**. Upah tenaga kerja, overhead & profit, serta pajak (PPN/PPh) dipisahkan secara eksplisit dan tidak dimasukkan ke total selama belum dihitung.
- Hasil RAB otomatis ini adalah prototype estimasi awal dan tidak dijamin sepenuhnya akurat terhadap kondisi lapangan.

---

## 5. Pengujian

Jalankan seluruh unit test:

```bash
pytest -v tests/test_rab.py tests/test_anggota3.py
```
