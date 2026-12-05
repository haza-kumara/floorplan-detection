# Pengukuran Dinding dan Estimasi Material Prototype

## Batasan

Modul ini tidak mengukur panjang dinding dari binary segmentation mask. Mask adalah proyeksi denah 2D dan pixel area mask bukan luas permukaan vertikal dinding.

`total_wall_length_m` wajib diisi dari pengukuran manual pengguna. Tidak ada klaim ekstraksi panjang otomatis dari output U-Net.

## Input

| Parameter | Satuan | Validasi |
|---|---|---|
| `total_wall_length_m` | meter | harus > 0 |
| `wall_height_m` | meter | harus > 0 |
| `wall_thickness_m` | meter | harus > 0 |
| `opening_area_m2` | m2 | harus >= 0 |
| `wall_type` | string | prototype hanya menerima `red_brick` |
| `finish_sides` | sisi | 0, 1, atau 2 |

## Rumus Pengukuran

```text
gross_wall_area_m2 = total_wall_length_m * wall_height_m
net_wall_area_m2 = max(0, gross_wall_area_m2 - opening_area_m2)
wall_volume_m3 = net_wall_area_m2 * wall_thickness_m
```

Bukaan pintu dan jendela masuk sebagai total `opening_area_m2`. Nilainya mengurangi luas dinding bersih dan seluruh kebutuhan material berbasis luas.

## Koefisien Prototype

Koefisien berikut adalah asumsi contoh untuk demonstrasi perangkat lunak. Koefisien ini bukan standar SNI, AHSP, atau spesifikasi proyek. Pengguna harus menggantinya dengan koefisien yang disetujui dosen, AHSP, atau spesifikasi proyek nyata sebelum dipakai untuk pekerjaan konstruksi.

| Material | Koefisien contoh | Satuan basis |
|---|---:|---|
| Bata merah | 70 | buah / m2 net wall |
| Semen mortar | 10 | kg / m2 net wall |
| Pasir mortar | 0.04 | m3 / m2 net wall |
| Semen plester | 6 | kg / m2 / sisi |
| Pasir plester | 0.02 | m3 / m2 / sisi |
| Acian | 3 | kg / m2 / sisi |
| Cat | 0.12 | liter / m2 / sisi |
| Waste factor | 10% | pengali seluruh kuantitas |

Rumus kuantitas:

```text
quantity = area_basis * coefficient * (1 + waste_factor)
```

- Bata, semen mortar, dan pasir mortar memakai `net_wall_area_m2`.
- Plester, acian, dan cat memakai `net_wall_area_m2 * finish_sides`.
- `finish_sides=0` menghasilkan kuantitas finishing nol.

## Penggunaan

```python
from src.estimation.wall_materials import (
    WallMeasurementInput,
    PrototypeCoefficients,
    estimate_wall_materials,
)

params = WallMeasurementInput(
    total_wall_length_m=10.0,
    wall_height_m=3.0,
    wall_thickness_m=0.12,
    opening_area_m2=5.0,
    wall_type="red_brick",
    finish_sides=2,
)

coefficients = PrototypeCoefficients(waste_factor=0.10)
result = estimate_wall_materials(params, coefficients)
```

Hasil contoh:

```python
{
    "measurement": {
        "gross_wall_area_m2": 30.0,
        "net_wall_area_m2": 25.0,
        "wall_volume_m3": 3.0,
    },
    "materials": {
        "items": [
            {"name": "Bata merah", "quantity": 1925.0, "unit": "buah"},
            {"name": "Semen mortar", "quantity": 275.0, "unit": "kg"},
        ]
    },
}
```

## Pengujian

```bash
.venv-py312/bin/python -m unittest tests.test_wall_materials -v
```

Test mencakup rumus area/volume, pengurangan bukaan, waste factor, jumlah sisi finishing, satuan material, dan validasi input.
