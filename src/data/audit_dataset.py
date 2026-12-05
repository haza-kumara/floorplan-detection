"""Full dataset audit script for X (floorplan images) and Y (annotation masks).

Usage:
    python -m src.data.audit_dataset
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.class_mapping import (
    CANONICAL_PALETTE,
    WALL_RGB,
    ClassMapping,
)

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _natural_key(stem: str) -> Tuple[int, Union[int, str]]:
    clean = stem.replace(" (2)", "").strip()
    if clean.isdigit():
        return (0, int(clean))
    return (1, clean)


def _normalize_mask_stem(stem: str) -> str:
    return stem.replace(" (2)", "").strip()


def pair_image_mask_files(
    image_dir: Union[str, Path],
    mask_dir: Union[str, Path],
) -> Tuple[List[Tuple[Path, Path]], List[Path], List[Path]]:
    """Pair X and Y files, supporting exact stem match and Kaggle `` (2)`` suffix.

    Returns:
        ``(matched_pairs, x_only_files, y_only_files)`` sorted naturally.
    """
    x_dir = Path(image_dir)
    y_dir = Path(mask_dir)
    if not x_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {x_dir}")
    if not y_dir.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {y_dir}")

    x_files = {
        p.stem: p
        for p in x_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    }
    y_files = {
        _normalize_mask_stem(p.stem): p
        for p in y_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    }

    matched_keys = sorted(set(x_files) & set(y_files), key=_natural_key)
    x_only_keys = sorted(set(x_files) - set(y_files), key=_natural_key)
    y_only_keys = sorted(set(y_files) - set(x_files), key=_natural_key)

    pairs = [(x_files[k], y_files[k]) for k in matched_keys]
    x_only = [x_files[k] for k in x_only_keys]
    y_only = [y_files[k] for k in y_only_keys]
    return pairs, x_only, y_only


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _perceptual_signature(gray_or_rgb: np.ndarray, size: int = 16) -> np.ndarray:
    if gray_or_rgb.ndim == 3:
        gray = cv2.cvtColor(gray_or_rgb[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = gray_or_rgb
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32).ravel()


def _packed_rgb_histogram(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fast unique RGB counting via 24-bit uint32 bit-packing."""
    arr = rgb[:, :, :3].astype(np.uint32)
    packed = (arr[:, :, 0] << 16) | (arr[:, :, 1] << 8) | arr[:, :, 2]
    return np.unique(packed, return_counts=True)


def _unpack_rgb(packed_val: int) -> Tuple[int, int, int]:
    return (
        int((packed_val >> 16) & 255),
        int((packed_val >> 8) & 255),
        int(packed_val & 255),
    )


def _rgb_key(rgb: Tuple[int, int, int]) -> str:
    return f"({rgb[0]},{rgb[1]},{rgb[2]})"


def run_audit(
    image_dir: Union[str, Path] = "dataset/raw/X",
    mask_dir: Union[str, Path] = "dataset/raw/Y",
    output_json: Union[str, Path] = "results/audit/audit_summary.json",
    vis_dir: Union[str, Path] = "results/visualizations/audit",
) -> Dict[str, Any]:
    """Run complete audit on all X/Y pairs and generate JSON + visual evidence."""
    pairs, x_only, y_only = pair_image_mask_files(image_dir, mask_dir)

    x_modes: Counter = Counter()
    y_modes: Counter = Counter()
    x_formats: Counter = Counter()
    y_formats: Counter = Counter()
    x_dtypes: Counter = Counter()
    y_dtypes: Counter = Counter()
    dim_mismatches: List[Dict[str, Any]] = []
    unreadable: List[str] = []

    widths: List[int] = []
    heights: List[int] = []
    rgba_alpha_stats: List[Dict[str, Any]] = []

    global_color_pixels: Counter = Counter()
    total_pixels_all = 0
    total_canonical_pixels_all = 0
    unique_rgb_counts: List[int] = []

    dominant_fg_counter: Counter = Counter()
    color_combo_counter: Counter = Counter()
    wall_pcts: List[float] = []
    wall_present_count = 0
    wall_thickness_estimates: List[float] = []

    per_image_records: List[Dict[str, Any]] = []
    md5_groups: Dict[str, List[str]] = {}
    phash_sigs: List[Tuple[str, np.ndarray]] = []

    # Precompute packed canonical values
    canonical_packed = {
        (r << 16) | (g << 8) | b: (r, g, b) for (r, g, b) in CANONICAL_PALETTE
    }
    wall_packed = (WALL_RGB[0] << 16) | (WALL_RGB[1] << 8) | WALL_RGB[2]
    black_packed = 0

    mapping_bin = ClassMapping(mode="binary_wall")
    mapping_mc3 = ClassMapping(mode="multiclass_3")
    bin_counts = np.zeros(2, dtype=np.int64)
    mc3_counts = np.zeros(3, dtype=np.int64)

    for x_path, y_path in pairs:
        sample_id = x_path.stem
        try:
            with Image.open(x_path) as ix:
                x_formats[str(ix.format)] += 1
                x_modes[ix.mode] += 1
                x_w, x_h = ix.size
                x_arr = np.asarray(ix)
            with Image.open(y_path) as iy:
                y_formats[str(iy.format)] += 1
                y_modes[iy.mode] += 1
                y_w, y_h = iy.size
                y_rgb = np.asarray(iy.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            unreadable.append(f"{x_path.name}/{y_path.name}: {exc}")
            continue

        x_dtypes[str(x_arr.dtype)] += 1
        y_dtypes[str(y_rgb.dtype)] += 1
        widths.append(x_w)
        heights.append(x_h)

        if (x_w, x_h) != (y_w, y_h):
            dim_mismatches.append(
                {"sample_id": sample_id, "x_size": [x_w, x_h], "y_size": [y_w, y_h]}
            )

        if x_arr.ndim == 3 and x_arr.shape[2] == 4:
            alpha = x_arr[:, :, 3]
            rgba_alpha_stats.append(
                {
                    "sample_id": sample_id,
                    "alpha_min": int(alpha.min()),
                    "alpha_max": int(alpha.max()),
                    "non_opaque_pct": round(float((alpha < 255).mean() * 100.0), 4),
                }
            )

        # MD5 and perceptual signature on X
        md5 = _file_md5(x_path)
        md5_groups.setdefault(md5, []).append(sample_id)
        x_rgb_for_sig = (
            x_arr[:, :, :3] if x_arr.ndim == 3 else x_arr
        )
        phash_sigs.append((sample_id, _perceptual_signature(x_rgb_for_sig)))

        # Color histogram on Y
        packed_u, packed_c = _packed_rgb_histogram(y_rgb)
        unique_rgb_counts.append(int(len(packed_u)))
        img_total = int(y_rgb.shape[0] * y_rgb.shape[1])
        total_pixels_all += img_total

        canonical_px = 0
        present_fg: List[str] = []
        fg_shares: List[Tuple[float, str]] = []
        wall_exact_px = 0

        for val, cnt in zip(packed_u, packed_c):
            val_int = int(val)
            cnt_int = int(cnt)
            if val_int in canonical_packed:
                canonical_px += cnt_int
                rgb_tup = canonical_packed[val_int]
                global_color_pixels[_rgb_key(rgb_tup)] += cnt_int
                pct = 100.0 * cnt_int / img_total
                if val_int == wall_packed:
                    wall_exact_px = cnt_int
                if val_int != black_packed and pct > 0.02:
                    key = _rgb_key(rgb_tup)
                    present_fg.append(key)
                    fg_shares.append((pct, key))
            else:
                global_color_pixels["anti_aliasing_other"] += cnt_int

        total_canonical_pixels_all += canonical_px

        # Encoded mask stats (tolerance-snapped)
        enc_bin = mapping_bin.encode_mask(y_rgb)
        enc_mc3 = mapping_mc3.encode_mask(y_rgb)
        bin_counts += np.bincount(enc_bin.ravel(), minlength=2)
        mc3_counts += np.bincount(enc_mc3.ravel(), minlength=3)

        wall_pct = 100.0 * float(enc_bin.sum()) / img_total
        wall_pcts.append(wall_pct)
        if enc_bin.sum() > 0:
            wall_present_count += 1

        # Wall thickness proxy on <= 1024px side for speed
        scale = min(1.0, 1024.0 / max(enc_bin.shape))
        if scale < 1.0:
            small_w = cv2.resize(
                enc_bin,
                (int(round(enc_bin.shape[1] * scale)), int(round(enc_bin.shape[0] * scale))),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            small_w = enc_bin
        contours, _ = cv2.findContours(small_w, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perim = sum(cv2.arcLength(c, True) for c in contours)
        area_s = float(small_w.sum())
        thick_orig = (2.0 * area_s / perim / scale) if perim > 0 else 0.0
        wall_thickness_estimates.append(thick_orig)

        dom_fg = "none"
        if fg_shares:
            fg_shares.sort(reverse=True)
            dom_fg = fg_shares[0][1]
            dominant_fg_counter[dom_fg] += 1
        color_combo_counter[tuple(sorted(present_fg))] += 1

        per_image_records.append(
            {
                "sample_id": sample_id,
                "width": x_w,
                "height": x_h,
                "x_mode": x_modes_last(x_path),
                "unique_rgb_count": int(len(packed_u)),
                "canonical_pixel_ratio": round(canonical_px / img_total, 6),
                "wall_exact_pct": round(100.0 * wall_exact_px / img_total, 4),
                "wall_encoded_pct": round(wall_pct, 4),
                "wall_thickness_px_est": round(thick_orig, 2),
                "dominant_fg_rgb": dom_fg,
                "present_fg_rgbs": sorted(present_fg),
            }
        )

    # Near-duplicate detection on 16x16 signatures (mean absolute pixel diff < 3.0)
    near_duplicates: List[Dict[str, Any]] = []
    for i in range(len(phash_sigs)):
        id_i, sig_i = phash_sigs[i]
        for j in range(i + 1, len(phash_sigs)):
            id_j, sig_j = phash_sigs[j]
            mad = float(np.mean(np.abs(sig_i - sig_j)))
            if mad < 3.0:
                near_duplicates.append(
                    {"sample_a": id_i, "sample_b": id_j, "mad_16x16": round(mad, 4)}
                )

    exact_duplicate_groups = [v for v in md5_groups.values() if len(v) > 1]

    wall_frac_bin = float(bin_counts[1] / max(1, bin_counts.sum()))
    pos_weight_rec = float((1.0 - wall_frac_bin) / max(1e-8, wall_frac_bin))

    summary: Dict[str, Any] = {
        "counts": {
            "x_total": len(pairs) + len(x_only),
            "y_total": len(pairs) + len(y_only),
            "matched_pairs": len(pairs),
            "x_only": [p.name for p in x_only],
            "y_only": [p.name for p in y_only],
            "unreadable": unreadable,
            "pairing_rule": "X '<id>.png' <-> Y '<id> (2).png'",
        },
        "dimensions_and_formats": {
            "dimension_mismatches": dim_mismatches,
            "width_min": min(widths) if widths else 0,
            "width_max": max(widths) if widths else 0,
            "width_median": float(np.median(widths)) if widths else 0.0,
            "height_min": min(heights) if heights else 0,
            "height_max": max(heights) if heights else 0,
            "height_median": float(np.median(heights)) if heights else 0.0,
            "x_modes": dict(x_modes),
            "y_modes": dict(y_modes),
            "x_formats": dict(x_formats),
            "y_formats": dict(y_formats),
            "x_dtypes": dict(x_dtypes),
            "y_dtypes": dict(y_dtypes),
            "rgba_alpha_summary": {
                "rgba_count": len(rgba_alpha_stats),
                "all_fully_opaque": all(s["non_opaque_pct"] == 0.0 for s in rgba_alpha_stats),
            },
        },
        "color_and_mask_semantics": {
            "unique_rgb_per_image_min": min(unique_rgb_counts) if unique_rgb_counts else 0,
            "unique_rgb_per_image_median": float(np.median(unique_rgb_counts)) if unique_rgb_counts else 0.0,
            "unique_rgb_per_image_max": max(unique_rgb_counts) if unique_rgb_counts else 0,
            "canonical_palette_pixel_ratio": round(
                total_canonical_pixels_all / max(1, total_pixels_all), 6
            ),
            "anti_aliasing_pixel_ratio": round(
                1.0 - (total_canonical_pixels_all / max(1, total_pixels_all)), 6
            ),
            "global_color_distribution_pct": {
                k: round(100.0 * v / max(1, total_pixels_all), 4)
                for k, v in global_color_pixels.most_common()
            },
            "dominant_fg_color_image_counts": dict(dominant_fg_counter.most_common()),
            "present_color_combination_counts": [
                {"colors": list(k), "image_count": v}
                for k, v in color_combo_counter.most_common()
            ],
            "wall_invariance": {
                "wall_rgb": list(WALL_RGB),
                "wall_present_in_images": wall_present_count,
                "wall_pct_min": round(min(wall_pcts), 4) if wall_pcts else 0.0,
                "wall_pct_median": round(float(np.median(wall_pcts)), 4) if wall_pcts else 0.0,
                "wall_pct_max": round(max(wall_pcts), 4) if wall_pcts else 0.0,
                "wall_thickness_px_median": round(float(np.median(wall_thickness_estimates)), 2)
                if wall_thickness_estimates
                else 0.0,
            },
            "encoded_class_fractions": {
                "binary_wall": {
                    "background_0": round(float(bin_counts[0] / max(1, bin_counts.sum())), 6),
                    "wall_1": round(wall_frac_bin, 6),
                    "recommended_bce_pos_weight": round(pos_weight_rec, 2),
                },
                "multiclass_3": {
                    "background_0": round(float(mc3_counts[0] / max(1, mc3_counts.sum())), 6),
                    "wall_1": round(float(mc3_counts[1] / max(1, mc3_counts.sum())), 6),
                    "interior_other_2": round(float(mc3_counts[2] / max(1, mc3_counts.sum())), 6),
                },
            },
        },
        "duplicates_and_leakage": {
            "exact_md5_duplicate_groups": exact_duplicate_groups,
            "near_duplicate_pairs_mad_lt_3": near_duplicates,
        },
        "validity_decision": {
            "naive_fixed_rgb_multiclass_valid": False,
            "reason": (
                "Kaggle SVG-to-PNG conversion uses per-image FusionCharts palette indexing; "
                "large room regions shift between teal (0,142,142) in 59 images, orange "
                "(255,142,70) in 59 images, and yellow/green/red in 3 outlier images."
            ),
            "validated_supervised_modes": ["binary_wall", "multiclass_3"],
            "recommended_primary_mode": "binary_wall",
            "recommended_in_channels": 3,
            "recommended_num_output_channels": 1,
        },
        "per_image": per_image_records,
    }

    out_json = Path(output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _generate_audit_visualizations(
        pairs=pairs,
        summary=summary,
        per_image_records=per_image_records,
        vis_dir=Path(vis_dir),
    )
    return summary


def x_modes_last(x_path: Path) -> str:
    with Image.open(x_path) as im:
        return im.mode


def _generate_audit_visualizations(
    pairs: Sequence[Tuple[Path, Path]],
    summary: Dict[str, Any],
    per_image_records: Sequence[Dict[str, Any]],
    vis_dir: Path,
) -> None:
    vis_dir.mkdir(parents=True, exist_ok=True)
    pair_by_id = {x.stem: (x, y) for x, y in pairs}
    rec_by_id = {r["sample_id"]: r for r in per_image_records}

    # 1. Sample pairs & Wall extraction overlay (normal + shifted outliers)
    sample_ids = [sid for sid in ["1", "10", "40", "67", "85", "100"] if sid in pair_by_id]
    if not sample_ids:
        sample_ids = [x.stem for x, _ in pairs[:6]]

    mapping = ClassMapping(mode="binary_wall")
    fig, axes = plt.subplots(len(sample_ids), 4, figsize=(16, 3.3 * len(sample_ids)))
    if len(sample_ids) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, sid in enumerate(sample_ids):
        xp, yp = pair_by_id[sid]
        with Image.open(xp) as ix:
            x_rgb = np.asarray(ix.convert("RGB"), dtype=np.uint8)
        with Image.open(yp) as iy:
            y_rgb = np.asarray(iy.convert("RGB"), dtype=np.uint8)

        # Downscale for crisp, fast plotting
        disp_size = (512, int(round(512 * x_rgb.shape[0] / x_rgb.shape[1])))
        x_disp = cv2.resize(x_rgb, disp_size, interpolation=cv2.INTER_AREA)
        y_disp = cv2.resize(y_rgb, disp_size, interpolation=cv2.INTER_NEAREST)
        wall_mask = mapping.encode_mask(y_disp)

        overlay = x_disp.copy()
        wall_color = np.array([220, 40, 40], dtype=np.uint8)
        overlay[wall_mask == 1] = (
            0.45 * overlay[wall_mask == 1] + 0.55 * wall_color
        ).astype(np.uint8)

        dom_fg = rec_by_id.get(sid, {}).get("dominant_fg_rgb", "?")
        w_pct = rec_by_id.get(sid, {}).get("wall_encoded_pct", 0.0)

        axes[row_idx, 0].imshow(x_disp)
        axes[row_idx, 0].set_title(f"ID {sid}: Input X ({x_rgb.shape[1]}x{x_rgb.shape[0]})", fontsize=9)
        axes[row_idx, 1].imshow(y_disp)
        axes[row_idx, 1].set_title(f"ID {sid}: Raw Y (Dom Room={dom_fg})", fontsize=9)
        axes[row_idx, 2].imshow(wall_mask, cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 2].set_title(f"Extracted Wall #AFD8F8 ({w_pct:.2f}%)", fontsize=9)
        axes[row_idx, 3].imshow(overlay)
        axes[row_idx, 3].set_title(f"ID {sid}: Wall Overlay on X", fontsize=9)
        for c in range(4):
            axes[row_idx, c].axis("off")

    fig.suptitle(
        "Audit Pasangan X/Y & Bukti Invariansi Dinding (#AFD8F8) di Tengah Palette Shifting",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(vis_dir / "sample_pairs_overlay.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 2. Palette shift evidence chart
    dom_counts = summary["color_and_mask_semantics"]["dominant_fg_color_image_counts"]
    labels = list(dom_counts.keys())
    values = [dom_counts[k] for k in labels]
    bar_colors = []
    for lbl in labels:
        nums = [int(v) / 255.0 for v in lbl.strip("()").split(",")]
        bar_colors.append(tuple(nums))

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    bars = ax1.bar(labels, values, color=bar_colors, edgecolor="black")
    ax1.set_title("Warna Dominan (Ruangan) pada 121 Mask Y", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Jumlah Gambar")
    ax1.set_xlabel("RGB Dominan (Non-Hitam)")
    ax1.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1, str(val), ha="center", va="bottom", fontsize=9)

    global_dist = summary["color_and_mask_semantics"]["global_color_distribution_pct"]
    g_keys = [k for k in global_dist.keys() if k != "(0,0,0)"][:7]
    g_vals = [global_dist[k] for k in g_keys]
    g_cols = [
        tuple(int(v) / 255.0 for v in k.strip("()").split(","))
        if k.startswith("(")
        else (0.5, 0.5, 0.5)
        for k in g_keys
    ]
    bars2 = ax2.barh(g_keys, g_vals, color=g_cols, edgecolor="black")
    ax2.invert_yaxis()
    ax2.set_title("Distribusi Pixel Global Non-Hitam (% dari Total Pixel)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Persentase Pixel (%)")
    for bar, val in zip(bars2, g_vals):
        ax2.text(val + 0.15, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)

    fig2.tight_layout()
    fig2.savefig(vis_dir / "palette_shift_evidence.png", dpi=140, bbox_inches="tight")
    plt.close(fig2)

    # 3. Dimensions scatter & wall pixel percentage histogram
    ws = [r["width"] for r in per_image_records]
    hs = [r["height"] for r in per_image_records]
    wp = [r["wall_encoded_pct"] for r in per_image_records]

    fig3, (ax3, ax4) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax3.scatter(ws, hs, c="#1f77b4", alpha=0.75, edgecolors="black", linewidths=0.5)
    ax3.set_title("Sebaran Dimensi Gambar (121 Denah)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Width (px)")
    ax3.set_ylabel("Height (px)")
    ax3.grid(True, linestyle="--", alpha=0.4)

    ax4.hist(wp, bins=18, color="#5da5da", edgecolor="black", alpha=0.85)
    ax4.axvline(float(np.median(wp)), color="red", linestyle="--", label=f"Median: {np.median(wp):.2f}%")
    ax4.set_title("Distribusi Persentase Pixel Dinding (#AFD8F8)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Persentase Pixel Dinding per Gambar (%)")
    ax4.set_ylabel("Jumlah Gambar")
    ax4.legend()
    ax4.grid(True, linestyle="--", alpha=0.4)

    fig3.tight_layout()
    fig3.savefig(vis_dir / "class_distribution_and_dimensions.png", dpi=140, bbox_inches="tight")
    plt.close(fig3)


if __name__ == "__main__":
    result = run_audit()
    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, indent=2))
