from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
PRICES = pd.read_csv(ROOT / "data" / "material_prices.csv")
COLORS = [
    (180, 210, 120), (140, 180, 240), (230, 180, 130), (190, 150, 230),
    (130, 220, 235), (210, 210, 130), (160, 230, 170), (150, 160, 240),
]


def _merge_segments(segments: list[tuple[float, int, int]], tolerance: float):
    if not segments:
        return []
    groups: list[list] = []
    for pos, start, end in sorted(segments):
        if not groups or abs(pos - groups[-1][0]) > tolerance:
            groups.append([pos, [(start, end)]])
        else:
            groups[-1][1].append((start, end))
    merged = []
    for pos, ranges in groups:
        start, end = sorted(ranges)[0]
        for next_start, next_end in sorted(ranges)[1:]:
            if next_start <= end + tolerance:
                end = max(end, next_end)
            else:
                merged.append((round(pos), start, end))
                start, end = next_start, next_end
        merged.append((round(pos), start, end))
    return merged


def _preprocess(image: np.ndarray):
    height, width = image.shape[:2]
    factor = max(height, width) / 1950.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, threshold = cv2.threshold(blur, 200, 255, cv2.THRESH_BINARY_INV)
    light_size = max(1, min(2, round(2 * factor)))
    light_kernel = np.ones((light_size, light_size), np.uint8)
    opened = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, light_kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    no_text = np.zeros_like(threshold)
    length_limit = max(15, round(45 * factor))
    area_limit = max(80, round(600 * factor * factor))
    for index in range(1, count):
        component_width = stats[index, cv2.CC_STAT_WIDTH]
        component_height = stats[index, cv2.CC_STAT_HEIGHT]
        component_area = stats[index, cv2.CC_STAT_AREA]
        if max(component_width, component_height) > length_limit or component_area > area_limit:
            no_text[labels == index] = 255
    no_text = cv2.dilate(no_text, light_kernel, iterations=1)

    close_size = max(3, min(11, round(9 * factor)))
    opening_size = max(3, min(7, round(7 * factor)))
    closed = cv2.morphologyEx(no_text, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((opening_size, opening_size), np.uint8))

    horizontal = cv2.morphologyEx(
        opened, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, round(45 * factor)), max(2, min(6, round(4 * factor)))))
    )
    vertical = cv2.morphologyEx(
        opened, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(2, min(6, round(4 * factor))), max(20, round(50 * factor))))
    )
    original_walls = cv2.bitwise_or(horizontal, vertical)
    gap = max(25, round(115 * factor))
    wall_thickness = max(2, min(6, round(4 * factor)))
    joined = cv2.bitwise_or(
        cv2.morphologyEx(horizontal, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (gap, wall_thickness))),
        cv2.morphologyEx(vertical, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (wall_thickness, gap))),
    )
    outer = cv2.morphologyEx(opened, cv2.MORPH_OPEN, np.ones((max(6, round(16 * factor)),) * 2, np.uint8))
    outer_thickness = max(5, round(15 * factor))
    outer_h = cv2.morphologyEx(outer, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, round(42 * factor)), outer_thickness)))
    outer_v = cv2.morphologyEx(outer, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (outer_thickness, max(25, round(75 * factor)))))
    outer_gap = max(40, round(230 * factor))
    joined = cv2.bitwise_or(joined, cv2.bitwise_or(
        cv2.morphologyEx(outer_h, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (outer_gap, outer_thickness))),
        cv2.morphologyEx(outer_v, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (outer_thickness, outer_gap))),
    ))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(joined, np.ones((7, 7), np.uint8)))
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        building = (labels == largest).astype(np.uint8) * 255
        return gray, threshold, opened, cv2.bitwise_and(original_walls, building), cv2.bitwise_and(joined, building), factor
    return gray, threshold, opened, original_walls, joined, factor


def _detect(image: np.ndarray, original_walls: np.ndarray, clean_walls: np.ndarray, factor: float):
    height, width = clean_walls.shape
    dense = cv2.morphologyEx(original_walls, cv2.MORPH_CLOSE, np.ones((max(3, round(15 * factor)),) * 2, np.uint8))
    skeleton = np.zeros_like(dense)
    remainder = dense.copy()
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(100):
        eroded = cv2.erode(remainder, cross)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(remainder, cv2.dilate(eroded, cross)))
        remainder = eroded
        if cv2.countNonZero(remainder) == 0:
            break
    raw_lines = cv2.HoughLinesP(skeleton, 1, np.pi / 180, 15, minLineLength=max(10, round(30 * factor)), maxLineGap=max(5, round(20 * factor)))
    horizontal, vertical, lines = [], [], []
    if raw_lines is not None:
        for x1, y1, x2, y2 in raw_lines.reshape(-1, 4):
            length = math.hypot(x2 - x1, y2 - y1)
            if length < 5:
                continue
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            if angle <= 15 or angle >= 165:
                horizontal.append(((y1 + y2) / 2, min(x1, x2), max(x1, x2)))
            elif 75 <= angle <= 105:
                vertical.append(((x1 + x2) / 2, min(y1, y2), max(y1, y2)))
            else:
                lines.append((x1, y1, x2, y2, "Diagonal", length))
    tolerance = max(10, 26 * factor)
    for y, x1, x2 in _merge_segments(horizontal, tolerance):
        if x2 - x1 >= 10:
            lines.append((x1, y, x2, y, "Horizontal", float(x2 - x1)))
    for x, y1, y2 in _merge_segments(vertical, tolerance):
        if y2 - y1 >= 10:
            lines.append((x, y1, x, y2, "Vertikal", float(y2 - y1)))

    edge_walls = clean_walls.copy()
    edge_walls[:2, :] = edge_walls[-2:, :] = 0
    edge_walls[:, :2] = edge_walls[:, -2:] = 0
    rooms_mask = cv2.bitwise_not(edge_walls)
    flood_mask = np.zeros((height + 2, width + 2), np.uint8)
    for x, y in [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]:
        if rooms_mask[y, x]:
            cv2.floodFill(rooms_mask, flood_mask, (x, y), 0)
    room_kernel = max(5, round(18 * factor))
    rooms_mask = cv2.morphologyEx(rooms_mask, cv2.MORPH_OPEN, np.ones((room_kernel, room_kernel), np.uint8))
    contours, _ = cv2.findContours(rooms_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = height * width
    rooms = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if image_area * .002 <= area <= image_area * .65:
            x, y, w, h = cv2.boundingRect(contour)
            moments = cv2.moments(contour)
            center = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])) if moments["m00"] else (x + w // 2, y + h // 2)
            rooms.append({"contour": contour, "area_px": area, "bbox": (w, h), "center": center})
    rooms.sort(key=lambda room: (room["center"][1] // max(50, round(height * .12)), room["center"][0]))
    return lines, rooms_mask, rooms


def _as_image(array: np.ndarray) -> Image.Image:
    if array.ndim == 2:
        return Image.fromarray(array)
    return Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))


def _preprocessing_panel(original, gray, threshold, opened, clean_walls):
    items = [original, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cv2.cvtColor(threshold, cv2.COLOR_GRAY2BGR), cv2.cvtColor(opened, cv2.COLOR_GRAY2BGR), cv2.cvtColor(clean_walls, cv2.COLOR_GRAY2BGR)]
    small = [cv2.resize(item, (360, 300)) for item in items]
    return _as_image(cv2.hconcat(small))


def analyze_floorplan(image_bytes: bytes, reference_px: float, reference_m: float, tile_id="keramik_40x40", wall_height=3.0, paint_sides=1, coats=2, doors=0, windows=0):
    if reference_px <= 0 or reference_m <= 0 or wall_height <= 0 or paint_sides not in (1, 2) or coats < 1 or doors < 0 or windows < 0:
        raise ValueError("Parameter kalibrasi dan material tidak valid.")
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Gambar tidak valid. Gunakan PNG, JPG, atau JPEG.")
    pixels_per_meter = reference_px / reference_m
    gray, threshold, opened, original_walls, clean_walls, factor = _preprocess(image)
    lines, rooms_mask, rooms = _detect(image, original_walls, clean_walls, factor)
    overlay = image.copy()
    for index, room in enumerate(rooms, 1):
        cv2.drawContours(overlay, [room["contour"]], -1, COLORS[(index - 1) % len(COLORS)], -1)
    segmented = cv2.addWeighted(overlay, .45, image, .55, 0)
    for index, room in enumerate(rooms, 1):
        area_m2 = room["area_px"] / pixels_per_meter ** 2
        x, y = room["center"]
        label = f"R{index}\n{area_m2:.2f} m2"
        label_scale = max(.55, .75 * factor)
        label_thickness = max(1, round(2 * factor))
        label_width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, label_scale, label_thickness)[0][0] for line in label.splitlines())
        label_height = sum(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, label_scale, label_thickness)[0][1] + 8 for line in label.splitlines()) + 8
        left, top = x - label_width // 2 - 8, y - label_height // 2
        cv2.rectangle(segmented, (left, top), (left + label_width + 16, top + label_height), (255, 255, 255), -1)
        cv2.rectangle(segmented, (left, top), (left + label_width + 16, top + label_height), (30, 30, 30), 2)
        for line_index, line in enumerate(label.splitlines()):
            baseline = top + 8 + (line_index + 1) * (cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, label_scale, label_thickness)[0][1] + 8)
            cv2.putText(segmented, line, (left + 8, baseline), cv2.FONT_HERSHEY_SIMPLEX, label_scale, (10, 10, 140), label_thickness)
    walls_view = image.copy()
    for x1, y1, x2, y2, orientation, _ in lines:
        color = (220, 90, 20) if orientation == "Horizontal" else (30, 50, 220) if orientation == "Vertikal" else (20, 160, 20)
        cv2.line(walls_view, (int(x1), int(y1)), (int(x2), int(y2)), color, max(2, round(4 * factor)))
    detection = _as_image(cv2.hconcat([cv2.resize(image, (600, 500)), cv2.resize(walls_view, (600, 500)), cv2.resize(segmented, (600, 500))]))

    rows = []
    for index, room in enumerate(rooms, 1):
        long_side, short_side = sorted(room["bbox"], reverse=True)
        rows.append({"ID Ruangan": f"R{index}", "Panjang BBox (m)": round(long_side / pixels_per_meter, 2), "Lebar BBox (m)": round(short_side / pixels_per_meter, 2), "Luas Kontur (m²)": round(room["area_px"] / pixels_per_meter ** 2, 2)})
    total_floor_area = sum(row["Luas Kontur (m²)"] for row in rows)
    wall_length = sum(line[5] for line in lines) / pixels_per_meter
    tile = PRICES.loc[PRICES["id_material"] == tile_id].iloc[0]
    tile_size_m = int(tile_id.split("_")[1].split("x")[0]) / 100
    tile_count = math.ceil(total_floor_area / (tile_size_m ** 2) * 1.1)
    gross_paint_area = wall_length * wall_height * paint_sides
    opening_area = (doors * 1.89 + windows * 1.2) * paint_sides
    paint_liters = math.ceil(max(0, gross_paint_area - opening_area) * coats / 10)
    paint = PRICES.loc[PRICES["id_material"] == "cat_standar_liter"].iloc[0]
    tile_cost = tile_count * float(tile["harga_satuan"])
    paint_cost = paint_liters * float(paint["harga_satuan"])
    return {"room_count": len(rooms), "room_labels": [row["ID Ruangan"] for row in rows], "line_count": len(lines), "total_floor_area": round(total_floor_area, 2), "wall_length": round(wall_length, 2), "tile_count": tile_count, "paint_liters": paint_liters, "tile_cost": round(tile_cost), "paint_cost": round(paint_cost), "total_cost": round(tile_cost + paint_cost), "room_rows": rows, "preprocessing_image": _preprocessing_panel(image, gray, threshold, opened, clean_walls), "detection_image": detection}


def _rupiah(value):
    return f"Rp{value:,.0f}".replace(",", ".")


def main():
    import streamlit as st

    st.set_page_config(page_title="SmartPlan", page_icon="🏠", layout="wide")
    st.title("SmartPlan")
    st.caption("Analisis denah: preprocessing → deteksi ruangan → estimasi material dan biaya.")
    with st.sidebar:
        st.header("Input demo")
        use_demo = st.toggle("Pakai denah contoh", value=True)
        upload = st.file_uploader("Unggah denah", type=["png", "jpg", "jpeg"], disabled=use_demo)
        reference_px = st.number_input("Panjang referensi (piksel)", min_value=1.0, value=269.7)
        reference_m = st.number_input("Panjang sebenarnya (meter)", min_value=0.01, value=3.35)
        tile_id = st.selectbox("Keramik", PRICES[PRICES["kategori"] == "Keramik Lantai"]["id_material"], index=1)
        wall_height = st.number_input("Tinggi dinding (meter)", min_value=0.1, value=3.0)
        paint_sides = st.selectbox("Sisi dicat", [1, 2])
        coats = st.number_input("Lapisan cat", min_value=1, value=2, step=1)
        doors = st.number_input("Jumlah pintu", min_value=0, value=0, step=1)
        windows = st.number_input("Jumlah jendela", min_value=0, value=0, step=1)
        run = st.button("Analisis denah", type="primary", use_container_width=True)
    data = (ROOT / "dataset" / "raw" / "X" / "1.png").read_bytes() if use_demo else upload.getvalue() if upload else None
    if run:
        if not data:
            st.error("Unggah gambar denah atau aktifkan denah contoh.")
            return
        with st.spinner("Mendeteksi dinding dan ruangan..."):
            try:
                result = analyze_floorplan(data, reference_px, reference_m, tile_id, wall_height, paint_sides, int(coats), int(doors), int(windows))
            except (ValueError, IndexError) as error:
                st.error(str(error))
                return
        st.subheader("Ringkasan")
        columns = st.columns(5)
        values = [("Ruangan", result["room_count"]), ("Luas lantai", f"{result['total_floor_area']:.2f} m²"), ("Panjang dinding", f"{result['wall_length']:.2f} m"), ("Keramik", f"{result['tile_count']} keping"), ("Cat", f"{result['paint_liters']} liter")]
        for column, (label, value) in zip(columns, values):
            column.metric(label, value)
        st.subheader("1. Preprocessing")
        st.image(result["preprocessing_image"], use_container_width=True)
        st.caption("Dari kiri: asli, grayscale, threshold, morphology, dinding bersih.")
        st.subheader("2. Deteksi dinding dan ruangan")
        st.image(result["detection_image"], use_container_width=True)
        st.caption(f"{result['line_count']} segmen dinding. Panel tengah: garis dinding. Panel kanan: area ruangan.")
        left, right = st.columns(2)
        with left:
            st.subheader("3. Luas ruangan")
            st.dataframe(pd.DataFrame(result["room_rows"]), use_container_width=True, hide_index=True)
        with right:
            st.subheader("4. Estimasi biaya")
            st.dataframe(pd.DataFrame([{"Material": "Keramik lantai", "Kebutuhan": f"{result['tile_count']} keping", "Biaya": _rupiah(result["tile_cost"])}, {"Material": "Cat dinding", "Kebutuhan": f"{result['paint_liters']} liter", "Biaya": _rupiah(result["paint_cost"])}]), use_container_width=True, hide_index=True)
            st.metric("Total estimasi", _rupiah(result["total_cost"]))
        st.info("Harga berasal dari data/material_prices.csv. Hasil adalah estimasi awal; kualitas deteksi bergantung pada ketebalan dan kontras garis denah.")
    else:
        st.info("Tekan “Analisis denah”. Mode default memakai 1.png supaya demo tidak perlu upload.")


if __name__ == "__main__":
    main()
