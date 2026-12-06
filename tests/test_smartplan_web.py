from pathlib import Path


def test_analyze_demo_floorplan_returns_measurements_and_costs():
    from app import analyze_floorplan

    result = analyze_floorplan(Path("dataset/raw/X/1.png").read_bytes(), 269.7, 3.35)

    assert result["room_count"] > 0
    assert result["total_floor_area"] > 0
    assert result["tile_count"] > 0
    assert result["paint_liters"] > 0
    assert len(result["room_rows"]) == result["room_count"]
    assert result["room_labels"] == [f"R{index}" for index in range(1, result["room_count"] + 1)]
    assert result["preprocessing_image"].size[0] > 0
    assert result["detection_image"].size[0] > 0
