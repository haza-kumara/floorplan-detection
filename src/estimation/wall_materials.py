"""Wall quantity measurement and prototype material estimation.

This module does not derive wall length from a segmentation mask. The caller must
supply a manually measured total wall length in metres.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WallMeasurementInput:
    """Manual wall dimensions for a 2D floor-plan prototype."""

    total_wall_length_m: float
    wall_height_m: float
    wall_thickness_m: float
    opening_area_m2: float = 0.0
    wall_type: str = "red_brick"
    finish_sides: int = 2

    def __post_init__(self) -> None:
        if self.total_wall_length_m <= 0:
            raise ValueError("total_wall_length_m must be positive")
        if self.wall_height_m <= 0:
            raise ValueError("wall_height_m must be positive")
        if self.wall_thickness_m <= 0:
            raise ValueError("wall_thickness_m must be positive")
        if self.opening_area_m2 < 0:
            raise ValueError("opening_area_m2 cannot be negative")
        if self.wall_type != "red_brick":
            raise ValueError("prototype supports only wall_type='red_brick'")
        if self.finish_sides not in (0, 1, 2):
            raise ValueError("finish_sides must be 0, 1, or 2")


@dataclass(frozen=True)
class PrototypeCoefficients:
    """Explicit, editable prototype assumptions; not a construction standard."""

    brick_units_per_m2: float = 70.0
    mortar_cement_kg_per_m2: float = 10.0
    mortar_sand_m3_per_m2: float = 0.04
    plaster_cement_kg_per_m2_per_side: float = 6.0
    plaster_sand_m3_per_m2_per_side: float = 0.02
    skim_coat_kg_per_m2_per_side: float = 3.0
    paint_l_per_m2_per_side: float = 0.12
    waste_factor: float = 0.10

    def __post_init__(self) -> None:
        values = self.__dict__
        if any(value < 0 for value in values.values()):
            raise ValueError("coefficients and waste_factor cannot be negative")


def calculate_wall_measurement(params: WallMeasurementInput) -> dict[str, float]:
    """Calculate gross area, opening-adjusted net area, and wall volume."""
    gross_area = params.total_wall_length_m * params.wall_height_m
    net_area = max(0.0, gross_area - params.opening_area_m2)
    volume = net_area * params.wall_thickness_m
    return {
        "gross_wall_area_m2": round(gross_area, 6),
        "net_wall_area_m2": round(net_area, 6),
        "wall_volume_m3": round(volume, 6),
    }


def _item(name: str, quantity: float, unit: str) -> dict[str, Any]:
    return {"name": name, "quantity": round(quantity, 6), "unit": unit}


def estimate_wall_materials(
    params: WallMeasurementInput,
    coefficients: PrototypeCoefficients | None = None,
) -> dict[str, Any]:
    """Estimate red-brick wall materials from manual dimensions.

    Waste applies to every material quantity. Plaster, skim coat, and paint use
    ``net_wall_area_m2 * finish_sides``. Openings reduce all area-based materials.
    """
    coefficients = coefficients or PrototypeCoefficients()
    measurement = calculate_wall_measurement(params)
    net_area = measurement["net_wall_area_m2"]
    finish_area = net_area * params.finish_sides
    with_waste = 1.0 + coefficients.waste_factor

    items = [
        _item("Bata merah", net_area * coefficients.brick_units_per_m2 * with_waste, "buah"),
        _item("Semen mortar", net_area * coefficients.mortar_cement_kg_per_m2 * with_waste, "kg"),
        _item("Pasir mortar", net_area * coefficients.mortar_sand_m3_per_m2 * with_waste, "m3"),
        _item("Semen plester", finish_area * coefficients.plaster_cement_kg_per_m2_per_side * with_waste, "kg"),
        _item("Pasir plester", finish_area * coefficients.plaster_sand_m3_per_m2_per_side * with_waste, "m3"),
        _item("Acian", finish_area * coefficients.skim_coat_kg_per_m2_per_side * with_waste, "kg"),
        _item("Cat", finish_area * coefficients.paint_l_per_m2_per_side * with_waste, "liter"),
    ]
    return {
        "measurement": measurement,
        "materials": {"items": items},
        "assumptions": {
            "wall_type": params.wall_type,
            "finish_sides": params.finish_sides,
            "waste_factor": coefficients.waste_factor,
            "coefficient_set": "prototype_example_not_construction_standard",
            "wall_length_source": "manual_input",
        },
    }
