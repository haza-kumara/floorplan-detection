import unittest

from src.estimation.wall_materials import (
    PrototypeCoefficients,
    WallMeasurementInput,
    calculate_wall_measurement,
    estimate_wall_materials,
)


class WallMaterialsTests(unittest.TestCase):
    def setUp(self):
        self.params = WallMeasurementInput(
            total_wall_length_m=10.0,
            wall_height_m=3.0,
            wall_thickness_m=0.12,
            opening_area_m2=5.0,
            wall_type="red_brick",
            finish_sides=2,
        )
        self.coefficients = PrototypeCoefficients(
            brick_units_per_m2=70.0,
            mortar_cement_kg_per_m2=10.0,
            mortar_sand_m3_per_m2=0.04,
            plaster_cement_kg_per_m2_per_side=6.0,
            plaster_sand_m3_per_m2_per_side=0.02,
            skim_coat_kg_per_m2_per_side=3.0,
            paint_l_per_m2_per_side=0.12,
            waste_factor=0.10,
        )

    def test_measurement_uses_manual_wall_length_and_openings(self):
        measurement = calculate_wall_measurement(self.params)

        self.assertEqual(
            measurement,
            {
                "gross_wall_area_m2": 30.0,
                "net_wall_area_m2": 25.0,
                "wall_volume_m3": 3.0,
            },
        )

    def test_openings_larger_than_gross_area_clamp_net_area_to_zero(self):
        params = WallMeasurementInput(
            total_wall_length_m=2.0,
            wall_height_m=2.0,
            wall_thickness_m=0.1,
            opening_area_m2=10.0,
        )

        self.assertEqual(calculate_wall_measurement(params)["net_wall_area_m2"], 0.0)

    def test_estimate_applies_coefficients_waste_and_finish_sides(self):
        estimate = estimate_wall_materials(self.params, self.coefficients)
        quantities = {item["name"]: item for item in estimate["materials"]["items"]}

        self.assertEqual(quantities["Bata merah"], {"name": "Bata merah", "quantity": 1925.0, "unit": "buah"})
        self.assertEqual(quantities["Semen mortar"], {"name": "Semen mortar", "quantity": 275.0, "unit": "kg"})
        self.assertEqual(quantities["Pasir mortar"], {"name": "Pasir mortar", "quantity": 1.1, "unit": "m3"})
        self.assertEqual(quantities["Semen plester"], {"name": "Semen plester", "quantity": 330.0, "unit": "kg"})
        self.assertEqual(quantities["Pasir plester"], {"name": "Pasir plester", "quantity": 1.1, "unit": "m3"})
        self.assertEqual(quantities["Acian"], {"name": "Acian", "quantity": 165.0, "unit": "kg"})
        self.assertEqual(quantities["Cat"], {"name": "Cat", "quantity": 6.6, "unit": "liter"})
        self.assertEqual(estimate["measurement"]["net_wall_area_m2"], 25.0)

    def test_rejects_invalid_inputs_and_unsupported_wall_type(self):
        with self.assertRaises(ValueError):
            WallMeasurementInput(total_wall_length_m=0, wall_height_m=3, wall_thickness_m=0.1)
        with self.assertRaises(ValueError):
            WallMeasurementInput(total_wall_length_m=1, wall_height_m=3, wall_thickness_m=0.1, opening_area_m2=-1)
        with self.assertRaises(ValueError):
            WallMeasurementInput(total_wall_length_m=1, wall_height_m=3, wall_thickness_m=0.1, finish_sides=3)
        with self.assertRaises(ValueError):
            WallMeasurementInput(total_wall_length_m=1, wall_height_m=3, wall_thickness_m=0.1, wall_type="lightweight_brick")
        with self.assertRaises(ValueError):
            PrototypeCoefficients(waste_factor=-0.01)


if __name__ == "__main__":
    unittest.main()
