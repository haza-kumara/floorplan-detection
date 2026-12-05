import unittest

from src.data import ClassMapping
from src.training.train import build_checkpoint_metadata


class TrainScriptTests(unittest.TestCase):
    def test_checkpoint_metadata_matches_binary_wall_contract(self):
        mapping = ClassMapping(mode="binary_wall")

        metadata = build_checkpoint_metadata(mapping, image_size=128)

        self.assertEqual(metadata["in_channels"], 3)
        self.assertEqual(metadata["num_classes"], 1)
        self.assertEqual(metadata["image_size"], (128, 128))
        self.assertEqual(metadata["class_names"], {0: "background", 1: "wall"})
        self.assertEqual(metadata["color_map"][1], (175, 216, 248))


if __name__ == "__main__":
    unittest.main()
