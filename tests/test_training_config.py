import unittest

from src.training.config import TrainingConfig


class TrainingConfigTests(unittest.TestCase):
    def test_binary_config_requires_one_logit_channel(self):
        config = TrainingConfig(task="binary", num_classes=1, image_size=128)

        self.assertEqual(config.in_channels, 3)
        self.assertEqual(config.num_classes, 1)

    def test_multiclass_config_requires_at_least_two_classes(self):
        with self.assertRaises(ValueError):
            TrainingConfig(task="multiclass", num_classes=1)

    def test_invalid_split_or_image_size_is_rejected(self):
        with self.assertRaises(ValueError):
            TrainingConfig(task="binary", num_classes=1, image_size=0)
        with self.assertRaises(ValueError):
            TrainingConfig(task="binary", num_classes=1, train_fraction=0.9, val_fraction=0.2)


if __name__ == "__main__":
    unittest.main()
