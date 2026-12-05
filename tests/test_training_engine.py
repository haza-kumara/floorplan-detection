import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.engine import fit
from src.training.losses import build_criterion


class TrainingEngineTests(unittest.TestCase):
    def test_fit_trains_validates_and_saves_best_checkpoint(self):
        images = torch.randn(4, 3, 16, 16)
        masks = (images[:, :1] > 0).float()
        loader = DataLoader(TensorDataset(images, masks), batch_size=2)
        model = nn.Conv2d(3, 1, kernel_size=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best_model.pth"
            history = fit(
                model=model,
                train_loader=loader,
                val_loader=loader,
                criterion=build_criterion("binary"),
                optimizer=optimizer,
                device=torch.device("cpu"),
                epochs=2,
                checkpoint_path=checkpoint,
                checkpoint_metadata={"in_channels": 3, "num_classes": 1, "image_size": (16, 16)},
            )

            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)

        self.assertEqual(saved["in_channels"], 3)
        self.assertEqual(saved["num_classes"], 1)
        self.assertEqual(saved["image_size"], (16, 16))

        self.assertEqual(len(history["train_loss"]), 2)
        self.assertEqual(len(history["val_loss"]), 2)
        self.assertTrue(checkpoint.name == "best_model.pth")
        self.assertIn("model_state_dict", saved)
        self.assertIn(saved["epoch"], (1, 2))


if __name__ == "__main__":
    unittest.main()
