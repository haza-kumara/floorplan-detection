import unittest

import torch

from src.models.unet import UNet
from src.training.losses import BCEDiceLoss, build_criterion


class UNetTrainingTests(unittest.TestCase):
    def test_unet_preserves_spatial_shape_for_binary_logits(self):
        model = UNet(in_channels=3, num_classes=1, features=(8, 16, 32))
        output = model(torch.randn(2, 3, 65, 67))

        self.assertEqual(output.shape, (2, 1, 65, 67))

    def test_unet_rejects_nonpositive_channel_counts(self):
        with self.assertRaises(ValueError):
            UNet(in_channels=0, num_classes=1)

    def test_binary_loss_accepts_single_channel_logits_and_target(self):
        criterion = build_criterion("binary", pos_weight=20.0)
        logits = torch.zeros(2, 1, 8, 8, requires_grad=True)
        target = torch.ones(2, 1, 8, 8)

        loss = criterion(logits, target)
        loss.backward()

        self.assertIsInstance(criterion, BCEDiceLoss)
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logits.grad)

    def test_multiclass_loss_accepts_class_index_mask(self):
        criterion = build_criterion("multiclass")
        logits = torch.randn(2, 3, 8, 8, requires_grad=True)
        target = torch.randint(0, 3, (2, 8, 8), dtype=torch.long)

        loss = criterion(logits, target)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
