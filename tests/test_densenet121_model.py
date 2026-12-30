"""
MedVision AI - Phase 3: Unit Tests for DenseNet-121 Architecture
Location: tests/test_densenet121_model.py
"""

import unittest
import torch
import torch.nn as nn
from ml.models.densenet121_model import (
    build_densenet121,
    count_parameters,
    verify_model_architecture,
    DenseNet121MultiLabel,
    TARGET_CLASSES,
    NUM_CLASSES
)

class TestDenseNet121Architecture(unittest.TestCase):
    """Test Suite for DenseNet-121 model construction and behavior."""

    def test_construction_and_weights_none(self):
        """Verify DenseNet-121 constructs from scratch with weights=None."""
        model = build_densenet121(num_classes=4, pretrained=False, seed=42)
        self.assertIsInstance(model, DenseNet121MultiLabel)
        self.assertEqual(model.num_classes, 4)
        self.assertEqual(model.target_classes, TARGET_CLASSES)

    def test_pretrained_forbidden(self):
        """Verify that attempting to set pretrained=True raises ValueError."""
        with self.assertRaises(ValueError):
            _ = build_densenet121(pretrained=True)

    def test_parameter_counts(self):
        """Verify parameter count matches DenseNet-121 (6,957,956 params)."""
        model = build_densenet121(num_classes=4, pretrained=False)
        total, trainable = count_parameters(model)
        self.assertEqual(total, 6957956)
        self.assertEqual(trainable, 6957956)

    def test_forward_output_shapes(self):
        """Verify output shape [B, 4] across batch sizes 1, 2, and 4."""
        model = build_densenet121(num_classes=4, pretrained=False, seed=42)
        model.eval()

        for b in [1, 2, 4]:
            x = torch.randn(b, 3, 224, 224)
            with torch.no_grad():
                out = model(x)
            self.assertEqual(out.shape, (b, 4))
            self.assertTrue(torch.isfinite(out).all())

    def test_backward_pass_and_gradients(self):
        """Verify forward and backward propagation computes finite gradients."""
        model = build_densenet121(num_classes=4, pretrained=False, seed=42)
        verif = verify_model_architecture(model, batch_size=2)
        self.assertEqual(verif["status"], "PASS")
        self.assertTrue(verif["has_gradients"])
        self.assertTrue(verif["finite_gradients"])

    def test_reproducible_initialization(self):
        """Verify that identical seeds produce identical initial weights."""
        m1 = build_densenet121(num_classes=4, pretrained=False, seed=42)
        m2 = build_densenet121(num_classes=4, pretrained=False, seed=42)

        p1 = next(m1.parameters())
        p2 = next(m2.parameters())
        self.assertTrue(torch.equal(p1, p2))

    def test_feature_extractor_hook(self):
        """Verify get_features returns feature map with 1024 channels."""
        model = build_densenet121(num_classes=4, pretrained=False, seed=42)
        model.eval()
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            feat = model.get_features(x)
        self.assertEqual(feat.shape[1], 1024)
        self.assertEqual(feat.shape[0], 1)

if __name__ == "__main__":
    unittest.main()

