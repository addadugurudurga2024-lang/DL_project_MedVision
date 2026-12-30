"""
MedVision AI — Phase 6: Stage 6.3 Grad-CAM Engine Unit Tests
Location: tests/test_gradcam_engine.py

Verifies:
1. Checkpoint loading, parameter freezing, and SHA-256 verification.
2. Target layer selection and hook attachment.
3. Class index and string resolution.
4. Activation and gradient dimensions ([1, 1024, 7, 7]).
5. Class specificity (class 0 vs class 1 produce distinct gradients/heatmaps).
6. Safe normalization ([0.0, 1.0] bounds, no NaNs/Infs).
7. Defensive handling of all-zero heatmaps.
8. Dynamic upsampling matching arbitrary original image dimensions.
9. Multiclass generation across all 4 target pathologies.
10. Strict model weight and checkpoint file preservation (zero parameter drift).
"""

import sys
import unittest
import hashlib
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from PIL import Image
import numpy as np
import torch
import torch.nn as nn

from src.explainability.gradcam import (
    DenseNetGradCAM,
    GradCAMResult,
    load_frozen_densenet_for_gradcam,
    compute_sha256,
    TARGET_CLASSES,
    EXPECTED_CHECKPOINT_SHA256
)

CHECKPOINT_PATH = project_root / "artifacts/models/densenet121/baseline_epoch1/best_model.pth"

class TestGradCAMEngine(unittest.TestCase):
    """Unit test suite for DenseNetGradCAM engine."""

    @classmethod
    def setUpClass(cls):
        """Loads model once for tests and captures initial parameter snapshot."""
        assert CHECKPOINT_PATH.exists(), f"Missing checkpoint: {CHECKPOINT_PATH}"
        cls.initial_checkpoint_sha = compute_sha256(CHECKPOINT_PATH)
        assert cls.initial_checkpoint_sha == EXPECTED_CHECKPOINT_SHA256, "Initial checkpoint hash mismatch!"
        
        cls.model = load_frozen_densenet_for_gradcam(CHECKPOINT_PATH, device="cpu")
        cls.engine = DenseNetGradCAM(cls.model, device="cpu")
        
        # Save snapshot of model weights
        cls.weight_snapshot = {
            name: param.clone() for name, param in cls.model.named_parameters()
        }

    def test_01_checkpoint_loading_and_freezing(self):
        """Verify model parameters are frozen and checkpoint hash matches reference."""
        self.assertEqual(compute_sha256(CHECKPOINT_PATH), EXPECTED_CHECKPOINT_SHA256)
        
        # Check all parameters have requires_grad == False
        for name, param in self.model.named_parameters():
            self.assertFalse(param.requires_grad, f"Parameter {name} is not frozen!")
        
        self.assertFalse(self.model.training, "Model is not in eval mode!")

    def test_02_target_layer_specification(self):
        """Verify target layer defaults to norm5 with 1024 channels."""
        self.assertEqual(self.engine.target_layer_name, "model.features.norm5")
        self.assertIsInstance(self.engine.target_layer, nn.BatchNorm2d)
        self.assertEqual(self.engine.target_layer.num_features, 1024)

    def test_03_class_resolution(self):
        """Verify integer and string class mappings."""
        # Valid integer indices
        for idx, name in enumerate(TARGET_CLASSES):
            res_idx, res_name = self.engine._resolve_class_index(idx)
            self.assertEqual(res_idx, idx)
            self.assertEqual(res_name, name)
            
        # Valid string names (case-insensitive)
        for idx, name in enumerate(TARGET_CLASSES):
            res_idx, res_name = self.engine._resolve_class_index(name)
            self.assertEqual(res_idx, idx)
            self.assertEqual(res_name, name)
            
            res_idx_lower, _ = self.engine._resolve_class_index(name.lower())
            self.assertEqual(res_idx_lower, idx)

        # Invalid index
        with self.assertRaises(ValueError):
            self.engine._resolve_class_index(4)
        with self.assertRaises(ValueError):
            self.engine._resolve_class_index(-1)

        # Invalid name
        with self.assertRaises(ValueError):
            self.engine._resolve_class_index("NonExistentCondition")

    def test_04_activation_and_gradient_dimensions(self):
        """Verify activation and gradient shapes are [1, 1024, 7, 7]."""
        x = torch.randn(1, 3, 224, 224)
        result = self.engine.generate_cam(x, target_class=0)
        
        self.assertIsInstance(result, GradCAMResult)
        self.assertEqual(result.raw_cam.shape, (7, 7))
        self.assertEqual(result.normalized_cam.shape, (224, 224))
        self.assertEqual(result.overlay_image.shape, (224, 224, 3))
        
        act_shape = result.metadata["activation_shape"]
        grad_shape = result.metadata["gradient_shape"]
        self.assertEqual(act_shape, [1, 1024, 7, 7])
        self.assertEqual(grad_shape, [1, 1024, 7, 7])

    def test_05_class_specificity(self):
        """Verify requesting different classes produces distinct class-specific Grad-CAM results."""
        # Use fixed seed for deterministic input
        torch.manual_seed(123)
        x = torch.randn(1, 3, 224, 224)
        
        res_cardio = self.engine.generate_cam(x, target_class=0)  # Cardiomegaly
        res_effusion = self.engine.generate_cam(x, target_class=1)  # Effusion
        
        # Verify logits match model forward pass
        with torch.no_grad():
            expected_logits = self.model(x).squeeze().numpy()
            
        self.assertAlmostEqual(res_cardio.raw_logit, float(expected_logits[0]), places=5)
        self.assertAlmostEqual(res_effusion.raw_logit, float(expected_logits[1]), places=5)
        
        # Verify that raw heatmaps are distinct
        cam_diff = np.max(np.abs(res_cardio.raw_cam - res_effusion.raw_cam))
        self.assertGreater(cam_diff, 1e-4, "Heatmaps for Cardiomegaly and Effusion should not be identical!")

    def test_06_normalization_and_finite_bounds(self):
        """Verify normalized heatmap is strictly in [0.0, 1.0] with no NaNs or Infs."""
        x = torch.randn(1, 3, 224, 224)
        result = self.engine.generate_cam(x, target_class="Pneumonia")
        
        norm_cam = result.normalized_cam
        self.assertFalse(np.isnan(norm_cam).any(), "Normalized CAM contains NaN!")
        self.assertFalse(np.isinf(norm_cam).any(), "Normalized CAM contains Inf!")
        self.assertGreaterEqual(float(norm_cam.min()), 0.0)
        self.assertLessEqual(float(norm_cam.max()), 1.0)

    def test_07_defensive_zero_handling(self):
        """Verify engine safely handles constant or zero activation edge cases."""
        # We can test the normalization logic directly with zero input
        x = torch.zeros(1, 3, 224, 224)
        result = self.engine.generate_cam(x, target_class=3)
        
        self.assertFalse(np.isnan(result.normalized_cam).any())
        self.assertFalse(np.isinf(result.normalized_cam).any())
        self.assertEqual(result.normalized_cam.shape, (224, 224))
        self.assertEqual(result.overlay_image.shape, (224, 224, 3))

    def test_08_dynamic_original_image_upsampling(self):
        """Verify heatmap upsamples dynamically to match arbitrary original image dimensions."""
        # Create arbitrary non-square image (512x768)
        custom_pil = Image.new("RGB", (768, 512), color=(128, 128, 128))
        x = torch.randn(1, 3, 224, 224)
        
        result = self.engine.generate_cam(x, target_class="Effusion", original_image=custom_pil)
        
        self.assertEqual(result.original_size, (768, 512))
        self.assertEqual(result.normalized_cam.shape, (512, 768))
        self.assertEqual(result.overlay_image.shape, (512, 768, 3))

    def test_09_multiclass_generation(self):
        """Verify generate_multiclass_cam returns all 4 classes."""
        x = torch.randn(1, 3, 224, 224)
        results = self.engine.generate_multiclass_cam(x)
        
        self.assertEqual(len(results), 4)
        for c in TARGET_CLASSES:
            self.assertIn(c, results)
            self.assertIsInstance(results[c], GradCAMResult)
            self.assertEqual(results[c].target_class_name, c)

    def test_10_model_and_checkpoint_preservation(self):
        """Verify model parameters did not change and checkpoint file hash is intact."""
        # Compare current weights to snapshot
        for name, initial_tensor in self.weight_snapshot.items():
            current_tensor = dict(self.model.named_parameters())[name]
            diff = torch.max(torch.abs(initial_tensor - current_tensor)).item()
            self.assertEqual(diff, 0.0, f"Model parameter {name} was modified during Grad-CAM!")
            
        # Verify checkpoint file on disk
        post_test_sha = compute_sha256(CHECKPOINT_PATH)
        self.assertEqual(post_test_sha, EXPECTED_CHECKPOINT_SHA256, "Checkpoint file on disk was modified!")

if __name__ == "__main__":
    unittest.main()

