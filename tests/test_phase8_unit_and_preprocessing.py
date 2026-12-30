"""
MedVision AI — Phase 8 Unit, Model Lifecycle & Preprocessing Contract Tests
Location: tests/test_phase8_unit_and_preprocessing.py

Verifies:
1. Centralized configuration, explicit CORS validation, and relative path resolution.
2. DenseNet-121 reconstruction (weights=None, 4 classes, exact label order, 6,957,956 params).
3. SHA-256 checkpoint verification (valid match + mismatch + missing checkpoint handling).
4. Deterministic CPU inference inside torch.inference_mode() with finite logits and sigmoid scores.
5. Canonical Phase 2 preprocessing contract (RGB, 224x224, mean=0.50591, std=0.25116,
   applied strictly once, exact parity with ml.data.transforms.get_eval_transforms,
   no ImageNet normalization, no stochastic augmentations).
6. Sanitized validation summary & bounded upload helper.
"""

import asyncio
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian
from starlette.datastructures import UploadFile

from backend.app.core.config import Settings
from backend.app.models.model_manager import DenseNetModelManager
from backend.app.services.preprocessing import (
    build_canonical_phase2_eval_transform,
    convert_eligible_to_model_tensor,
)
from backend.app.services.validation_service import (
    ValidationService,
    read_bounded_upload,
    sanitize_validation_summary,
)
from backend.app.utils.errors import UploadTooLargeError, ValidationRejectionError
from ml.data.transforms import get_eval_transforms
from ml.models.densenet121_model import TARGET_CLASSES


def _make_synthetic_frontal_cxr_dicom(
    rows: int = 128,
    cols: int = 128,
    modality: str = "DX",
    body_part: str = "CHEST",
    view_position: str = "PA",
    include_phi: bool = True,
) -> bytes:
    """Create synthetic DICOM byte payload purely in memory (never accesses NIH test split)."""
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.8.1"
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("synthetic_pa.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Rows = rows
    ds.Columns = cols
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.Modality = modality
    ds.BodyPartExamined = body_part
    ds.ViewPosition = view_position

    if include_phi:
        ds.PatientName = "TEST^SYNTHETIC"
        ds.PatientID = "SYNTH_0001"
        ds.PatientBirthDate = "19700101"

    rng = np.random.default_rng(42)
    arr = rng.integers(100, 3800, size=(rows, cols), dtype=np.uint16)
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


class TestPhase8UnitAndPreprocessing(unittest.TestCase):
    """Unit, model lifecycle, and Phase 2 preprocessing contract tests."""

    @classmethod
    def setUpClass(cls):
        cls.settings = Settings(mongodb_database="medvision_ai_test")
        cls.model_manager = DenseNetModelManager(cls.settings)
        loaded = cls.model_manager.load_model()
        assert loaded, f"Expected model load to succeed: {cls.model_manager.load_error}"
        cls.validation_service = ValidationService(cls.settings)

    @classmethod
    def tearDownClass(cls):
        cls.model_manager.unload()

    def test_01_settings_and_cors_reject_wildcard(self):
        """Settings must disallow wildcard '*' CORS origin and enforce Phase 2 stats."""
        self.assertEqual(self.settings.phase2_norm_mean, [0.50591, 0.50591, 0.50591])
        self.assertEqual(self.settings.phase2_norm_std, [0.25116, 0.25116, 0.25116])
        self.assertEqual(self.settings.target_classes, ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"])
        self.assertNotIn("*", self.settings.cors_origin_list)
        with self.assertRaises(ValueError):
            Settings(cors_origins="*")

    def test_02_model_architecture_hash_and_eval_mode(self):
        """DenseNet-121 must load on CPU with verified SHA-256, 6,957,956 params, eval mode, no grads."""
        meta = self.model_manager.get_metadata()
        self.assertTrue(self.model_manager.is_ready)
        self.assertTrue(meta["checkpoint_verified"])
        self.assertEqual(meta["checkpoint_sha256"], self.settings.expected_checkpoint_sha256)
        self.assertEqual(meta["parameter_count"], 6_957_956)
        self.assertEqual(meta["device"], "cpu")
        self.assertEqual(meta["label_order"], ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"])
        self.assertEqual(meta["gradcam_target_layer"], "model.features.norm5")
        self.assertFalse(self.model_manager.model.training)
        for p in self.model_manager.model.parameters():
            self.assertFalse(p.requires_grad)

    def test_03_checkpoint_tamper_and_missing_rejected(self):
        """Model manager must fail closed on missing checkpoint or SHA-256 mismatch."""
        bad_hash_settings = Settings(expected_checkpoint_sha256="0" * 64)
        mgr_bad_hash = DenseNetModelManager(bad_hash_settings)
        self.assertFalse(mgr_bad_hash.load_model())
        self.assertFalse(mgr_bad_hash.is_ready)
        self.assertIn("SHA-256", mgr_bad_hash.load_error)

        missing_settings = Settings(model_checkpoint_rel_path="artifacts/models/nonexistent.pth")
        mgr_missing = DenseNetModelManager(missing_settings)
        self.assertFalse(mgr_missing.load_model())
        self.assertFalse(mgr_missing.is_ready)

    def test_04_phase2_preprocessing_exact_parity_and_single_normalization(self):
        """
        Verify canonical Phase 2 preprocessing:
        - RGB, 224x224, float32 [1, 3, 224, 224]
        - Exact match with ml.data.transforms.get_eval_transforms(224, mean=0.50591, std=0.25116)
        - Strictly single normalization (NOT ImageNet mean/std, NOT unnormalized [0, 1], NOT double-norm)
        """
        dcm_bytes = _make_synthetic_frontal_cxr_dicom()
        val_res = self.validation_service.validate_and_gate(dcm_bytes, "frontal.dcm", "application/dicom")

        backend_tensor = convert_eligible_to_model_tensor(
            pipeline=self.validation_service.pipeline,
            validation_result=val_res,
            settings=self.settings,
        )

        # Reference Phase 2 transform directly from ml/data/transforms.py
        ref_transform = get_eval_transforms(
            img_size=224,
            mean=[0.50591, 0.50591, 0.50591],
            std=[0.25116, 0.25116, 0.25116],
        )
        ref_tensor = ref_transform(val_res.canonical_image).unsqueeze(0)

        self.assertEqual(tuple(backend_tensor.shape), (1, 3, 224, 224))
        self.assertEqual(backend_tensor.dtype, torch.float32)
        self.assertTrue(torch.isfinite(backend_tensor).all())
        self.assertTrue(torch.allclose(backend_tensor, ref_tensor, atol=1e-7))

        # Verify NOT equal to unnormalized default to_model_tensor() ([0, 1])
        unnorm_tensor = self.validation_service.pipeline.to_model_tensor(val_res)
        self.assertFalse(torch.allclose(backend_tensor, unnorm_tensor))
        # Verify exact mathematical relationship: (unnorm - 0.50591) / 0.25116 == backend_tensor
        expected_math = (unnorm_tensor - 0.50591) / 0.25116
        self.assertTrue(torch.allclose(backend_tensor, expected_math, atol=1e-5))

        # Verify NOT equal to ImageNet normalization
        imagenet_transform = get_eval_transforms(
            img_size=224,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        imagenet_tensor = imagenet_transform(val_res.canonical_image).unsqueeze(0)
        self.assertFalse(torch.allclose(backend_tensor, imagenet_tensor, atol=1e-3))

        # Verify deterministic (no random flip/rotation/affine)
        backend_tensor_2 = convert_eligible_to_model_tensor(
            pipeline=self.validation_service.pipeline,
            validation_result=val_res,
            settings=self.settings,
        )
        self.assertTrue(torch.equal(backend_tensor, backend_tensor_2))

    def test_05_deterministic_inference_logits_and_sigmoid(self):
        """Verify predict_tensor returns deterministic length-4 finite logits and [0, 1] sigmoid scores."""
        dcm_bytes = _make_synthetic_frontal_cxr_dicom()
        val_res = self.validation_service.validate_and_gate(dcm_bytes, "frontal.dcm", "application/dicom")
        tensor = convert_eligible_to_model_tensor(
            pipeline=self.validation_service.pipeline,
            validation_result=val_res,
            settings=self.settings,
        )

        logits_1, probs_1 = self.model_manager.predict_tensor(tensor)
        logits_2, probs_2 = self.model_manager.predict_tensor(tensor)

        self.assertEqual(len(logits_1), 4)
        self.assertEqual(len(probs_1), 4)
        self.assertEqual(logits_1, logits_2)
        self.assertEqual(probs_1, probs_2)
        for z, p in zip(logits_1, probs_1):
            expected_p = float(torch.sigmoid(torch.tensor(z)).item())
            self.assertAlmostEqual(p, expected_p, places=6)
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

        # Verify zero gradients attached to parameters
        for param in self.model_manager.model.parameters():
            self.assertIsNone(param.grad)

    def test_06_phi_sanitized_from_validation_summary(self):
        """Verify PatientName/ID/BirthDate are never exposed in sanitized_validation_summary."""
        dcm_bytes = _make_synthetic_frontal_cxr_dicom(include_phi=True)
        val_res = self.validation_service.validate_and_gate(dcm_bytes, "patient_test.dcm", "application/dicom")
        summary = sanitize_validation_summary(val_res)
        summary_str = str(summary)
        self.assertNotIn("TEST^SYNTHETIC", summary_str)
        self.assertNotIn("SYNTH_0001", summary_str)
        self.assertNotIn("19700101", summary_str)

    def test_07_bounded_upload_rejects_oversized_before_ram_exhaustion(self):
        """Verify read_bounded_upload raises UploadTooLargeError cleanly above max_bytes."""
        payload = io.BytesIO(b"A" * 2048)
        upload = UploadFile(filename="../../evil.dcm", file=payload)

        async def _run():
            return await read_bounded_upload(upload, max_bytes=1024)

        with self.assertRaises(UploadTooLargeError):
            asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
