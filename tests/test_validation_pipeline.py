"""
MedVision AI — Unit Tests for Stage 7.6 Central Validation Pipeline Orchestrator
Location: tests/test_validation_pipeline.py

Tests:
1. End-to-end validation of valid PNG image (Tier 1 -> Tier 2 -> Tier 4).
2. End-to-end validation of valid JPEG image.
3. End-to-end validation of authoritative frontal chest DICOM (ACCEPT).
4. Tier 1 fail-fast: Zero-byte empty file rejected at FILE_VALIDATION stage.
5. Tier 1 fail-fast: Spoofed extension rejected at FILE_VALIDATION stage.
6. Tier 2 fail-fast: Truncated raster rejected at IMAGE_DECODING stage.
7. Tier 3 fail-fast: Multi-frame DICOM rejected at DICOM_VALIDATION stage.
8. Tier 4 rejection: Incompatible modality DICOM rejected at CONTENT_SCREENING stage.
9. Tier 4 rejection: Flat/blank zero-contrast image rejected at CONTENT_SCREENING stage.
10. Raster radiograph domain evaluation returns INDETERMINATE with research disclaimer.
11. Bridge to PyTorch model tensor via to_model_tensor() produces [1, 3, 224, 224].
12. to_model_tensor() safety block when input is marked unsuitable for inference.
13. JSON serialization via to_dict().
14. Parity between in-memory bytes and filesystem file paths.
"""

import io
import unittest
import numpy as np
import torch
from pathlib import Path
from PIL import Image
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian

from src.validation.file_validator import (
    ValidationStatus,
    ScreeningDecision,
    ValidationStage,
    ValidationErrorCode,
)
from src.validation.validation_pipeline import (
    ValidationPipeline,
    ValidationResult,
)


class TestValidationPipeline(unittest.TestCase):
    """End-to-end integration and orchestration unit tests."""

    @classmethod
    def setUpClass(cls):
        # Permissive test configuration to test downstream tensor conversion
        cls.pipeline = ValidationPipeline({
            "validation": {
                "security": {"allow_indeterminate_to_inference": True}
            }
        })
        # Strict pipeline for policy enforcement testing
        cls.strict_pipeline = ValidationPipeline({
            "validation": {
                "security": {"allow_indeterminate_to_inference": False}
            }
        })

    def _create_raster_bytes(self, size=(128, 128), fmt="PNG") -> bytes:
        """Create synthetic contrast-rich raster bytes."""
        arr = np.random.normal(128, 30, size).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="L")
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()

    def _create_dicom_bytes(
        self,
        rows=100,
        cols=100,
        modality="DX",
        body_part="CHEST",
        view_pos="PA",
        num_frames=1,
    ) -> bytes:
        """Create synthetic DICOM bytes."""
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
        file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset("pipe_test.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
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
        ds.ViewPosition = view_pos

        if num_frames > 1:
            ds.NumberOfFrames = str(num_frames)
            arr = (np.random.rand(num_frames, rows, cols) * 1024).astype(np.uint16)
        else:
            arr = np.random.normal(2000, 500, (rows, cols)).clip(0, 4095).astype(np.uint16)

        ds.PixelData = arr.tobytes()
        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        return buf.getvalue()

    def test_01_valid_png_pipeline(self):
        """Verify PNG navigates all tiers and produces canonical array."""
        raw_bytes = self._create_raster_bytes(fmt="PNG")
        res = self.pipeline.validate(raw_bytes, filename_hint="chest_sample.png")

        self.assertTrue(res.is_valid)
        self.assertEqual(res.detected_format, "png")
        self.assertEqual(res.validation_stage, ValidationStage.PIPELINE_COMPLETE)
        self.assertEqual(res.screening_status, "INDETERMINATE")
        self.assertTrue(res.is_suitable_for_inference)
        self.assertIsNotNone(res.canonical_image)
        self.assertEqual(res.canonical_array.shape[2], 3)

    def test_02_valid_jpeg_pipeline(self):
        """Verify JPEG navigates all tiers cleanly."""
        raw_bytes = self._create_raster_bytes(fmt="JPEG")
        res = self.pipeline.validate(raw_bytes, filename_hint="radiograph.jpg")

        self.assertTrue(res.is_valid)
        self.assertEqual(res.detected_format, "jpeg")
        self.assertEqual(res.validation_stage, ValidationStage.PIPELINE_COMPLETE)

    def test_03_authoritative_dicom_accepted(self):
        """Verify frontal chest DICOM is ACCEPTED at pipeline completion."""
        raw_bytes = self._create_dicom_bytes(modality="DX", body_part="CHEST", view_pos="PA")
        res = self.pipeline.validate(raw_bytes, filename_hint="study.dcm")

        self.assertTrue(res.is_valid)
        self.assertEqual(res.status, ValidationStatus.VALID)
        self.assertEqual(res.validation_stage, ValidationStage.PIPELINE_COMPLETE)
        self.assertEqual(res.screening_status, "ACCEPT")
        self.assertTrue(res.is_suitable_for_inference)

    def test_04_tier1_fail_fast_empty_file(self):
        """Verify empty buffer fails immediately at Tier 1."""
        res = self.pipeline.validate(b"", filename_hint="empty.png")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.FILE_VALIDATION)
        self.assertEqual(res.error_code, ValidationErrorCode.FILE_EMPTY)

    def test_05_tier1_fail_fast_spoofed_extension(self):
        """Verify text payload named .png fails at Tier 1."""
        res = self.pipeline.validate(b"echo hello world", filename_hint="malicious.png")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.FILE_VALIDATION)
        self.assertEqual(res.error_code, ValidationErrorCode.UNSUPPORTED_FORMAT)

    def test_06_tier2_fail_fast_truncated_raster(self):
        """Verify truncated image fails at Tier 2 (IMAGE_DECODING)."""
        valid_bytes = self._create_raster_bytes(fmt="JPEG")
        truncated = valid_bytes[: len(valid_bytes) // 3]
        res = self.pipeline.validate(truncated, filename_hint="corrupt.jpg")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.IMAGE_DECODING)
        self.assertIn(
            res.error_code,
            (ValidationErrorCode.IMAGE_TRUNCATED, ValidationErrorCode.IMAGE_DECODE_ERROR),
        )

    def test_07_tier3_fail_fast_multiframe_dicom(self):
        """Verify multi-frame DICOM fails at Tier 3 (DICOM_VALIDATION)."""
        raw_bytes = self._create_dicom_bytes(num_frames=5)
        res = self.pipeline.validate(raw_bytes, filename_hint="multiframe.dcm")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.DICOM_VALIDATION)
        self.assertEqual(res.error_code, ValidationErrorCode.DICOM_MULTIFRAME_REJECTED)

    def test_08_tier4_rejection_incompatible_modality(self):
        """Verify non-chest modality (CT) fails at Tier 4 (CONTENT_SCREENING)."""
        raw_bytes = self._create_dicom_bytes(modality="CT", body_part="CHEST")
        res = self.pipeline.validate(raw_bytes, filename_hint="ct_scan.dcm")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.CONTENT_SCREENING)
        self.assertEqual(res.screening_status, "REJECT")
        self.assertIn(res.error_code, (ValidationErrorCode.SCREENING_REJECTED, ValidationErrorCode.INCOMPATIBLE_MODALITY))

    def test_09_tier4_rejection_blank_image(self):
        """Verify flat/solid image fails at Tier 4 (CONTENT_SCREENING)."""
        solid_img = Image.new("RGB", (100, 100), (0, 0, 0))
        buf = io.BytesIO()
        solid_img.save(buf, format="PNG")
        res = self.pipeline.validate(buf.getvalue(), filename_hint="blank.png")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.CONTENT_SCREENING)
        self.assertEqual(res.screening_status, "REJECT")
        self.assertIn(res.error_code, (ValidationErrorCode.SCREENING_REJECTED, ValidationErrorCode.DEGENERATE_IMAGE))

    def test_10_raster_radiograph_indeterminate_research_notice(self):
        """Verify raster images return INDETERMINATE with clear research disclaimer."""
        raw_bytes = self._create_raster_bytes(fmt="PNG")
        res = self.pipeline.validate(raw_bytes, filename_hint="cxr.png")

        self.assertEqual(res.status, ValidationStatus.VALID)
        self.assertEqual(res.screening_status, "INDETERMINATE")
        self.assertEqual(res.screening_decision, ScreeningDecision.INDETERMINATE)
        self.assertTrue(res.is_valid)
        self.assertFalse(res.is_inference_eligible)
        self.assertTrue(any("Educational/Research" in w for w in res.warnings))

    def test_11_to_model_tensor_conversion(self):
        """Verify to_model_tensor bridges canonical PIL image to [1, 3, 224, 224] FloatTensor for accepted inputs."""
        raw_bytes = self._create_dicom_bytes(modality="DX", body_part="CHEST", view_pos="PA")
        res = self.pipeline.validate(raw_bytes, filename_hint="valid_cxr.dcm")

        self.assertTrue(res.is_inference_eligible)
        tensor = self.pipeline.to_model_tensor(res)
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tensor).all())

    def test_12_to_model_tensor_blocked_by_strict_policy(self):
        """Verify to_model_tensor strictly raises InferenceEligibilityError when input is not ACCEPT."""
        from src.validation.validation_pipeline import InferenceEligibilityError
        raw_bytes = self._create_raster_bytes(fmt="PNG")
        res = self.strict_pipeline.validate(raw_bytes, filename_hint="test.png")

        self.assertFalse(res.is_inference_eligible)
        with self.assertRaises(InferenceEligibilityError):
            self.strict_pipeline.to_model_tensor(res)

    def test_13_to_dict_serialization(self):
        """Verify to_dict returns clean JSON-serializable dictionary."""
        raw_bytes = self._create_raster_bytes(fmt="PNG")
        res = self.pipeline.validate(raw_bytes, filename_hint="test.png")
        d = res.to_dict()

        self.assertIsInstance(d, dict)
        self.assertIn("validation_stage", d)
        self.assertIn("screening_status", d)
        self.assertIn("warnings", d)

    def test_14_byte_buffer_and_file_path_parity(self, tmp_path_factory=None):
        """Verify byte buffer validation produces identical results to saved file path."""
        import tempfile
        raw_bytes = self._create_raster_bytes(fmt="PNG")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            res_bytes = self.pipeline.validate(raw_bytes, filename_hint="scan.png")
            res_path = self.pipeline.validate(tmp_path)

            self.assertEqual(res_bytes.is_valid, res_path.is_valid)
            self.assertEqual(res_bytes.status, res_path.status)
            self.assertEqual(res_bytes.detected_format, res_path.detected_format)
            self.assertEqual(res_bytes.image_width, res_path.image_width)
            self.assertEqual(res_bytes.image_height, res_path.image_height)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


if __name__ == "__main__":
    unittest.main()

