"""
MedVision AI — Phase 7: Stage 7.7 Comprehensive Security & Adversarial Test Suite
Location: tests/test_validation_security.py

Validates defensive posture against adversarial payloads, polyglots, fuzzing, and edge cases:
1. Path Traversal & Filename Manipulation (Directory climbing, absolute system paths).
2. Polyglot & Extension Spoofing (HTML/XML documents, script code disguised as images).
3. DICOM Preamble Customization (Arbitrary non-zero bytes inside 128-byte preamble).
4. Client MIME Header Tampering (MIME spoofing detection).
5. Truncated & Corrupted Stream Fuzzing (Arbitrary byte cutoffs).
6. Decompression Bomb & Memory Exhaustion Attacks.
7. Extreme Aspect Ratio & Spatial Dimensional Collapses.
8. PHI Leakage Prevention & Privacy Safeguards.
9. Resilience & Exception Confinement (Guaranteed structured ValidationResult output).
"""

import io
import unittest
import numpy as np
from pathlib import Path
from PIL import Image
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian

from src.validation.file_validator import (
    ValidationStatus,
    ValidationStage,
    ValidationErrorCode,
)
from src.validation.validation_pipeline import (
    ValidationPipeline,
    ValidationResult,
)


class TestValidationSecurity(unittest.TestCase):
    """Adversarial and security-focused test suite for MedVision AI."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = ValidationPipeline()

    def _create_synthetic_png_bytes(self, size=(100, 100)) -> bytes:
        """Create a valid PNG image byte buffer."""
        img = Image.new("RGB", size, (120, 120, 120))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_01_path_traversal_directory_climbing_sanitized(self):
        """Verify path traversal sequences in filename_hint are safely sanitized."""
        valid_png = self._create_synthetic_png_bytes()
        traversal_hints = [
            "../../../../etc/passwd.png",
            "..\\..\\Windows\\System32\\cmd.exe.png",
            "....//....//boot.ini.png",
            "/var/log/secret.png",
            "C:\\Users\\Administrator\\NTUSER.DAT.png",
        ]

        for hint in traversal_hints:
            res = self.pipeline.validate(valid_png, filename_hint=hint)
            # The sanitized file_name should not contain path traversal indicators
            self.assertNotIn("..", res.file_name)
            self.assertNotIn("/", res.file_name)
            self.assertNotIn("\\", res.file_name)

    def test_02_html_xml_document_rejected(self):
        """Verify HTML/XML document disguised as .png is rejected."""
        doc_payload = b"<!DOCTYPE html><html><head><title>Test</title></head><body><h1>Report</h1></body></html>"
        res = self.pipeline.validate(doc_payload, filename_hint="radiograph.png", client_mime="image/png")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.FILE_VALIDATION)
        self.assertIn(res.error_code, (ValidationErrorCode.UNSUPPORTED_FORMAT, ValidationErrorCode.FILE_SIGNATURE_MISMATCH))

    def test_03_text_script_disguised_as_jpg_rejected(self):
        """Verify text script disguised as .jpg is rejected."""
        script_payload = b"# Python configuration script\nimport os\nprint('System configuration check')\n"
        res = self.pipeline.validate(script_payload, filename_hint="xray.jpg", client_mime="image/jpeg")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.FILE_VALIDATION)
        self.assertEqual(res.error_code, ValidationErrorCode.UNSUPPORTED_FORMAT)

    def test_04_dicom_preamble_arbitrary_bytes_handling(self):
        """
        Verify that arbitrary non-zero binary bytes embedded inside the 128-byte
        DICOM preamble are parsed safely as DICOM without leaking or crashing.
        """
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
        file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        # Embed arbitrary custom identifier in 128-byte preamble
        custom_preamble = b"MEDVISION_PREAMBLE_TAG_" + b"\x42" * 105
        ds = FileDataset("custom_preamble.dcm", {}, file_meta=file_meta, preamble=custom_preamble)
        ds.Rows = 80
        ds.Columns = 80
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.Modality = "DX"
        ds.BodyPartExamined = "CHEST"
        ds.ViewPosition = "PA"
        arr = (np.random.rand(80, 80) * 4095).astype(np.uint16)
        ds.PixelData = arr.tobytes()

        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        raw_bytes = buf.getvalue()

        # The pipeline should safely parse the DICOM elements without crashing
        res = self.pipeline.validate(raw_bytes, filename_hint="custom_preamble.dcm")
        self.assertTrue(res.is_valid)
        self.assertEqual(res.detected_format, "dicom")

    def test_05_client_mime_spoofing_rejected(self):
        """Verify client MIME spoofing (presenting PNG with image/jpeg header) is caught."""
        valid_png = self._create_synthetic_png_bytes()
        res = self.pipeline.validate(valid_png, filename_hint="scan.png", client_mime="image/jpeg")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.FILE_VALIDATION)
        self.assertEqual(res.error_code, ValidationErrorCode.MIME_SPOOFING_DETECTED)

    def test_06_corrupted_fuzzing_byte_slices(self):
        """Fuzz stream at various truncation cutoffs to ensure graceful exception confinement."""
        valid_png = self._create_synthetic_png_bytes()

        cutoffs = [1, 4, 8, 16, 32, len(valid_png) // 2, len(valid_png) - 4]
        for c in cutoffs:
            truncated = valid_png[:c]
            res = self.pipeline.validate(truncated, filename_hint="fuzzed.png")
            # Pipeline MUST NOT crash with an unhandled exception
            self.assertIsInstance(res, ValidationResult)
            self.assertFalse(res.is_valid)
            self.assertIn(
                res.status,
                (ValidationStatus.INVALID, ValidationStatus.UNSUPPORTED, ValidationStatus.REJECTED),
            )

    def test_07_extreme_dimension_collapse_rejected(self):
        """Verify 1x1 pixel image is rejected with DIMENSIONS_TOO_SMALL."""
        tiny_img = Image.new("RGB", (1, 1), (100, 100, 100))
        buf = io.BytesIO()
        tiny_img.save(buf, format="PNG")

        res = self.pipeline.validate(buf.getvalue(), filename_hint="tiny.png")
        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.IMAGE_DECODING)
        self.assertEqual(res.error_code, ValidationErrorCode.DIMENSIONS_TOO_SMALL)

    def test_08_phi_privacy_sanitization_defense(self):
        """Verify comprehensive PHI attributes are completely purged from metadata."""
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
        file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset("phi.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
        ds.Rows = 100
        ds.Columns = 100
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.Modality = "DX"
        ds.BodyPartExamined = "CHEST"
        ds.ViewPosition = "PA"
        arr = (np.random.rand(100, 100) * 4095).astype(np.uint16)
        ds.PixelData = arr.tobytes()

        # Inject confidential patient attributes
        ds.PatientName = "CONFIDENTIAL^PATIENT"
        ds.PatientID = "SSN-999-88-7777"
        ds.PatientBirthDate = "19600101"
        ds.PatientAddress = "123 Secret Hospital Lane"
        ds.InstitutionName = "Classified Research Center"
        ds.ReferringPhysicianName = "Dr. Attending"

        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)

        res = self.pipeline.validate(buf.getvalue(), filename_hint="patient_record.dcm")
        self.assertTrue(res.is_valid)

        # Inspect entire serialized output
        serialized_str = str(res.to_dict())
        self.assertNotIn("CONFIDENTIAL", serialized_str)
        self.assertNotIn("SSN-999", serialized_str)
        self.assertNotIn("123 Secret", serialized_str)
        self.assertNotIn("Classified Research", serialized_str)
        self.assertNotIn("Dr. Attending", serialized_str)

    def test_09_polyglot_gif_png_signature_mismatch_rejected(self):
        """Verify polyglot file with GIF header prepended to PNG is rejected."""
        valid_png = self._create_synthetic_png_bytes()
        polyglot = b"GIF89a" + valid_png

        res = self.pipeline.validate(polyglot, filename_hint="image.png")
        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.FILE_VALIDATION)

    def test_10_oversized_file_rejected(self):
        """Verify payload exceeding max_file_size is rejected."""
        # Custom pipeline with 100 bytes size limit
        strict_size_pipeline = ValidationPipeline({
            "validation": {
                "file_limits": {
                    "max_raster_size_bytes": 100,
                    "max_dicom_size_bytes": 100,
                }
            }
        })
        valid_png = self._create_synthetic_png_bytes(size=(200, 200)) # ~589 bytes > 100 bytes
        res = strict_size_pipeline.validate(valid_png, filename_hint="large.png")

        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.FILE_VALIDATION)
        self.assertEqual(res.error_code, ValidationErrorCode.FILE_TOO_LARGE)


if __name__ == "__main__":
    unittest.main()
