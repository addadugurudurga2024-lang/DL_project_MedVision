"""
MedVision AI — Unit Tests for Stage 7.5 Chest X-Ray Content Screening Engine
Location: tests/test_content_screening.py

Tests:
1. Rejection of flat / blank zero-contrast images (std < min_intensity_std).
2. Rejection of quantized / synthetic step artifacts.
3. Rejection of non-chest modalities (CT, MR, US) via DICOM metadata.
4. Rejection of non-chest anatomical body parts (Knee, Brain, Pelvis) via DICOM metadata.
5. Rejection of lateral radiographic projections (LATERAL view).
6. Authoritative acceptance of frontal chest DICOM (Modality=DX, BodyPart=CHEST, View=PA).
7. Authoritative acceptance of AP frontal chest DICOM.
8. INDETERMINATE classification for valid raster images without semantic OOD model.
9. Verification that INDETERMINATE generates educational/research disclaimers.
10. Configurable allow_indeterminate_to_inference flag verification.
11. End-to-end integration with DecodedImageResult.
12. End-to-end integration with DICOMValidationResult.
13. Clean dictionary serialization via to_dict().
"""

import unittest
import numpy as np
from PIL import Image

from src.validation.file_validator import (
    ValidationStatus,
    ValidationErrorCode,
    ScreeningDecision,
)
from src.validation.image_decoder import DecodedImageResult
from src.validation.dicom_validator import DICOMValidationResult
from src.validation.content_screening import (
    CXRContentScreening,
    ScreeningStatus,
    ScreeningResult,
)


class TestCXRContentScreening(unittest.TestCase):
    """Unit test suite for Tier 4 content screening and domain suitability checks."""

    @classmethod
    def setUpClass(cls):
        cls.screener = CXRContentScreening()

    def _create_sample_array(self, size=(128, 128), mean=128.0, std=30.0) -> np.ndarray:
        """Helper to create a synthetic grayscale array with naturalistic contrast."""
        arr = np.random.normal(mean, std, size).clip(0, 255).astype(np.uint8)
        return np.stack([arr, arr, arr], axis=-1)

    def test_01_flat_blank_image_rejected(self):
        """Verify flat/solid color images with zero contrast are rejected."""
        solid_black = np.zeros((100, 100, 3), dtype=np.uint8)
        res = self.screener.screen(solid_black)

        self.assertEqual(res.screening_status, ScreeningStatus.REJECT)
        self.assertFalse(res.is_suitable_for_inference)
        self.assertIn("heuristic_dynamic_range", res.screening_method)

    def test_02_quantized_artifact_rejected(self):
        """Verify images with fewer than minimum unique intensity values are rejected."""
        # 2 unique values (e.g. pure binary black and white)
        binary_img = np.zeros((100, 100, 3), dtype=np.uint8)
        binary_img[:50, :, :] = 255
        res = self.screener.screen(binary_img)

        self.assertEqual(res.screening_status, ScreeningStatus.REJECT)
        self.assertIn("quantized", res.screening_reason.lower())

    def test_03_incompatible_modality_rejected(self):
        """Verify non-radiographic modalities (CT, MR, US) are rejected via metadata."""
        arr = self._create_sample_array()

        for bad_mod in ["CT", "MR", "MRI", "US", "NM"]:
            res = self.screener.screen(arr, metadata={"modality": bad_mod, "body_part_examined": "CHEST"})
            self.assertEqual(res.screening_status, ScreeningStatus.REJECT)
            self.assertFalse(res.is_suitable_for_inference)
            self.assertIn("modality", res.screening_method)

    def test_04_incompatible_anatomy_rejected(self):
        """Verify non-chest body parts (KNEE, BRAIN, PELVIS) are rejected via metadata."""
        arr = self._create_sample_array()

        for bad_part in ["KNEE", "BRAIN", "PELVIS", "HAND", "FOOT"]:
            res = self.screener.screen(arr, metadata={"modality": "DX", "body_part_examined": bad_part})
            self.assertEqual(res.screening_status, ScreeningStatus.REJECT)
            self.assertFalse(res.is_suitable_for_inference)
            self.assertIn("anatomy", res.screening_method)

    def test_05_lateral_view_rejected(self):
        """Verify non-frontal projections (LATERAL, LAT, LL, RL) are rejected as UNSUPPORTED_PROJECTION."""
        arr = self._create_sample_array()
        for lat_pos in ["LATERAL", "LAT", "LL", "RL"]:
            res = self.screener.screen(arr, metadata={
                "modality": "DX",
                "body_part_examined": "CHEST",
                "view_position": lat_pos,
            })
            self.assertEqual(res.screening_status, ScreeningStatus.REJECT)
            self.assertEqual(res.error_code, ValidationErrorCode.UNSUPPORTED_PROJECTION)
            self.assertFalse(res.is_suitable_for_inference)
            self.assertIn("projection", res.screening_method)

    def test_06_metadata_consistent_pa_dicom_accepted(self):
        """Verify frontal PA chest DICOM is ACCEPTED as metadata-consistent candidate."""
        arr = self._create_sample_array()
        res = self.screener.screen(arr, metadata={
            "modality": "DX",
            "body_part_examined": "CHEST",
            "view_position": "PA",
        })

        self.assertEqual(res.screening_status, ScreeningStatus.ACCEPT)
        self.assertTrue(res.is_suitable_for_inference)
        self.assertEqual(res.confidence, 1.0)
        self.assertIn("Metadata-consistent candidate", res.screening_reason)

    def test_07_metadata_consistent_ap_dicom_accepted(self):
        """Verify frontal AP chest DICOM is ACCEPTED as metadata-consistent candidate."""
        arr = self._create_sample_array()
        res = self.screener.screen(arr, metadata={
            "modality": "CR",
            "body_part_examined": "THORAX",
            "view_position": "AP",
        })

        self.assertEqual(res.screening_status, ScreeningStatus.ACCEPT)
        self.assertTrue(res.is_suitable_for_inference)
        self.assertIn("Metadata-consistent candidate", res.screening_reason)

    def test_08_raster_image_indeterminate(self):
        """Verify standard raster images without verified DICOM metadata return INDETERMINATE."""
        arr = self._create_sample_array()
        res = self.screener.screen(arr)

        self.assertEqual(res.screening_status, ScreeningStatus.INDETERMINATE)
        self.assertEqual(res.screening_method, "unverified_raster_fallback")
        self.assertIn("INDETERMINATE", res.screening_reason)
        # Verify research / educational warning is included
        self.assertTrue(any("Educational/Research" in w for w in res.warnings))

    def test_09_allow_indeterminate_flag_behavior(self):
        """Verify allow_indeterminate_to_inference flag controls is_suitable_for_inference."""
        arr = self._create_sample_array()

        # Screener with allow_indeterminate = True
        permissive_screener = CXRContentScreening({
            "validation": {
                "security": {"allow_indeterminate_to_inference": True}
            }
        })
        res_perm = permissive_screener.screen(arr)
        self.assertEqual(res_perm.screening_status, ScreeningStatus.INDETERMINATE)
        self.assertTrue(res_perm.is_suitable_for_inference)

        # Screener with allow_indeterminate = False
        strict_screener = CXRContentScreening({
            "validation": {
                "security": {"allow_indeterminate_to_inference": False}
            }
        })
        res_strict = strict_screener.screen(arr)
        self.assertEqual(res_strict.screening_status, ScreeningStatus.INDETERMINATE)
        self.assertFalse(res_strict.is_suitable_for_inference)

    def test_10_decoded_image_result_integration(self):
        """Verify integration when passing a DecodedImageResult object."""
        arr = self._create_sample_array()
        img = Image.fromarray(arr)
        dec_res = DecodedImageResult(
            is_valid=True,
            status=ValidationStatus.VALID,
            image=img,
            array=arr,
            canonical_dimensions=(128, 128),
        )
        res = self.screener.screen(dec_res)
        self.assertEqual(res.screening_status, ScreeningStatus.INDETERMINATE)

    def test_11_dicom_validation_result_integration(self):
        """Verify integration when passing a DICOMValidationResult object."""
        arr = self._create_sample_array()
        img = Image.fromarray(arr)
        dcm_res = DICOMValidationResult(
            is_valid=True,
            status=ValidationStatus.VALID,
            image=img,
            array=arr,
            modality="DX",
            body_part_examined="CHEST",
            view_position="PA",
        )
        res = self.screener.screen(dcm_res)
        self.assertEqual(res.screening_status, ScreeningStatus.ACCEPT)
        self.assertTrue(res.is_suitable_for_inference)

    def test_12_to_dict_serialization(self):
        """Verify to_dict returns clean JSON-serializable output."""
        arr = self._create_sample_array()
        res = self.screener.screen(arr)
        d = res.to_dict()

        self.assertIsInstance(d, dict)
        self.assertEqual(d["screening_status"], "INDETERMINATE")
        self.assertIn("warnings", d)
        self.assertIn("screening_reason", d)

    def test_13_unknown_projection_metadata_returns_indeterminate(self):
        """Verify unrecognized projection metadata (e.g. OBLIQUE, SUPINE) returns INDETERMINATE."""
        arr = self._create_sample_array()
        res = self.screener.screen(arr, metadata={
            "modality": "DX",
            "body_part_examined": "CHEST",
            "view_position": "OBLIQUE",
        })
        self.assertEqual(res.screening_status, ScreeningStatus.INDETERMINATE)
        self.assertTrue(any("Unrecognized radiographic projection" in w for w in res.warnings))

    def test_14_degenerate_image_error_code(self):
        """Verify degenerate flat images return DEGENERATE_IMAGE error code."""
        solid_black = np.zeros((100, 100, 3), dtype=np.uint8)
        res = self.screener.screen(solid_black)
        self.assertEqual(res.screening_status, ScreeningStatus.REJECT)
        self.assertEqual(res.error_code, ValidationErrorCode.DEGENERATE_IMAGE)
        self.assertIn("degenerate image detector", res.screening_reason.lower())

    def test_15_incompatible_modality_and_anatomy_error_codes(self):
        """Verify incompatible modality and anatomy return specific error codes."""
        arr = self._create_sample_array()
        res_mod = self.screener.screen(arr, metadata={"modality": "CT", "body_part_examined": "CHEST"})
        self.assertEqual(res_mod.error_code, ValidationErrorCode.INCOMPATIBLE_MODALITY)

        res_anat = self.screener.screen(arr, metadata={"modality": "DX", "body_part_examined": "BRAIN"})
        self.assertEqual(res_anat.error_code, ValidationErrorCode.INCOMPATIBLE_ANATOMY)

    def test_16_large_radiograph_with_uniform_black_corners_not_falsely_rejected(self):
        """Verify authentic radiographs with dark >=100x100 collimation borders are not flagged DEGENERATE_IMAGE."""
        rng = np.random.default_rng(77)
        arr = np.zeros((600, 600, 3), dtype=np.uint8)
        # Central lung field with rich intensity variation while all corners (>=150x150) are pure black (0)
        lung_patch = rng.integers(20, 230, size=(300, 300), dtype=np.uint8)
        arr[150:450, 150:450, 0] = lung_patch
        arr[150:450, 150:450, 1] = lung_patch
        arr[150:450, 150:450, 2] = lung_patch

        res = self.screener.screen(arr)
        self.assertEqual(res.screening_status, ScreeningStatus.INDETERMINATE)
        self.assertIsNone(res.error_code)

    def test_17_heavily_collimated_radiograph_passes_degenerate_filter(self):
        """Verify pediatric/collimated scans with 75% black margins still pass full-frame strided sampling."""
        rng = np.random.default_rng(101)
        arr = np.zeros((1000, 1000, 3), dtype=np.uint8)
        roi = rng.integers(15, 240, size=(400, 400), dtype=np.uint8)
        arr[300:700, 300:700, :] = roi[:, :, None]

        res = self.screener.screen(arr)
        self.assertEqual(res.screening_status, ScreeningStatus.INDETERMINATE)
        self.assertIsNone(res.error_code)

    def test_18_large_synthetic_quantized_checkerboard_rejected(self):
        """Verify full-frame strided sampling still rejects large 2-intensity synthetic patterns."""
        arr = np.zeros((600, 600, 3), dtype=np.uint8)
        arr[::2, ::2, :] = 220
        arr[1::2, 1::2, :] = 220

        res = self.screener.screen(arr)
        self.assertEqual(res.screening_status, ScreeningStatus.REJECT)
        self.assertEqual(res.error_code, ValidationErrorCode.DEGENERATE_IMAGE)


if __name__ == "__main__":
    unittest.main()

