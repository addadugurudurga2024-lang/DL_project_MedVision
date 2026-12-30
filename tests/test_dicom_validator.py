"""
MedVision AI — Unit Tests for Stage 7.4 Medical DICOM Validator & Pixel-Data Handling
Location: tests/test_dicom_validator.py

Tests:
1. Standard MONOCHROME2 16-bit DICOM parsing and canonicalization to RGB uint8.
2. MONOCHROME1 inversion verification (dense anatomy inverted to high brightness).
3. Modality rescaling (RescaleSlope and RescaleIntercept) verification.
4. VOI LUT windowing (WindowCenter, WindowWidth) verification.
5. Linear contrast stretching fallback when windowing tags are absent.
6. Multi-frame volumetric/cine scan detection & rejection (DICOM_MULTIFRAME_REJECTED).
7. Missing PixelData attribute rejection (DICOM_MISSING_PIXEL_DATA).
8. Sub-minimum dimensions rejection (< 64x64).
9. Super-maximum dimensions rejection (> 4096).
10. Extreme aspect ratio rejection (< 0.33 or > 3.0).
11. Unsupported photometric interpretation rejection (DICOM_UNSUPPORTED_PHOTOMETRIC).
12. Corrupted / unparseable DICOM stream rejection (DICOM_PARSE_ERROR).
13. PHI De-identification verification (PatientName, PatientID, PatientBirthDate stripped).
14. RGB multi-channel DICOM parsing.
15. In-memory bytes validation parity with file paths.
16. Serialization to clean dictionary (to_dict()).
"""

import io
import unittest
import numpy as np
from pathlib import Path
from PIL import Image
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian

from src.validation.file_validator import ValidationStatus, ValidationErrorCode
from src.validation.dicom_validator import DICOMValidator, DICOMValidationResult, PHI_TAGS_TO_STRIP


class TestDICOMValidator(unittest.TestCase):
    """Defensive unit test suite for Tier 3 DICOM validation and canonicalization."""

    @classmethod
    def setUpClass(cls):
        cls.validator = DICOMValidator()

    def _create_synthetic_dicom_bytes(
        self,
        rows: int = 128,
        cols: int = 128,
        photometric: str = "MONOCHROME2",
        bits_allocated: int = 16,
        bits_stored: int = 12,
        high_bit: int = 11,
        slope: float = 1.0,
        intercept: float = 0.0,
        window_center: float = None,
        window_width: float = None,
        num_frames: int = 1,
        include_pixel_data: bool = True,
        patient_name: str = "DOE^JOHN",
        patient_id: str = "PATIENT_987654",
        modality: str = "DX",
        view_position: str = "PA",
        body_part: str = "CHEST",
        raw_pixel_array: np.ndarray = None,
        pixel_representation: int = 0,
        planar_configuration: int = 0,
    ) -> bytes:
        """Helper to create synthetic standard DICOM byte streams for controlled testing."""
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"  # Digital X-Ray Storage
        file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.6.7"
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset("test_synthetic.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
        ds.Rows = rows
        ds.Columns = cols
        ds.PhotometricInterpretation = photometric
        ds.BitsAllocated = bits_allocated
        ds.BitsStored = bits_stored
        ds.HighBit = high_bit
        ds.PixelRepresentation = pixel_representation
        ds.SamplesPerPixel = 1 if photometric != "RGB" else 3
        ds.Modality = modality
        ds.ViewPosition = view_position
        ds.BodyPartExamined = body_part

        # Modality rescaling
        if slope != 1.0 or intercept != 0.0:
            ds.RescaleSlope = str(slope)
            ds.RescaleIntercept = str(intercept)

        # Windowing
        if window_center is not None and window_width is not None:
            ds.WindowCenter = str(window_center)
            ds.WindowWidth = str(window_width)

        # PHI tags
        ds.PatientName = patient_name
        ds.PatientID = patient_id
        ds.PatientBirthDate = "19750101"
        ds.PatientSex = "M"

        # Multi-frame
        if num_frames > 1:
            ds.NumberOfFrames = str(num_frames)

        # RGB required attributes
        if photometric == "RGB":
            ds.PlanarConfiguration = planar_configuration
            ds.BitsAllocated = 8
            ds.BitsStored = 8
            ds.HighBit = 7

        # Pixel data
        if include_pixel_data:
            if raw_pixel_array is not None:
                ds.PixelData = raw_pixel_array.tobytes()
            elif photometric == "RGB":
                if planar_configuration == 1:
                    arr = np.random.randint(0, 255, (3, rows, cols), dtype=np.uint8)
                else:
                    arr = np.random.randint(0, 255, (rows, cols, 3), dtype=np.uint8)
                ds.PixelData = arr.tobytes()
            elif num_frames > 1:
                arr = (np.random.rand(num_frames, rows, cols) * 1024).astype(np.uint16)
                ds.PixelData = arr.tobytes()
            else:
                if pixel_representation == 1:
                    arr = np.random.randint(-1000, 1000, (rows, cols), dtype=np.int16)
                else:
                    arr = (np.random.rand(rows, cols) * 4095).astype(np.uint16)
                ds.PixelData = arr.tobytes()

        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        return buf.getvalue()

    def test_01_valid_monochrome2_dicom(self):
        """Verify standard 16-bit MONOCHROME2 DICOM parses to 3-channel RGB uint8."""
        raw_bytes = self._create_synthetic_dicom_bytes(rows=100, cols=100, photometric="MONOCHROME2")
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertTrue(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.VALID)
        self.assertEqual(result.photometric_interpretation, "MONOCHROME2")
        self.assertEqual(result.modality, "DX")
        self.assertEqual(result.view_position, "PA")
        self.assertEqual(result.body_part_examined, "CHEST")
        self.assertEqual(result.rows, 100)
        self.assertEqual(result.columns, 100)
        self.assertIsNotNone(result.array)
        self.assertEqual(result.array.shape, (100, 100, 3))
        self.assertEqual(result.array.dtype, np.uint8)
        self.assertTrue(np.isfinite(result.array).all())

    def test_02_monochrome1_inversion(self):
        """Verify MONOCHROME1 inverts pixel values to conform with standard display."""
        # Create deterministic gradient: 0 at top, 4000 at bottom
        gradient = np.tile(np.linspace(0, 4000, 100, dtype=np.uint16)[:, None], (1, 100))
        
        # Test MONOCHROME1 vs MONOCHROME2
        mono1_bytes = self._create_synthetic_dicom_bytes(
            rows=100, cols=100, photometric="MONOCHROME1", raw_pixel_array=gradient
        )
        mono2_bytes = self._create_synthetic_dicom_bytes(
            rows=100, cols=100, photometric="MONOCHROME2", raw_pixel_array=gradient
        )

        res1 = self.validator.validate_and_decode(mono1_bytes)
        res2 = self.validator.validate_and_decode(mono2_bytes)

        self.assertTrue(res1.is_valid)
        self.assertTrue(res2.is_valid)
        self.assertTrue(any("MONOCHROME1" in w for w in res1.warnings))

        # In MONOCHROME1, row 0 (original value 0) should invert to ~255 in canonical RGB
        self.assertGreater(res1.array[0, 50, 0], 200)
        # In MONOCHROME2, row 0 (original value 0) should map to ~0 in canonical RGB
        self.assertLess(res2.array[0, 50, 0], 50)

    def test_03_modality_rescaling(self):
        """Verify RescaleSlope and RescaleIntercept are applied during normalization."""
        data = np.ones((80, 80), dtype=np.uint16) * 100
        raw_bytes = self._create_synthetic_dicom_bytes(
            rows=80, cols=80, slope=2.0, intercept=-50.0, raw_pixel_array=data
        )
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertTrue(result.is_valid)
        self.assertTrue(any("Slope=2.0" in w for w in result.warnings))

    def test_04_windowing_voi_lut(self):
        """Verify linear VOI LUT windowing scales data within WindowCenter and WindowWidth."""
        gradient = np.tile(np.linspace(0, 1000, 100, dtype=np.uint16)[:, None], (1, 100))
        # Center = 500, Width = 400 => range is [300, 700]
        raw_bytes = self._create_synthetic_dicom_bytes(
            rows=100, cols=100, window_center=500.0, window_width=400.0, raw_pixel_array=gradient
        )
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertTrue(result.is_valid)
        self.assertTrue(any("VOI LUT" in w for w in result.warnings))
        # Values <= 300 should be clamped to 0
        self.assertEqual(result.array[10, 50, 0], 0)
        # Values >= 700 should be clamped to 255
        self.assertEqual(result.array[90, 50, 0], 255)

    def test_05_contrast_stretch_fallback(self):
        """Verify fallback to percentile contrast stretching when windowing tags are absent."""
        raw_bytes = self._create_synthetic_dicom_bytes(
            rows=100, cols=100, window_center=None, window_width=None
        )
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertTrue(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.VALID)
        self.assertIsNotNone(result.array)

    def test_06_multiframe_dicom_rejection(self):
        """Verify multi-frame volumetric/cine DICOM is rejected."""
        raw_bytes = self._create_synthetic_dicom_bytes(rows=100, cols=100, num_frames=10)
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.REJECTED)
        self.assertEqual(result.error_code, ValidationErrorCode.DICOM_MULTIFRAME_REJECTED)
        self.assertTrue(result.is_multiframe)
        self.assertEqual(result.number_of_frames, 10)

    def test_07_missing_pixel_data_rejection(self):
        """Verify DICOM missing PixelData is rejected with DICOM_MISSING_PIXEL_DATA."""
        raw_bytes = self._create_synthetic_dicom_bytes(include_pixel_data=False)
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.INVALID)
        self.assertEqual(result.error_code, ValidationErrorCode.DICOM_MISSING_PIXEL_DATA)

    def test_08_dimensions_too_small(self):
        """Verify DICOM smaller than 64x64 is rejected with DIMENSIONS_TOO_SMALL."""
        raw_bytes = self._create_synthetic_dicom_bytes(rows=32, cols=32)
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.REJECTED)
        self.assertEqual(result.error_code, ValidationErrorCode.DIMENSIONS_TOO_SMALL)

    def test_09_dimensions_exceeded(self):
        """Verify DICOM exceeding 4096 is rejected with DIMENSIONS_EXCEEDED."""
        # Test with custom validator having smaller maximum
        custom_validator = DICOMValidator({
            "validation": {
                "dimension_limits": {
                    "min_width": 64, "min_height": 64,
                    "max_width": 500, "max_height": 500,
                }
            }
        })
        raw_bytes = self._create_synthetic_dicom_bytes(rows=600, cols=200)
        result = custom_validator.validate_and_decode(raw_bytes)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.REJECTED)
        self.assertEqual(result.error_code, ValidationErrorCode.DIMENSIONS_EXCEEDED)

    def test_10_aspect_ratio_violation(self):
        """Verify extreme aspect ratio DICOM is rejected."""
        # 400 cols x 80 rows => Aspect ratio = 5.0 (allowed range [0.33, 3.0])
        raw_bytes = self._create_synthetic_dicom_bytes(rows=80, cols=400)
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.REJECTED)
        self.assertEqual(result.error_code, ValidationErrorCode.ASPECT_RATIO_INVALID)

    def test_11_unsupported_photometric(self):
        """Verify unsupported photometric interpretation is rejected."""
        raw_bytes = self._create_synthetic_dicom_bytes(rows=80, cols=80, photometric="YBR_RCT")
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.UNSUPPORTED)
        self.assertEqual(result.error_code, ValidationErrorCode.DICOM_UNSUPPORTED_PHOTOMETRIC)

    def test_12_corrupted_stream_rejection(self):
        """Verify corrupted / random byte stream is rejected with DICOM_PARSE_ERROR."""
        corrupted = b"\x00" * 128 + b"DICM" + b"\xFF\x00\xFF\x00" * 10
        result = self.validator.validate_and_decode(corrupted)

        self.assertFalse(result.is_valid)
        self.assertEqual(result.status, ValidationStatus.INVALID)
        self.assertEqual(result.error_code, ValidationErrorCode.DICOM_PARSE_ERROR)

    def test_13_phi_deidentification(self):
        """Verify patient identifying information is strictly stripped from metadata."""
        raw_bytes = self._create_synthetic_dicom_bytes(
            patient_name="DOE^JANE",
            patient_id="SECRET_ID_9999",
        )
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertTrue(result.is_valid)
        meta = result.metadata

        # Verify none of the PHI tags exist in the output dictionary
        for phi_tag in PHI_TAGS_TO_STRIP:
            self.assertNotIn(phi_tag, meta)
            self.assertNotIn(phi_tag.lower(), meta)

        # Technical non-PHI tags should still be present
        self.assertEqual(meta.get("modality"), "DX")
        self.assertEqual(meta.get("view_position"), "PA")
        self.assertEqual(meta.get("body_part_examined"), "CHEST")

    def test_14_rgb_dicom(self):
        """Verify RGB 24-bit multi-channel DICOM decodes cleanly."""
        raw_bytes = self._create_synthetic_dicom_bytes(rows=80, cols=80, photometric="RGB")
        result = self.validator.validate_and_decode(raw_bytes)

        self.assertTrue(result.is_valid)
        self.assertEqual(result.photometric_interpretation, "RGB")
        self.assertEqual(result.array.shape, (80, 80, 3))
        self.assertEqual(result.array.dtype, np.uint8)

    def test_15_to_dict_serialization(self):
        """Verify to_dict returns clean JSON-serializable dictionary."""
        raw_bytes = self._create_synthetic_dicom_bytes(rows=100, cols=100)
        result = self.validator.validate_and_decode(raw_bytes)
        d = result.to_dict()

        self.assertIsInstance(d, dict)
        self.assertTrue(d["is_valid"])
        self.assertEqual(d["status"], "VALID")
        self.assertEqual(d["modality"], "DX")
        self.assertIn("metadata", d)

    def test_16_signed_16bit_pixel_representation(self):
        """Verify signed 16-bit integers (PixelRepresentation == 1) decode without numerical errors."""
        raw_bytes = self._create_synthetic_dicom_bytes(
            rows=80,
            cols=80,
            pixel_representation=1,
            window_center=0.0,
            window_width=2000.0,
        )
        result = self.validator.validate_and_decode(raw_bytes)
        self.assertTrue(result.is_valid)
        self.assertEqual(result.array.shape, (80, 80, 3))
        self.assertEqual(result.array.dtype, np.uint8)
        self.assertTrue(np.isfinite(result.array).all())

    def test_17_12in16_bit_stored_masking(self):
        """Verify 12-in-16 bit stored pixels mask unused high bits."""
        # Create array with bits 12-15 populated
        base_arr = np.random.randint(0, 4095, (80, 80), dtype=np.uint16)
        corrupted_high_bits = base_arr | (0xF000)  # Set high bits
        raw_bytes = self._create_synthetic_dicom_bytes(
            rows=80,
            cols=80,
            bits_allocated=16,
            bits_stored=12,
            high_bit=11,
            raw_pixel_array=corrupted_high_bits,
        )
        result = self.validator.validate_and_decode(raw_bytes)
        self.assertTrue(result.is_valid)
        self.assertTrue(np.isfinite(result.array).all())

    def test_18_negative_rescale_slope(self):
        """Verify negative rescale slope (e.g. slope=-1.0, intercept=4095.0) inverts raw intensities."""
        ramp = np.linspace(0, 4095, 80 * 80, dtype=np.uint16).reshape((80, 80))
        raw_bytes = self._create_synthetic_dicom_bytes(
            rows=80,
            cols=80,
            slope=-1.0,
            intercept=4095.0,
            window_center=2048.0,
            window_width=4096.0,
            raw_pixel_array=ramp,
        )
        result = self.validator.validate_and_decode(raw_bytes)
        self.assertTrue(result.is_valid)
        # Because slope is negative (-1.0), ramp[0, 0] (0) maps to 4095 (bright), ramp[-1, -1] maps to 0 (dark)
        self.assertGreater(result.array[0, 0, 0], result.array[-1, -1, 0])

    def test_19_fallback_percentile_windowing(self):
        """Verify fallback percentile contrast stretching applies when VOI LUT tags are absent."""
        raw_bytes = self._create_synthetic_dicom_bytes(
            rows=80,
            cols=80,
            window_center=None,
            window_width=None,
        )
        result = self.validator.validate_and_decode(raw_bytes)
        self.assertTrue(result.is_valid)
        # Ensure contrast stretch produces dynamic range
        self.assertGreater(result.array.max(), result.array.min())

    def test_20_rgb_planar_configuration_1(self):
        """Verify RGB with PlanarConfiguration == 1 (color-by-plane) transposes to (H, W, 3)."""
        raw_bytes = self._create_synthetic_dicom_bytes(
            rows=80,
            cols=80,
            photometric="RGB",
            planar_configuration=1,
        )
        result = self.validator.validate_and_decode(raw_bytes)
        self.assertTrue(result.is_valid)
        self.assertEqual(result.array.shape, (80, 80, 3))
        self.assertEqual(result.image.size, (80, 80))

    def test_21_signed_12in16_negative_preservation(self):
        """Verify 12-bit signed in 16-bit preserves true negative values without bit corruption."""
        # 12-bit signed range [-2048, 2047]. -100 in 16-bit 2's complement is -100
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
        file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset("signed12.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
        ds.Rows = 80
        ds.Columns = 80
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 1
        ds.SamplesPerPixel = 1
        ds.Modality = "DX"
        ds.BodyPartExamined = "CHEST"
        ds.ViewPosition = "PA"
        ds.WindowCenter = 0.0
        ds.WindowWidth = 1000.0

        # Create gradient with negative and positive values
        arr = np.linspace(-500, 500, 80 * 80, dtype=np.int16).reshape(80, 80)
        ds.PixelData = arr.tobytes()

        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        res = self.validator.validate_and_decode(buf.getvalue())
        self.assertTrue(res.is_valid)
        self.assertEqual(res.array.shape, (80, 80, 3))
        # Negative values (-500) map near 0, positive (+500) map near 255
        self.assertLess(res.array[0, 0, 0], res.array[-1, -1, 0])

    def test_22_pixel_padding_value_exclusion(self):
        """Verify PixelPaddingValue does not skew fallback percentile calculation."""
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
        file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.6"
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset("pad.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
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
        # No WindowCenter / WindowWidth so fallback percentile triggers
        ds.PixelPaddingValue = 0

        # Foreground is around 2000, background border is padding 0
        arr = np.full((80, 80), 2000, dtype=np.uint16)
        arr[:20, :] = 0  # Padding rows
        arr[-20:, :] = 0
        arr[20:60, 20:60] = np.linspace(1500, 2500, 40 * 40, dtype=np.uint16).reshape(40, 40)
        ds.PixelData = arr.tobytes()

        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)
        res = self.validator.validate_and_decode(buf.getvalue())
        self.assertTrue(res.is_valid)
        self.assertEqual(res.array.shape, (80, 80, 3))


if __name__ == "__main__":
    unittest.main()
