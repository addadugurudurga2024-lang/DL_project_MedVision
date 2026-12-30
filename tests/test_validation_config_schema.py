"""
MedVision AI — Phase 7: Stage 7.17 Configuration Schema & Numerical Bounds Test Suite
Location: tests/test_validation_config_schema.py

Tests:
1. Valid default configuration loading and schema conformance.
2. Missing configuration file handling.
3. Unknown keys rejected (extra='forbid').
4. Wrong data types rejected (strings for integers).
5. Booleans passed as numbers rejected (StrictInt/StrictFloat).
6. Negative values and zero values rejected where prohibited.
7. Extremely large values exceeding safety ceiling rejected.
8. NaN and Infinity rejected.
9. Contradictory minimum and maximum bounds rejected.
10. Malformed YAML handling.
11. Security-critical runtime immutability (frozen=True).
"""

import math
import tempfile
import unittest
from pathlib import Path
from pydantic import ValidationError

from src.validation.config_schema import (
    ValidationConfig,
    FileLimitsConfig,
    DimensionLimitsConfig,
    ContentScreeningConfig,
    SecurityConfig,
    validate_and_load_config,
)


class TestValidationConfigSchema(unittest.TestCase):
    """Unit tests for Stage 7.17 typed configuration schema and bounds enforcement."""

    def test_01_valid_default_configuration(self):
        """Verify default configuration loads cleanly and satisfies all bounds."""
        cfg = validate_and_load_config()
        self.assertIsInstance(cfg, ValidationConfig)
        self.assertEqual(cfg.version, "1.0.0")
        self.assertEqual(cfg.file_limits.max_raster_size_bytes, 31457280)
        self.assertEqual(cfg.file_limits.max_dicom_size_bytes, 52428800)
        self.assertEqual(cfg.dimension_limits.min_width, 64)
        self.assertEqual(cfg.dimension_limits.max_width, 4096)
        self.assertEqual(cfg.dimension_limits.max_image_pixels, 17000000)
        self.assertIn("png", cfg.formats)
        self.assertIn("jpeg", cfg.formats)
        self.assertIn("dicom", cfg.formats)

    def test_02_missing_configuration_file_raises_error(self):
        """Verify missing non-existent file path raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            validate_and_load_config("non_existent_config_file_xyz123.yaml")

    def test_03_unknown_keys_rejected(self):
        """Verify passing unknown/unexpected keys raises ValidationError (extra='forbid')."""
        with self.assertRaises(ValidationError):
            validate_and_load_config({"unrecognized_root_key": "malicious_value"})

        with self.assertRaises(ValidationError):
            validate_and_load_config({"file_limits": {"unknown_limit": 12345}})

    def test_04_wrong_data_types_rejected(self):
        """Verify supplying wrong data types (e.g. string for byte size) raises ValidationError."""
        with self.assertRaises(ValidationError):
            validate_and_load_config({"file_limits": {"max_raster_size_bytes": "30MB_NOT_AN_INT"}})

    def test_05_booleans_passed_as_numbers_rejected(self):
        """Verify boolean values passed as integer thresholds are rejected by StrictInt."""
        with self.assertRaises(ValidationError):
            validate_and_load_config({"file_limits": {"min_file_size_bytes": True}})

        with self.assertRaises(ValidationError):
            validate_and_load_config({"dimension_limits": {"min_width": False}})

    def test_06_negative_values_rejected(self):
        """Verify negative values for sizes or dimensions are rejected."""
        with self.assertRaises(ValidationError):
            validate_and_load_config({"file_limits": {"max_raster_size_bytes": -100}})

        with self.assertRaises(ValidationError):
            validate_and_load_config({"dimension_limits": {"min_width": -64}})

    def test_07_zero_where_prohibited_rejected(self):
        """Verify zero value for min_file_size_bytes (which would disable empty check) is rejected."""
        with self.assertRaises(ValidationError):
            validate_and_load_config({"file_limits": {"min_file_size_bytes": 0}})

    def test_08_excessive_limits_rejected(self):
        """Verify values exceeding safety upper bounds (e.g. 50,000x50,000 resolution) are rejected."""
        with self.assertRaises(ValidationError):
            validate_and_load_config({"dimension_limits": {"max_width": 50000}})

        with self.assertRaises(ValidationError):
            validate_and_load_config({"dimension_limits": {"max_image_pixels": 100_000_000}})

    def test_09_nan_and_infinity_rejected(self):
        """Verify NaN and Infinity values in float thresholds are rejected."""
        with self.assertRaises(ValidationError):
            validate_and_load_config({"dimension_limits": {"min_aspect_ratio": float("nan")}})

        with self.assertRaises(ValidationError):
            validate_and_load_config({"dimension_limits": {"max_aspect_ratio": float("inf")}})

        with self.assertRaises(ValidationError):
            validate_and_load_config({"content_screening": {"min_intensity_std": float("nan")}})

    def test_10_contradictory_bounds_rejected(self):
        """Verify contradictory relationships (min >= max) are caught by relational validators."""
        # min_width > max_width
        with self.assertRaises(ValidationError):
            validate_and_load_config({"dimension_limits": {"min_width": 500, "max_width": 100}})

        # min_file_size >= max_raster_size
        with self.assertRaises(ValidationError):
            validate_and_load_config({
                "file_limits": {
                    "min_file_size_bytes": 5000,
                    "max_raster_size_bytes": 2000,
                }
            })

        # min_aspect_ratio > max_aspect_ratio
        with self.assertRaises(ValidationError):
            validate_and_load_config({
                "dimension_limits": {
                    "min_aspect_ratio": 2.5,
                    "max_aspect_ratio": 1.5,
                }
            })

    def test_11_malformed_yaml_handling(self):
        """Verify malformed YAML text produces a clear ValueError."""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("validation:\n  unclosed_mapping: [1, 2, \n")
            tmp_path = Path(f.name)

        try:
            with self.assertRaises(ValueError):
                validate_and_load_config(tmp_path)
        finally:
            tmp_path.unlink()

    def test_12_runtime_immutability(self):
        """Verify loaded configuration cannot be modified at runtime (frozen=True)."""
        cfg = validate_and_load_config()
        with self.assertRaises(ValidationError):
            cfg.dimension_limits.max_image_pixels = 1000  # Attempted mutation must fail


if __name__ == "__main__":
    unittest.main()

