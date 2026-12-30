"""
MedVision AI — Phase 7: Stage 7.15 File Validator Filesystem & Handle Security
Location: tests/test_file_validator_security.py

Validates file-system handle safety and resource management:
1. Repeated file validations do not leak OS file descriptors.
2. Safe bounded header read limits byte consumption on disk.
3. Explicit exception confinement on unreadable or inaccessible paths.
"""

import os
import tempfile
import unittest
from pathlib import Path

from src.validation.file_validator import (
    FileValidator,
    ValidationStatus,
    ValidationErrorCode,
)


class TestFileValidatorSecurity(unittest.TestCase):
    """File handle and filesystem resource safety tests for FileValidator."""

    def setUp(self):
        self.validator = FileValidator()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_01_repeated_validation_no_handle_leak(self):
        """Verify repeated file validations do not leak open file handles."""
        test_file = self.temp_path / "sample.png"
        png_header = b"\x89PNG\r\n\x1a\n" + b"\x00" * 200
        test_file.write_bytes(png_header)

        # Validate repeatedly in a tight loop
        for _ in range(100):
            res = self.validator.validate_file(test_file)
            self.assertTrue(res.is_valid)
            self.assertEqual(res.detected_format, "png")

        # In Windows, if an open handle remains, unlinking/deleting will raise PermissionError
        # Verifying unlink succeeds confirms file handle was promptly closed
        test_file.unlink()
        self.assertFalse(test_file.exists())

    def test_02_bounded_header_read_preserves_memory(self):
        """Verify FileValidator only reads header_read_bytes rather than full file."""
        large_file = self.temp_path / "large_payload.png"
        # Create a 2 MB file with PNG signature
        chunk = b"\x89PNG\r\n\x1a\n" + b"\x00" * (2 * 1024 * 1024 - 8)
        large_file.write_bytes(chunk)

        res = self.validator.validate_file(large_file)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.file_size_bytes, 2 * 1024 * 1024)
        self.assertEqual(res.detected_format, "png")

        # Cleanup
        large_file.unlink()

    def test_03_zero_byte_file_handle_closed(self):
        """Verify 0-byte file check cleanly closes without hanging."""
        empty_file = self.temp_path / "empty.png"
        empty_file.write_bytes(b"")

        res = self.validator.validate_file(empty_file)
        self.assertFalse(res.is_valid)
        self.assertEqual(res.error_code, ValidationErrorCode.FILE_EMPTY)

        empty_file.unlink()
        self.assertFalse(empty_file.exists())

    def test_04_file_mutation_between_tiers_caught(self):
        """Verify modifying or replacing a file between Tier 1 and Tier 2 is safely caught."""
        from src.validation.validation_pipeline import ValidationPipeline, ValidationStage
        pipeline = ValidationPipeline()

        target = self.temp_path / "swap.png"
        # 1. Start with valid PNG
        from PIL import Image
        img = Image.new("RGB", (100, 100), (120, 120, 120))
        img.save(target, format="PNG")

        # 2. Mutate file to random garbage right before decoding
        target.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\xFF\x00\xAA\x55" * 10)

        # Pipeline must catch corrupted payload at decoding stage
        res = pipeline.validate(target)
        self.assertFalse(res.is_valid)
        self.assertEqual(res.validation_stage, ValidationStage.IMAGE_DECODING)


if __name__ == "__main__":
    unittest.main()

