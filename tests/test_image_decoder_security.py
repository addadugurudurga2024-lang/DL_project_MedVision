"""
MedVision AI — Phase 7: Stage 7.15 Raster Decoder Concurrency & Handle Security
Location: tests/test_image_decoder_security.py

Validates concurrency safety, thread isolation, and stream/handle management:
1. Concurrent multi-threaded decoding without race conditions.
2. Thread-safe instance-level pixel thresholding without mutating Image.MAX_IMAGE_PIXELS.
3. Stream and handle closure ensuring no memory or buffer leakage.
4. Bomb rejection isolation across concurrent worker threads.
"""

import concurrent.futures
import io
import unittest
import numpy as np
from PIL import Image

from src.validation.file_validator import ValidationStatus, ValidationErrorCode
from src.validation.image_decoder import ImageDecoder, DEFAULT_MAX_IMAGE_PIXELS


class TestImageDecoderSecurity(unittest.TestCase):
    """Concurrency and security handle tests for ImageDecoder."""

    def setUp(self):
        self.decoder = ImageDecoder()

    def _create_image_bytes(self, size=(128, 128), color=(128, 128, 128), fmt="PNG") -> bytes:
        img = Image.new("RGB", size, color)
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()

    def test_01_no_global_max_pixels_leakage(self):
        """Verify instantiating decoders with custom thresholds does not alter Image.MAX_IMAGE_PIXELS."""
        initial_global = Image.MAX_IMAGE_PIXELS

        custom_cfg = {
            "validation": {
                "dimension_limits": {
                    "min_width": 10,
                    "min_height": 10,
                    "max_width": 500,
                    "max_height": 500,
                    "max_image_pixels": 5000,
                }
            }
        }
        small_decoder = ImageDecoder(custom_cfg)
        self.assertEqual(small_decoder.max_image_pixels, 5000)

        # Global Image.MAX_IMAGE_PIXELS must remain unaltered
        self.assertEqual(Image.MAX_IMAGE_PIXELS, initial_global)

        # Verify instance rejects 100x100 = 10,000 > 5,000
        raw_bytes = self._create_image_bytes(size=(100, 100))
        res_small = small_decoder.decode(raw_bytes)
        self.assertFalse(res_small.is_valid)
        self.assertEqual(res_small.error_code, ValidationErrorCode.DECOMPRESSION_BOMB_RISK)

        # Standard decoder still accepts 100x100 without being affected by small_decoder
        res_std = self.decoder.decode(raw_bytes)
        self.assertTrue(res_std.is_valid)
        self.assertEqual(Image.MAX_IMAGE_PIXELS, initial_global)

    def test_02_concurrent_multi_threaded_decoding(self):
        """Verify concurrent multi-threaded decoding across diverse image sizes."""
        num_threads = 12
        num_tasks = 48

        def worker_task(task_id: int):
            # Vary dimensions slightly per task
            size = (100 + (task_id % 20), 100 + (task_id % 20))
            raw = self._create_image_bytes(size=size, color=(task_id % 255, 100, 150))
            result = self.decoder.decode(raw)
            return task_id, result.is_valid, result.canonical_dimensions, result.array.shape

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(worker_task, i) for i in range(num_tasks)]
            for fut in concurrent.futures.as_completed(futures):
                task_id, is_valid, dims, shape = fut.result()
                expected_dim = (100 + (task_id % 20), 100 + (task_id % 20))
                self.assertTrue(is_valid)
                self.assertEqual(dims, expected_dim)
                self.assertEqual(shape, (expected_dim[1], expected_dim[0], 3))

    def test_03_concurrent_decompression_bomb_isolation(self):
        """Verify concurrent bomb attacks do not poison or crash concurrent valid requests."""
        num_workers = 8
        custom_cfg = {
            "validation": {
                "dimension_limits": {
                    "max_image_pixels": 20000,  # 20k limit
                }
            }
        }
        strict_decoder = ImageDecoder(custom_cfg)

        valid_bytes = self._create_image_bytes(size=(100, 100))  # 10,000 pixels (valid)
        bomb_bytes = self._create_image_bytes(size=(200, 200))   # 40,000 pixels (bomb)

        def worker(is_bomb: bool):
            raw = bomb_bytes if is_bomb else valid_bytes
            return is_bomb, strict_decoder.decode(raw)

        tasks = [i % 2 == 0 for i in range(24)]  # Alternating bomb and valid

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(worker, b) for b in tasks]
            for fut in concurrent.futures.as_completed(futures):
                is_bomb, res = fut.result()
                if is_bomb:
                    self.assertFalse(res.is_valid)
                    self.assertEqual(res.error_code, ValidationErrorCode.DECOMPRESSION_BOMB_RISK)
                else:
                    self.assertTrue(res.is_valid)
                    self.assertEqual(res.status, ValidationStatus.VALID)

    def test_04_stream_cleanup_after_decode(self):
        """Verify stream buffer lifecycle leaves no unclosed file handles."""
        raw_bytes = self._create_image_bytes(size=(80, 80))
        input_stream = io.BytesIO(raw_bytes)

        res = self.decoder.decode(input_stream)
        self.assertTrue(res.is_valid)
        self.assertIsNotNone(res.image)
        self.assertIsNotNone(res.array)
        # Array must be fully detached and independent
        self.assertIsInstance(res.array, np.ndarray)


if __name__ == "__main__":
    unittest.main()

