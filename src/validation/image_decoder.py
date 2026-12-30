"""
MedVision AI — Phase 7: Stage 7.3 Raster Image Decoding & Canonicalization Engine
Location: src/validation/image_decoder.py

Provides secure, defensive decoding and canonicalization for supported raster images (PNG, JPEG).
Responsibilities:
1. Decode images using PIL (Pillow) with decompression bomb protection.
2. Verify bitstream integrity and reject truncated or corrupt payloads.
3. Validate spatial dimensions (min/max bounds and aspect ratio boundaries).
4. Inspect color mode (Grayscale, RGB, RGBA, Palette, CMYK, Bilevel).
5. Deterministically canonicalize to 3-channel 8-bit unsigned integer (uint8) RGB.
6. Verify numerical finiteness (no NaN, no Inf) and pixel value bounds [0, 255].
7. Maintain strict separation between canonicalization (unnormalized [0, 255] RGB)
   and model preprocessing (Phase 2 dataset-specific mean/std normalization).
"""

import io
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
from PIL import Image, ImageFile

from src.validation.file_validator import (
    ValidationStatus,
    ValidationErrorCode,
    FileValidationResult,
    load_validation_config,
)

# Enforce strict parsing by default: do not silently ignore truncated image buffers
ImageFile.LOAD_TRUNCATED_IMAGES = False

# Fixed process-wide Pillow decompression safety limit without per-request thread mutation
DEFAULT_MAX_IMAGE_PIXELS = 17_000_000
Image.MAX_IMAGE_PIXELS = DEFAULT_MAX_IMAGE_PIXELS


@dataclass
class DecodedImageResult:
    """Structured result returned by Tier 2 Raster Image Decoding & Canonicalization."""
    is_valid: bool
    status: ValidationStatus
    image: Optional[Image.Image] = None               # Canonical PIL Image (RGB uint8)
    array: Optional[np.ndarray] = None                # Canonical NumPy ndarray (H, W, 3) uint8
    original_format: Optional[str] = None             # e.g. 'PNG', 'JPEG'
    original_mode: Optional[str] = None               # e.g. 'L', 'RGB', 'RGBA', 'P'
    original_dimensions: Optional[Tuple[int, int]] = None  # (width, height)
    canonical_mode: str = "RGB"
    canonical_dimensions: Optional[Tuple[int, int]] = None # (width, height)
    error_code: Optional[ValidationErrorCode] = None
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to clean JSON-serializable dictionary."""
        return {
            "is_valid": self.is_valid,
            "status": self.status.value,
            "original_format": self.original_format,
            "original_mode": self.original_mode,
            "original_dimensions": self.original_dimensions,
            "canonical_mode": self.canonical_mode,
            "canonical_dimensions": self.canonical_dimensions,
            "error_code": self.error_code.value if self.error_code else None,
            "error_message": self.error_message,
            "warnings": list(self.warnings),
            "metadata": self.metadata,
        }


class ImageDecoder:
    """
    Tier 2: Defensive raster image decoder and canonicalization engine.
    Converts arbitrary supported raster inputs into canonical 3-channel uint8 RGB arrays.
    """

    def __init__(self, config_or_path: Optional[Union[Dict[str, Any], str, Path]] = None):
        """Initialize ImageDecoder with configurable dimensional and memory bounds."""
        if config_or_path is None or isinstance(config_or_path, (str, Path)):
            self.config = load_validation_config(config_or_path)
        else:
            self.config = config_or_path

        val_cfg = self.config.get("validation", self.config)
        dim_cfg = val_cfg.get("dimension_limits", {})

        self.min_width = int(dim_cfg.get("min_width", 64))
        self.min_height = int(dim_cfg.get("min_height", 64))
        self.max_width = int(dim_cfg.get("max_width", 4096))
        self.max_height = int(dim_cfg.get("max_height", 4096))
        self.min_aspect_ratio = float(dim_cfg.get("min_aspect_ratio", 0.33))
        self.max_aspect_ratio = float(dim_cfg.get("max_aspect_ratio", 3.0))
        self.max_image_pixels = int(dim_cfg.get("max_image_pixels", 17000000))
        self.target_canonical_mode = str(dim_cfg.get("target_canonical_mode", "RGB"))

        # Process-wide static safety limit is set at module level (DEFAULT_MAX_IMAGE_PIXELS).
        # We enforce instance-level max_image_pixels explicitly in decode() to avoid
        # mutating global Image.MAX_IMAGE_PIXELS across concurrent instances/threads.

    def decode(
        self,
        input_source: Union[str, Path, bytes, io.BytesIO],
        file_result: Optional[FileValidationResult] = None,
    ) -> DecodedImageResult:
        """
        Safely decode raster image, validate dimensions and bitstream, and convert to canonical RGB.

        Args:
            input_source: File path, raw bytes, or BytesIO buffer.
            file_result: Optional Tier 1 FileValidationResult from pre-screening.

        Returns:
            DecodedImageResult with canonical PIL Image and NumPy ndarray.
        """
        warn_list: List[str] = []
        if file_result and file_result.warnings:
            warn_list.extend(file_result.warnings)

        # 1. Resolve raw byte buffer
        byte_data: bytes
        if isinstance(input_source, (str, Path)):
            path_obj = Path(input_source)
            if not path_obj.exists():
                return DecodedImageResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    error_code=ValidationErrorCode.FILE_NOT_FOUND,
                    error_message=f"Image source not found: {path_obj.name}",
                    warnings=warn_list,
                )
            try:
                byte_data = path_obj.read_bytes()
            except Exception as e:
                return DecodedImageResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    error_code=ValidationErrorCode.FILE_READ_ERROR,
                    error_message=f"Failed to read image source file: {str(e)}",
                    warnings=warn_list,
                )
        elif isinstance(input_source, bytes):
            byte_data = input_source
        elif isinstance(input_source, io.BytesIO):
            byte_data = input_source.getvalue()
        else:
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                error_code=ValidationErrorCode.IMAGE_DECODE_ERROR,
                error_message=f"Unsupported input source type: {type(input_source).__name__}",
                warnings=warn_list,
            )

        if len(byte_data) == 0:
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                error_code=ValidationErrorCode.FILE_EMPTY,
                error_message="Image payload is 0 bytes.",
                warnings=warn_list,
            )

        # 2. Open and verify stream with Pillow
        stream = io.BytesIO(byte_data)
        try:
            try:
                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter("always")
                    initial_img = Image.open(stream)
                    orig_format = initial_img.format
                    orig_mode = initial_img.mode
                    orig_size = initial_img.size  # (width, height)

                    # Check for DecompressionBomb warnings caught by Pillow
                    for w in caught_warnings:
                        if issubclass(w.category, Image.DecompressionBombWarning):
                            return DecodedImageResult(
                                is_valid=False,
                                status=ValidationStatus.REJECTED,
                                original_format=orig_format,
                                original_mode=orig_mode,
                                original_dimensions=orig_size,
                                error_code=ValidationErrorCode.DECOMPRESSION_BOMB_RISK,
                                error_message=f"Decompression bomb risk: {w.message}",
                                warnings=warn_list,
                            )

                    # Explicit pixel count check against instance threshold (thread-safe without global mutation)
                    pixel_count = orig_size[0] * orig_size[1]
                    if pixel_count > self.max_image_pixels:
                        return DecodedImageResult(
                            is_valid=False,
                            status=ValidationStatus.REJECTED,
                            original_format=orig_format,
                            original_mode=orig_mode,
                            original_dimensions=orig_size,
                            error_code=ValidationErrorCode.DECOMPRESSION_BOMB_RISK,
                            error_message=(
                                f"Image pixel count ({pixel_count:,}) exceeds safety threshold "
                                f"({self.max_image_pixels:,} pixels)."
                            ),
                            warnings=warn_list,
                        )

                    # Structural header verification
                    initial_img.verify()

            except Image.DecompressionBombError as e:
                return DecodedImageResult(
                    is_valid=False,
                    status=ValidationStatus.REJECTED,
                    error_code=ValidationErrorCode.DECOMPRESSION_BOMB_RISK,
                    error_message=f"Pillow DecompressionBombError: {str(e)}",
                    warnings=warn_list,
                )
            except (Image.UnidentifiedImageError, ValueError) as e:
                return DecodedImageResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    error_code=ValidationErrorCode.IMAGE_DECODE_ERROR,
                    error_message=f"Pillow unable to identify image stream: {str(e)}",
                    warnings=warn_list,
                )
            except (IOError, OSError, SyntaxError) as e:
                err_msg = str(e)
                is_trunc = "truncated" in err_msg.lower() or "premature end" in err_msg.lower()
                code = ValidationErrorCode.IMAGE_TRUNCATED if is_trunc else ValidationErrorCode.IMAGE_DECODE_ERROR
                return DecodedImageResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    error_code=code,
                    error_message=f"Image verification failed: {err_msg}",
                    warnings=warn_list,
                )

            # 3. Full Bitstream Decode (re-opening from fresh stream after verify() as mandated by PIL)
            decode_stream = io.BytesIO(byte_data)
            try:
                raw_pil_img = Image.open(decode_stream)
                raw_pil_img.load()  # Force complete decompression of all compressed scanlines
                pil_img = raw_pil_img.copy()
                raw_pil_img.close()
            except (IOError, OSError, SyntaxError) as e:
                err_msg = str(e)
                is_trunc = "truncated" in err_msg.lower() or "premature end" in err_msg.lower()
                code = ValidationErrorCode.IMAGE_TRUNCATED if is_trunc else ValidationErrorCode.IMAGE_DECODE_ERROR
                return DecodedImageResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    original_format=orig_format,
                    original_mode=orig_mode,
                    original_dimensions=orig_size,
                    error_code=code,
                    error_message=f"Failed during full image bitstream decompression: {err_msg}",
                    warnings=warn_list,
                )
            except Exception as e:
                return DecodedImageResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    original_format=orig_format,
                    original_mode=orig_mode,
                    original_dimensions=orig_size,
                    error_code=ValidationErrorCode.IMAGE_DECODE_ERROR,
                    error_message=f"Unexpected error during decompression: {str(e)}",
                    warnings=warn_list,
                )
            finally:
                decode_stream.close()
        finally:
            stream.close()

        width, height = pil_img.size

        # 4. Dimensional and Aspect Ratio Boundaries
        if width < self.min_width or height < self.min_height:
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                original_format=orig_format,
                original_mode=orig_mode,
                original_dimensions=(width, height),
                error_code=ValidationErrorCode.DIMENSIONS_TOO_SMALL,
                error_message=(
                    f"Image dimensions ({width}x{height}) are smaller than minimum permitted "
                    f"({self.min_width}x{self.min_height})."
                ),
                warnings=warn_list,
            )

        if width > self.max_width or height > self.max_height:
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                original_format=orig_format,
                original_mode=orig_mode,
                original_dimensions=(width, height),
                error_code=ValidationErrorCode.DIMENSIONS_EXCEEDED,
                error_message=(
                    f"Image dimensions ({width}x{height}) exceed maximum permitted "
                    f"({self.max_width}x{self.max_height})."
                ),
                warnings=warn_list,
            )

        aspect_ratio = width / float(height)
        if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                original_format=orig_format,
                original_mode=orig_mode,
                original_dimensions=(width, height),
                error_code=ValidationErrorCode.ASPECT_RATIO_INVALID,
                error_message=(
                    f"Aspect ratio {aspect_ratio:.3f} is outside acceptable range "
                    f"[{self.min_aspect_ratio:.2f}, {self.max_aspect_ratio:.2f}]."
                ),
                warnings=warn_list,
            )

        # 5. Canonicalization to 3-Channel uint8 RGB
        canonical_img: Image.Image
        current_mode = pil_img.mode

        if current_mode == "RGB":
            canonical_img = pil_img
        elif current_mode == "L":
            # Grayscale -> 3-channel RGB deterministic replication
            canonical_img = pil_img.convert("RGB")
        elif current_mode == "1":
            # Bilevel 1-bit -> L -> RGB
            warn_list.append("1-bit bilevel image converted to 8-bit RGB.")
            canonical_img = pil_img.convert("RGB")
        elif current_mode == "RGBA":
            # Alpha composite over black background (standard background for medical radiography)
            warn_list.append("Image possessed an alpha channel (RGBA); alpha-composited onto black background to canonical RGB.")
            bg = Image.new("RGB", pil_img.size, (0, 0, 0))
            alpha_mask = pil_img.split()[3]
            bg.paste(pil_img, mask=alpha_mask)
            canonical_img = bg
        elif current_mode == "LA":
            # Grayscale with alpha
            warn_list.append("Grayscale image with alpha (LA); alpha-composited onto black background to canonical RGB.")
            rgba_temp = pil_img.convert("RGBA")
            bg = Image.new("RGB", pil_img.size, (0, 0, 0))
            alpha_mask = rgba_temp.split()[3]
            bg.paste(rgba_temp, mask=alpha_mask)
            canonical_img = bg
        elif current_mode == "P":
            # Palette-based
            warn_list.append("Palette-based image (P) converted to RGB.")
            if "transparency" in pil_img.info:
                rgba_temp = pil_img.convert("RGBA")
                bg = Image.new("RGB", pil_img.size, (0, 0, 0))
                bg.paste(rgba_temp, mask=rgba_temp.split()[3])
                canonical_img = bg
            else:
                canonical_img = pil_img.convert("RGB")
        elif current_mode == "CMYK":
            warn_list.append("CMYK color mode converted to RGB.")
            canonical_img = pil_img.convert("RGB")
        elif current_mode in ("I", "F"):
            # 32-bit int or float raster
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.UNSUPPORTED,
                original_format=orig_format,
                original_mode=current_mode,
                original_dimensions=(width, height),
                error_code=ValidationErrorCode.UNSUPPORTED_IMAGE_MODE,
                error_message=f"Raster bit depth/mode '{current_mode}' is unsupported for direct raster decoding.",
                warnings=warn_list,
            )
        else:
            try:
                canonical_img = pil_img.convert("RGB")
                warn_list.append(f"Image mode '{current_mode}' converted to canonical RGB.")
            except Exception as e:
                return DecodedImageResult(
                    is_valid=False,
                    status=ValidationStatus.UNSUPPORTED,
                    original_format=orig_format,
                    original_mode=current_mode,
                    original_dimensions=(width, height),
                    error_code=ValidationErrorCode.UNSUPPORTED_IMAGE_MODE,
                    error_message=f"Cannot safely convert mode '{current_mode}' to RGB: {str(e)}",
                    warnings=warn_list,
                )

        # 6. Numerical Integrity Check (NumPy Conversion)
        arr = np.asarray(canonical_img)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                original_format=orig_format,
                original_mode=orig_mode,
                original_dimensions=(width, height),
                error_code=ValidationErrorCode.NUMERICAL_INTEGRITY_ERROR,
                error_message=f"Canonical array has invalid shape: {arr.shape}, expected (H, W, 3).",
                warnings=warn_list,
            )

        if arr.dtype != np.uint8:
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                original_format=orig_format,
                original_mode=orig_mode,
                original_dimensions=(width, height),
                error_code=ValidationErrorCode.NUMERICAL_INTEGRITY_ERROR,
                error_message=f"Canonical array has invalid dtype: {arr.dtype}, expected uint8.",
                warnings=warn_list,
            )

        if not np.isfinite(arr).all():
            return DecodedImageResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                original_format=orig_format,
                original_mode=orig_mode,
                original_dimensions=(width, height),
                error_code=ValidationErrorCode.NUMERICAL_INTEGRITY_ERROR,
                error_message="Canonical array contains non-finite values (NaN or Inf).",
                warnings=warn_list,
            )

        min_val, max_val = int(arr.min()), int(arr.max())
        mean_val = float(arr.mean())
        std_val = float(arr.std())

        metadata = {
            "source_format": orig_format,
            "source_mode": orig_mode,
            "source_dimensions": {"width": width, "height": height},
            "canonical_dimensions": {"width": canonical_img.width, "height": canonical_img.height},
            "canonical_mode": "RGB",
            "aspect_ratio": round(aspect_ratio, 4),
            "pixel_statistics": {
                "min": min_val,
                "max": max_val,
                "mean": round(mean_val, 2),
                "std": round(std_val, 2),
            },
            "memory_bytes": arr.nbytes,
        }

        return DecodedImageResult(
            is_valid=True,
            status=ValidationStatus.VALID,
            image=canonical_img,
            array=arr,
            original_format=orig_format,
            original_mode=orig_mode,
            original_dimensions=(width, height),
            canonical_mode="RGB",
            canonical_dimensions=(canonical_img.width, canonical_img.height),
            warnings=warn_list,
            metadata=metadata,
        )
