"""
MedVision AI — Phase 7: Stage 7.4, 7.12 & 7.13 Medical DICOM Validation, Processing & Sanitization
Location: src/validation/dicom_validator.py

Provides clinical-grade DICOM validation, metadata parsing, selected metadata sanitization,
and 8-step pixel canonicalization.

8-Step DICOM Pixel Transformation Sequence:
1. Dataset Parsing: Parse binary stream using pydicom.dcmread.
2. Transfer Syntax Verification: Verify syntax UID and decompressor support.
3. Pixel Decompression: Extract raw multi-dimensional matrix via ds.pixel_array.
4. Bit Depth & Representation: Handle signed vs. unsigned integer representation (PixelRepresentation)
   and apply bit masking for stored bit depths (BitsStored < BitsAllocated).
5. Modality Rescaling: Map raw stored values to optical density / Hounsfield units
   via RescaleSlope and RescaleIntercept (handling negative slopes).
6. VOI LUT Windowing: Apply standard linear windowing (WindowCenter, WindowWidth)
   with fallback to robust percentile contrast stretching (0.5% to 99.5%).
7. Photometric Interpretation:
   - MONOCHROME2: Standard display (minimum dark, maximum bright).
   - MONOCHROME1: Inverted display; inverts normalized grayscale (255 - normalized).
   - RGB: Handles PlanarConfiguration 0 (color-by-pixel) and 1 (color-by-plane).
8. Canonical RGB Conversion: Produce canonical 3-channel (H, W, 3) uint8 NumPy array
   and PIL Image without premature dataset-specific normalization.

Selected DICOM Metadata Sanitization:
MedVision AI sanitizes selected standard patient identification tags and strips all private vendor tags.
DISCLAIMER: MedVision AI does NOT guarantee complete HIPAA Safe Harbor de-identification and CANNOT
detect or remove patient text burned into pixel matrix data (which requires clinical OCR).
"""

import io
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.multival import MultiValue

from src.validation.file_validator import (
    ValidationStatus,
    ValidationErrorCode,
    FileValidationResult,
    load_validation_config,
)

# Standard PHI tags stripped during selected DICOM metadata sanitization
PHI_TAGS_TO_STRIP = {
    # Standard Patient Identification
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientSex",
    "PatientAge",
    "PatientWeight",
    "PatientSize",
    "PatientAddress",
    "PatientMotherBirthName",
    "OtherPatientIDs",
    "OtherPatientIDsSequence",
    "OtherPatientNames",
    "EthnicGroup",
    "PatientComments",
    "MedicalRecordLocator",
    "MilitaryRank",
    # Institution & Physician Information
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "PhysiciansOfRecord",
    "NameOfPhysiciansReadingStudy",
    "OperatorsName",
    "DeviceSerialNumber",
    # Study, Series & Instance Identifiers
    "AccessionNumber",
    "StudyID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "ReferencedSOPInstanceUID",
    "StudyDescription",
    "SeriesDescription",
    "ProtocolName",
    "ImageComments",
    "StationName",
    # Dates & Timestamps
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
}


def sanitize_dataset_recursively(ds: Dataset) -> None:
    """
    Recursively sanitize DICOM Dataset in place:
    1. Removes all private elements (tag.group % 2 != 0).
    2. Removes curves (0x5000-0x50FF) and overlays (0x6000-0x60FF).
    3. Removes standard PHI tags in PHI_TAGS_TO_STRIP.
    4. Recursively traverses nested sequences (VR == 'SQ').
    """
    tags_to_delete = []
    for elem in ds:
        # 1. Private tags (odd group numbers)
        if elem.tag.group % 2 != 0:
            tags_to_delete.append(elem.tag)
            continue
        # 2. Curves and overlays
        if (elem.tag.group & 0xFF00) in (0x5000, 0x6000):
            tags_to_delete.append(elem.tag)
            continue
        # 3. Known PHI tags
        if elem.keyword in PHI_TAGS_TO_STRIP:
            tags_to_delete.append(elem.tag)
            continue
        # 4. Recursive sequence handling
        if elem.VR == "SQ" and elem.value:
            for item in elem.value:
                if isinstance(item, Dataset):
                    sanitize_dataset_recursively(item)

    for tag in tags_to_delete:
        del ds[tag]


@dataclass
class DICOMValidationResult:
    """Structured result returned by Tier 3 DICOM Validation & Canonicalization."""
    is_valid: bool
    status: ValidationStatus
    image: Optional[Image.Image] = None               # Canonical PIL Image (RGB uint8)
    array: Optional[np.ndarray] = None                # Canonical NumPy ndarray (H, W, 3) uint8
    photometric_interpretation: Optional[str] = None # e.g. 'MONOCHROME2', 'MONOCHROME1', 'RGB'
    transfer_syntax_uid: Optional[str] = None
    modality: Optional[str] = None                    # e.g. 'CR', 'DX', 'RG', 'CT'
    view_position: Optional[str] = None               # e.g. 'PA', 'AP', 'LATERAL'
    body_part_examined: Optional[str] = None          # e.g. 'CHEST'
    rows: Optional[int] = None
    columns: Optional[int] = None
    bits_allocated: Optional[int] = None
    bits_stored: Optional[int] = None
    is_multiframe: bool = False
    number_of_frames: int = 1
    error_code: Optional[ValidationErrorCode] = None
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to clean JSON-serializable dictionary."""
        return {
            "is_valid": self.is_valid,
            "status": self.status.value,
            "photometric_interpretation": self.photometric_interpretation,
            "transfer_syntax_uid": self.transfer_syntax_uid,
            "modality": self.modality,
            "view_position": self.view_position,
            "body_part_examined": self.body_part_examined,
            "dimensions": {"width": self.columns, "height": self.rows} if self.rows and self.columns else None,
            "bits_allocated": self.bits_allocated,
            "bits_stored": self.bits_stored,
            "is_multiframe": self.is_multiframe,
            "number_of_frames": self.number_of_frames,
            "error_code": self.error_code.value if self.error_code else None,
            "error_message": self.error_message,
            "warnings": list(self.warnings),
            "metadata": self.metadata,
        }


class DICOMValidator:
    """
    Tier 3: Medical DICOM parser, validator, de-identifier, and canonicalizer.
    """

    def __init__(self, config_or_path: Optional[Union[Dict[str, Any], str, Path]] = None):
        """Initialize DICOMValidator with configuration bounds."""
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

    def _extract_single_value(self, val: Any) -> Optional[float]:
        """Safely extract single numerical value from scalar or MultiValue."""
        if val is None:
            return None
        if isinstance(val, (MultiValue, list, tuple)):
            if len(val) > 0:
                try:
                    return float(val[0])
                except (ValueError, TypeError):
                    return None
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None

    def validate_and_decode(
        self,
        input_source: Union[str, Path, bytes, io.BytesIO],
        file_result: Optional[FileValidationResult] = None,
    ) -> DICOMValidationResult:
        """
        Parse DICOM dataset, perform semantic element checks, de-identify, and extract canonical RGB image.

        Args:
            input_source: File path, byte buffer, or BytesIO object.
            file_result: Optional Tier 1 FileValidationResult.

        Returns:
            DICOMValidationResult containing validated metadata and canonical RGB image.
        """
        warn_list: List[str] = []
        if file_result and file_result.warnings:
            warn_list.extend(file_result.warnings)

        # 1. Resolve raw byte buffer or file path
        ds: Dataset
        try:
            if isinstance(input_source, (str, Path)):
                path_obj = Path(input_source)
                if not path_obj.exists():
                    return DICOMValidationResult(
                        is_valid=False,
                        status=ValidationStatus.INVALID,
                        error_code=ValidationErrorCode.FILE_NOT_FOUND,
                        error_message=f"DICOM file not found: {path_obj.name}",
                        warnings=warn_list,
                    )
                # Try standard parsing first; fallback to force=True for preamble-less clinical exports
                try:
                    ds = pydicom.dcmread(str(path_obj), force=False)
                except pydicom.errors.InvalidDicomError:
                    ds = pydicom.dcmread(str(path_obj), force=True)
            elif isinstance(input_source, (bytes, io.BytesIO)):
                byte_buffer = input_source.getvalue() if isinstance(input_source, io.BytesIO) else input_source
                try:
                    ds = pydicom.dcmread(io.BytesIO(byte_buffer), force=False)
                except pydicom.errors.InvalidDicomError:
                    # Check if stream has group tag signatures before forcing
                    ds = pydicom.dcmread(io.BytesIO(byte_buffer), force=True)
            else:
                return DICOMValidationResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    error_code=ValidationErrorCode.DICOM_PARSE_ERROR,
                    error_message=f"Unsupported input source type: {type(input_source).__name__}",
                    warnings=warn_list,
                )

            # Ensure dataset contains recognizable DICOM elements
            if not any(k in ds for k in ("Rows", "Columns", "SOPClassUID", "Modality", "PhotometricInterpretation", "PixelData")):
                return DICOMValidationResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    error_code=ValidationErrorCode.DICOM_PARSE_ERROR,
                    error_message="Parsed byte stream contains no recognizable DICOM elements or dataset structure.",
                    warnings=warn_list,
                )
        except Exception as e:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                error_code=ValidationErrorCode.DICOM_PARSE_ERROR,
                error_message=f"Failed to parse DICOM dataset: {str(e)}",
                warnings=warn_list,
            )

        # 2. Extract transfer syntax & basic structural elements
        ts_uid = getattr(ds.file_meta, "TransferSyntaxUID", None) if hasattr(ds, "file_meta") else None
        if ts_uid is None and "TransferSyntaxUID" in ds:
            ts_uid = ds.TransferSyntaxUID
        ts_uid_str = str(ts_uid) if ts_uid else "ImplicitVRLittleEndian (Default)"

        modality = str(ds.Modality) if "Modality" in ds else None
        view_pos = str(ds.ViewPosition) if "ViewPosition" in ds else None
        body_part = str(ds.BodyPartExamined) if "BodyPartExamined" in ds else None
        photometric = str(ds.PhotometricInterpretation).strip() if "PhotometricInterpretation" in ds else None

        rows = getattr(ds, "Rows", None)
        columns = getattr(ds, "Columns", None)
        bits_allocated = getattr(ds, "BitsAllocated", None)
        bits_stored = getattr(ds, "BitsStored", None)

        # 3. Check for pixel data attribute
        if not hasattr(ds, "PixelData") and not hasattr(ds, "pixel_array"):
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                bits_allocated=bits_allocated,
                bits_stored=bits_stored,
                error_code=ValidationErrorCode.DICOM_MISSING_PIXEL_DATA,
                error_message="DICOM object contains header metadata but lacks PixelData attribute.",
                warnings=warn_list,
            )

        # 4. Mandatory dimension checks
        if rows is None or columns is None or rows <= 0 or columns <= 0:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                error_code=ValidationErrorCode.DICOM_CORRUPTED_METADATA,
                error_message=f"Invalid or missing Rows ({rows}) or Columns ({columns}) attributes.",
                warnings=warn_list,
            )

        if columns < self.min_width or rows < self.min_height:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                error_code=ValidationErrorCode.DIMENSIONS_TOO_SMALL,
                error_message=f"DICOM dimensions ({columns}x{rows}) below minimum permitted ({self.min_width}x{self.min_height}).",
                warnings=warn_list,
            )

        if columns > self.max_width or rows > self.max_height:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                error_code=ValidationErrorCode.DIMENSIONS_EXCEEDED,
                error_message=f"DICOM dimensions ({columns}x{rows}) exceed maximum permitted ({self.max_width}x{self.max_height}).",
                warnings=warn_list,
            )

        aspect_ratio = columns / float(rows)
        if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                error_code=ValidationErrorCode.ASPECT_RATIO_INVALID,
                error_message=f"DICOM aspect ratio ({aspect_ratio:.3f}) outside acceptable range [{self.min_aspect_ratio:.2f}, {self.max_aspect_ratio:.2f}].",
                warnings=warn_list,
            )

        # 5. Multi-Frame Volumetric / Cine Scan Detection
        num_frames = 1
        if "NumberOfFrames" in ds:
            try:
                num_frames = int(ds.NumberOfFrames)
            except (ValueError, TypeError):
                num_frames = 1

        if num_frames > 1:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                is_multiframe=True,
                number_of_frames=num_frames,
                error_code=ValidationErrorCode.DICOM_MULTIFRAME_REJECTED,
                error_message=(
                    f"Multi-frame DICOM series detected ({num_frames} frames). "
                    "MedVision AI requires a single 2D projection radiograph."
                ),
                warnings=warn_list,
            )

        # 6. Decompress pixel data via pydicom
        try:
            raw_pixels = ds.pixel_array
        except NotImplementedError as e:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.UNSUPPORTED,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                error_code=ValidationErrorCode.DICOM_UNSUPPORTED_SYNTAX,
                error_message=f"Transfer syntax '{ts_uid_str}' requires uninstalled codec/handler: {str(e)}",
                warnings=warn_list,
            )
        except Exception as e:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                error_code=ValidationErrorCode.DICOM_DECOMPRESSION_ERROR,
                error_message=f"Failed to decompress DICOM pixel array: {str(e)}",
                warnings=warn_list,
            )

        # Detect multi-frame by shape if NumberOfFrames was missing
        if raw_pixels.ndim == 3 and raw_pixels.shape[0] > 1 and raw_pixels.shape[2] not in (3, 4):
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                is_multiframe=True,
                number_of_frames=raw_pixels.shape[0],
                error_code=ValidationErrorCode.DICOM_MULTIFRAME_REJECTED,
                error_message=f"Multi-frame pixel array shape {raw_pixels.shape} rejected; 2D projection required.",
                warnings=warn_list,
            )

        # 4. Bit depth and Pixel Representation handling
        pixel_rep = int(getattr(ds, "PixelRepresentation", 0))
        if pixel_rep == 1:
            # 2's complement signed integer
            if raw_pixels.dtype == np.uint16:
                raw_pixels = raw_pixels.view(np.int16)
            elif raw_pixels.dtype not in (np.int16, np.int32, np.int64):
                raw_pixels = raw_pixels.astype(np.int16)
            if bits_stored and bits_stored < 16:
                sign_bit = 1 << (bits_stored - 1)
                mask = (1 << bits_stored) - 1
                raw_32 = raw_pixels.astype(np.int32)
                masked = raw_32 & mask
                raw_pixels = np.where(masked >= sign_bit, masked - (1 << bits_stored), masked).astype(np.int16)
        else:
            if bits_stored and bits_allocated and bits_stored < bits_allocated:
                mask = (1 << bits_stored) - 1
                raw_pixels = raw_pixels & mask

        # 5. Modality Rescaling (RescaleSlope & RescaleIntercept)
        slope = self._extract_single_value(getattr(ds, "RescaleSlope", 1.0)) or 1.0
        intercept = self._extract_single_value(getattr(ds, "RescaleIntercept", 0.0)) or 0.0

        pixel_data_float = raw_pixels.astype(np.float32)
        if slope != 1.0 or intercept != 0.0:
            pixel_data_float = pixel_data_float * slope + intercept
            warn_list.append(f"Applied modality rescaling: Slope={slope}, Intercept={intercept}.")

        # 6. Windowing / VOI LUT Transformation or Linear Contrast Stretch
        window_center = self._extract_single_value(getattr(ds, "WindowCenter", None))
        window_width = self._extract_single_value(getattr(ds, "WindowWidth", None))

        normalized_gray: np.ndarray
        if window_center is not None and window_width is not None and window_width > 0:
            # Standard DICOM VOI LUT linear windowing
            c = window_center
            w = window_width
            if w <= 1.0:
                scaled = np.where(pixel_data_float <= (c - 0.5), 0.0, 255.0)
            else:
                scaled = ((pixel_data_float - (c - 0.5)) / (w - 1.0) + 0.5) * 255.0
            normalized_gray = np.clip(scaled, 0.0, 255.0)
            warn_list.append(f"Applied DICOM VOI LUT windowing: Center={c}, Width={w}.")
        else:
            # Robust percentile linear contrast stretch (excluding padding if present)
            pad_val = self._extract_single_value(getattr(ds, "PixelPaddingValue", None))
            pad_limit = self._extract_single_value(getattr(ds, "PixelPaddingRangeLimit", None))
            valid_mask = np.isfinite(pixel_data_float)
            if pad_val is not None:
                if pad_limit is not None:
                    low_p, high_p = sorted([pad_val, pad_limit])
                    valid_mask = valid_mask & ~((pixel_data_float >= low_p) & (pixel_data_float <= high_p))
                else:
                    valid_mask = valid_mask & (pixel_data_float != pad_val)

            calc_pixels = pixel_data_float[valid_mask] if np.any(valid_mask) else pixel_data_float
            p_min = float(np.percentile(calc_pixels, 0.5))
            p_max = float(np.percentile(calc_pixels, 99.5))
            if p_max > p_min:
                scaled = ((pixel_data_float - p_min) / (p_max - p_min)) * 255.0
                normalized_gray = np.clip(scaled, 0.0, 255.0)
            else:
                normalized_gray = np.zeros_like(pixel_data_float, dtype=np.float32)
                warn_list.append("DICOM image dynamic range is flat (constant value).")

        # 7. Photometric Interpretation
        norm_photometric = (photometric or "MONOCHROME2").upper()

        if norm_photometric == "MONOCHROME1":
            # Invert MONOCHROME1 to match standard MONOCHROME2 display
            normalized_gray = 255.0 - normalized_gray
            warn_list.append("Photometric interpretation is MONOCHROME1; inverted to standard MONOCHROME2 display.")
        elif norm_photometric == "MONOCHROME2":
            pass  # Standard display: minimum is dark, maximum is light
        elif norm_photometric == "RGB":
            # Multi-channel color DICOM with PlanarConfiguration support
            if raw_pixels.ndim == 3:
                if raw_pixels.shape[0] == 3 and raw_pixels.shape[2] != 3:
                    # Color by plane (3, rows, cols) that was not auto-transposed
                    rgb_arr = np.transpose(raw_pixels, (1, 2, 0))
                else:
                    rgb_arr = raw_pixels
                rgb_arr = np.clip(rgb_arr, 0, 255).astype(np.uint8)
                canonical_img = Image.fromarray(rgb_arr, mode="RGB")
                clean_meta = self._extract_clean_metadata(ds, rgb_arr, photometric=norm_photometric)
                return DICOMValidationResult(
                    is_valid=True,
                    status=ValidationStatus.VALID,
                    image=canonical_img,
                    array=rgb_arr,
                    photometric_interpretation=norm_photometric,
                    transfer_syntax_uid=ts_uid_str,
                    modality=modality,
                    view_position=view_pos,
                    body_part_examined=body_part,
                    rows=canonical_img.height,
                    columns=canonical_img.width,
                    bits_allocated=bits_allocated,
                    bits_stored=bits_stored,
                    warnings=warn_list,
                    metadata=clean_meta,
                )
        else:
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.UNSUPPORTED,
                photometric_interpretation=photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                error_code=ValidationErrorCode.DICOM_UNSUPPORTED_PHOTOMETRIC,
                error_message=f"Unsupported PhotometricInterpretation: '{photometric}'.",
                warnings=warn_list,
            )

        # 10. Canonicalization to 3-Channel uint8 RGB
        gray_uint8 = np.round(normalized_gray).astype(np.uint8)
        canonical_rgb = np.stack([gray_uint8, gray_uint8, gray_uint8], axis=-1)

        # Finiteness and dimension verification
        if not np.isfinite(canonical_rgb).all():
            return DICOMValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                photometric_interpretation=norm_photometric,
                transfer_syntax_uid=ts_uid_str,
                modality=modality,
                view_position=view_pos,
                body_part_examined=body_part,
                rows=rows,
                columns=columns,
                error_code=ValidationErrorCode.NUMERICAL_INTEGRITY_ERROR,
                error_message="Canonical DICOM array contains non-finite values (NaN/Inf).",
                warnings=warn_list,
            )

        canonical_img = Image.fromarray(canonical_rgb, mode="RGB")
        clean_meta = self._extract_clean_metadata(ds, canonical_rgb, photometric=norm_photometric)

        return DICOMValidationResult(
            is_valid=True,
            status=ValidationStatus.VALID,
            image=canonical_img,
            array=canonical_rgb,
            photometric_interpretation=norm_photometric,
            transfer_syntax_uid=ts_uid_str,
            modality=modality,
            view_position=view_pos,
            body_part_examined=body_part,
            rows=canonical_img.height,
            columns=canonical_img.width,
            bits_allocated=bits_allocated,
            bits_stored=bits_stored,
            warnings=warn_list,
            metadata=clean_meta,
        )

    def _extract_clean_metadata(
        self,
        ds: Dataset,
        arr: np.ndarray,
        photometric: str,
    ) -> Dict[str, Any]:
        """
        Extract non-PHI technical imaging attributes while strictly omitting patient identification tags.
        """
        # Recursively sanitize dataset in-place before extracting safe keys
        sanitize_dataset_recursively(ds)

        meta: Dict[str, Any] = {
            "photometric_interpretation": photometric,
            "dimensions": {"width": int(arr.shape[1]), "height": int(arr.shape[0])},
            "canonical_mode": "RGB",
            "pixel_statistics": {
                "min": int(arr.min()),
                "max": int(arr.max()),
                "mean": round(float(arr.mean()), 2),
                "std": round(float(arr.std()), 2),
            },
        }

        # Safe clinical technical attributes to retain
        safe_keys = [
            ("Modality", "modality"),
            ("BodyPartExamined", "body_part_examined"),
            ("ViewPosition", "view_position"),
            ("BitsAllocated", "bits_allocated"),
            ("BitsStored", "bits_stored"),
            ("HighBit", "high_bit"),
            ("PixelRepresentation", "pixel_representation"),
            ("SamplesPerPixel", "samples_per_pixel"),
            ("Manufacturer", "manufacturer"),
            ("KVP", "kvp"),
            ("DistanceSourceToDetector", "distance_source_to_detector"),
            ("Exposure", "exposure"),
        ]

        for dicom_key, meta_key in safe_keys:
            if dicom_key in ds:
                val = getattr(ds, dicom_key, None)
                if val is not None and not isinstance(val, (bytes, bytearray)):
                    meta[meta_key] = str(val).strip()

        # Explicitly ensure NO PHI tag leaked into metadata
        for phi_tag in PHI_TAGS_TO_STRIP:
            if phi_tag in meta:
                del meta[phi_tag]

        return meta
