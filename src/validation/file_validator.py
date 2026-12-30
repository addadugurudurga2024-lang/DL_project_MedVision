"""
MedVision AI — Phase 7: Stage 7.2 File-Level Validation Engine
Location: src/validation/file_validator.py

Provides reusable, secure, and configurable file-level validation for untrusted inputs.
Validates:
1. File existence, accessibility, and filesystem type (regular file check).
2. Non-zero byte boundaries (strictly rejects empty files).
3. Maximum file-size limits (configurable per format).
4. Binary magic-byte signature detection (pure Python, zero native DLL dependencies).
5. File extension / signature reconciliation (detects extension spoofing).
6. Client MIME-type cross-referencing (detects MIME tampering).
7. Structured result reporting using standardized enums and error codes.

Important Medical Imaging Boundary:
Detecting a DICOM header signature ('DICM') confirms only that the file contains
a DICOM preamble and prefix. It does NOT prove the file is a valid, readable, or
uncompressed DICOM dataset. Full element parsing and transfer-syntax validation
are deferred to Stage 7.4 (dicom_validator.py).
"""

import os
from enum import Enum
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import yaml

# Standard magic byte signatures
PNG_MAGIC = bytes.fromhex("89504e470d0a1a0a")      # 8 bytes
JPEG_SOI_MAGIC = bytes.fromhex("ffd8ff")            # 3 bytes
DICOM_PREFIX = b"DICM"                             # 4 bytes at offset 128
DICOM_PREAMBLE_OFFSET = 128

# Standard little-endian preamble-less DICOM group tag identifiers
# Group 0002 (File Meta Information) or Group 0008 (Identifying Info)
DICOM_GROUP_0002_LE = bytes.fromhex("0200")
DICOM_GROUP_0008_LE = bytes.fromhex("0800")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "configs/image_validation_config.yaml"


class ValidationStatus(str, Enum):
    """Standardized technical validation decision states."""
    VALID = "VALID"
    WARNING = "WARNING"
    REJECTED = "REJECTED"
    UNSUPPORTED = "UNSUPPORTED"
    # Backward compatibility aliases
    INVALID = "INVALID"
    INDETERMINATE = "INDETERMINATE"


TechnicalStatus = ValidationStatus


class ScreeningDecision(str, Enum):
    """Standardized content screening outcomes."""
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    INDETERMINATE = "INDETERMINATE"


class ValidationStage(str, Enum):
    """Subsystem processing tiers."""
    FILE_VALIDATION = "FILE_VALIDATION"
    IMAGE_DECODING = "IMAGE_DECODING"
    DICOM_VALIDATION = "DICOM_VALIDATION"
    CONTENT_SCREENING = "CONTENT_SCREENING"
    PIPELINE_COMPLETE = "PIPELINE_COMPLETE"


class ValidationErrorCode(str, Enum):
    """Standardized error codes for structural and security rejections."""
    # File level
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    FILE_NOT_A_REGULAR_FILE = "FILE_NOT_A_REGULAR_FILE"
    FILE_EMPTY = "FILE_EMPTY"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    FILE_READ_ERROR = "FILE_READ_ERROR"
    FILE_SIGNATURE_MISMATCH = "FILE_SIGNATURE_MISMATCH"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    UNSUPPORTED_MIME = "UNSUPPORTED_MIME"
    MIME_SPOOFING_DETECTED = "MIME_SPOOFING_DETECTED"
    PATH_TRAVERSAL_DETECTED = "PATH_TRAVERSAL_DETECTED"
    # Decoding / Structural (Reserved for Stage 7.3/7.4)
    IMAGE_DECODE_ERROR = "IMAGE_DECODE_ERROR"
    IMAGE_TRUNCATED = "IMAGE_TRUNCATED"
    DIMENSIONS_EXCEEDED = "DIMENSIONS_EXCEEDED"
    DIMENSIONS_TOO_SMALL = "DIMENSIONS_TOO_SMALL"
    ASPECT_RATIO_INVALID = "ASPECT_RATIO_INVALID"
    DECOMPRESSION_BOMB_RISK = "DECOMPRESSION_BOMB_RISK"
    UNSUPPORTED_IMAGE_MODE = "UNSUPPORTED_IMAGE_MODE"
    NUMERICAL_INTEGRITY_ERROR = "NUMERICAL_INTEGRITY_ERROR"
    # DICOM (Reserved for Stage 7.4)
    DICOM_PARSE_ERROR = "DICOM_PARSE_ERROR"
    DICOM_MISSING_PIXEL_DATA = "DICOM_MISSING_PIXEL_DATA"
    DICOM_UNSUPPORTED_SYNTAX = "DICOM_UNSUPPORTED_SYNTAX"
    DICOM_UNSUPPORTED_PHOTOMETRIC = "DICOM_UNSUPPORTED_PHOTOMETRIC"
    DICOM_MULTIFRAME_REJECTED = "DICOM_MULTIFRAME_REJECTED"
    DICOM_DECOMPRESSION_ERROR = "DICOM_DECOMPRESSION_ERROR"
    DICOM_CORRUPTED_METADATA = "DICOM_CORRUPTED_METADATA"
    # Screening & Clinical Domain (Stage 7.5 & 7.11)
    SCREENING_REJECTED = "SCREENING_REJECTED"
    SCREENING_INDETERMINATE = "SCREENING_INDETERMINATE"
    UNSUPPORTED_PROJECTION = "UNSUPPORTED_PROJECTION"
    INCOMPATIBLE_ANATOMY = "INCOMPATIBLE_ANATOMY"
    INCOMPATIBLE_MODALITY = "INCOMPATIBLE_MODALITY"
    DEGENERATE_IMAGE = "DEGENERATE_IMAGE"


@dataclass
class FileValidationResult:
    """Structured result returned by Tier 1 File-Level Validation."""
    is_valid: bool
    status: ValidationStatus
    detected_format: Optional[str] = None          # 'png', 'jpeg', 'dicom'
    detected_mime: Optional[str] = None            # 'image/png', 'image/jpeg', 'application/dicom'
    file_size_bytes: int = 0
    file_name: str = ""
    error_code: Optional[ValidationErrorCode] = None
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    signature_hex: Optional[str] = None
    # Stage 7.16 Independent evidence fields
    declared_extension: Optional[str] = None
    declared_mime_type: Optional[str] = None
    detected_mime_type: Optional[str] = None
    signature_valid: bool = False
    decoder_supported: bool = False
    evidence_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Returns JSON-serializable dictionary representation."""
        return {
            "is_valid": self.is_valid,
            "status": self.status.value,
            "detected_format": self.detected_format,
            "detected_mime": self.detected_mime,
            "detected_mime_type": self.detected_mime_type or self.detected_mime,
            "declared_extension": self.declared_extension,
            "declared_mime_type": self.declared_mime_type,
            "signature_valid": self.signature_valid,
            "decoder_supported": self.decoder_supported,
            "file_size_bytes": self.file_size_bytes,
            "file_name": self.file_name,
            "error_code": self.error_code.value if self.error_code else None,
            "error_message": self.error_message,
            "warnings": list(self.warnings),
            "evidence_warnings": list(self.evidence_warnings),
            "signature_hex": self.signature_hex,
            "validation_stage": ValidationStage.FILE_VALIDATION.value
        }


def load_validation_config(config_path: Optional[Union[Path, str]] = None) -> Dict[str, Any]:
    """Loads validation configuration from YAML file with fallback to robust defaults."""
    target_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if target_path.exists():
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if isinstance(data, dict) and "validation" in data:
                    return data["validation"]
                elif isinstance(data, dict):
                    return data
        except Exception:
            pass

    # Built-in fallback defaults if config file is unavailable
    return {
        "file_limits": {
            "max_raster_size_bytes": 31457280,  # 30 MB
            "max_dicom_size_bytes": 52428800,   # 50 MB
            "header_read_bytes": 256,
            "min_file_size_bytes": 1,
        },
        "dimension_limits": {
            "min_width": 64,
            "min_height": 64,
            "max_width": 4096,
            "max_height": 4096,
            "max_image_pixels": 17000000,
        },
        "formats": {
            "png": {
                "enabled": true,
                "mime_types": ["image/png"],
                "permitted_extensions": [".png"],
            },
            "jpeg": {
                "enabled": true,
                "mime_types": ["image/jpeg", "image/pjpeg"],
                "permitted_extensions": [".jpg", ".jpeg"],
            },
            "dicom": {
                "enabled": true,
                "mime_types": ["application/dicom", "application/octet-stream"],
                "permitted_extensions": [".dcm", ".dicom", ""],
            }
        },
        "security": {
            "enforce_signature_verification": True,
            "reject_spoofed_extensions": True,
        }
    }


class FileValidator:
    """
    Tier 1: Defensive File-Level Validation Engine.
    Inspects file streams, verifies non-zero byte bounds, enforces configurable size caps,
    and identifies formats using pure-Python magic byte detection without invoking graphics libraries.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, config_path: Optional[Union[Path, str]] = None):
        if config is not None:
            self.config = config
        else:
            self.config = load_validation_config(config_path)

        val_cfg = self.config.get("validation", self.config)
        file_limits = val_cfg.get("file_limits", {})
        self.max_raster_size = int(file_limits.get("max_raster_size_bytes", 31457280))
        self.max_dicom_size = int(file_limits.get("max_dicom_size_bytes", 52428800))
        self.header_read_bytes = int(file_limits.get("header_read_bytes", 256))
        self.min_file_size = int(file_limits.get("min_file_size_bytes", 1))

        self.formats_cfg = val_cfg.get("formats", {})
        self.security_cfg = val_cfg.get("security", {})
        self.reject_spoofed_extensions = self.security_cfg.get("reject_spoofed_extensions", True)
        self.allow_extensionless_rasters = self.security_cfg.get("allow_extensionless_rasters", True)

    def detect_format_from_bytes(self, header_bytes: bytes) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Detects file format and MIME type using binary magic byte signatures.
        Returns: (detected_format, detected_mime, signature_hex)
        """
        if not header_bytes:
            return None, None, None

        # 1. PNG: 8 bytes \x89PNG\r\n\x1a\n
        if len(header_bytes) >= 8 and header_bytes.startswith(PNG_MAGIC):
            sig_hex = header_bytes[:8].hex()
            return "png", "image/png", sig_hex

        # 2. JPEG: 3 bytes \xff\xd8\xff (Start Of Image)
        if len(header_bytes) >= 3 and header_bytes.startswith(JPEG_SOI_MAGIC):
            sig_hex = header_bytes[:3].hex()
            return "jpeg", "image/jpeg", sig_hex

        # 3. DICOM with standard 128-byte preamble: 'DICM' at offset 128
        if len(header_bytes) >= (DICOM_PREAMBLE_OFFSET + 4):
            prefix = header_bytes[DICOM_PREAMBLE_OFFSET : DICOM_PREAMBLE_OFFSET + 4]
            if prefix == DICOM_PREFIX:
                sig_hex = prefix.hex()
                return "dicom", "application/dicom", sig_hex

        # 4. Preamble-less DICOM (some legacy files start directly with tag Group 0002 or 0008)
        if len(header_bytes) >= 4:
            tag_prefix = header_bytes[:2]
            if tag_prefix in (DICOM_GROUP_0002_LE, DICOM_GROUP_0008_LE):
                sig_hex = header_bytes[:4].hex()
                return "dicom", "application/dicom", sig_hex

        sig_sample = header_bytes[:min(16, len(header_bytes))].hex()
        return None, None, sig_sample

    def validate_file(
        self,
        file_path_or_bytes: Union[Path, str, bytes],
        file_name: Optional[str] = None,
        client_mime: Optional[str] = None
    ) -> FileValidationResult:
        """
        Executes Tier 1 defensive file validation.

        Args:
            file_path_or_bytes: Path to file on disk OR in-memory raw bytes.
            file_name: Optional filename for extension checks (required if passing bytes).
            client_mime: Optional client-reported Content-Type header.

        Returns:
            FileValidationResult detailing validation status, format, and diagnostic codes.
        """
        # Determine source type: path on disk vs raw in-memory bytes
        if isinstance(file_path_or_bytes, bytes):
            return self._validate_bytes(file_path_or_bytes, file_name or "stream.bin", client_mime)
        else:
            return self._validate_path(Path(file_path_or_bytes), file_name, client_mime)

    def _validate_path(
        self,
        path: Path,
        explicit_file_name: Optional[str],
        client_mime: Optional[str]
    ) -> FileValidationResult:
        """Validates a file located on the local filesystem."""
        display_name = explicit_file_name or path.name

        # Basic path traversal check
        if ".." in str(path) or "/" in display_name or "\\" in display_name:
            # We sanitize the display name to prevent directory disclosure
            display_name = os.path.basename(display_name)

        # 1. Existence check
        try:
            if not path.exists():
                return FileValidationResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    file_name=display_name,
                    error_code=ValidationErrorCode.FILE_NOT_FOUND,
                    error_message=f"Target file does not exist: {display_name}"
                )
        except (OSError, PermissionError) as e:
            return FileValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                file_name=display_name,
                error_code=ValidationErrorCode.FILE_READ_ERROR,
                error_message=f"Filesystem access error: {type(e).__name__}"
            )

        # 2. Regular file check (not directory, device, or socket)
        try:
            if not path.is_file():
                return FileValidationResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    file_name=display_name,
                    error_code=ValidationErrorCode.FILE_NOT_A_REGULAR_FILE,
                    error_message=f"Target path is not a regular file: {display_name}"
                )
        except (OSError, PermissionError) as e:
            return FileValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                file_name=display_name,
                error_code=ValidationErrorCode.FILE_READ_ERROR,
                error_message=f"Filesystem inspection error: {type(e).__name__}"
            )

        # 3. File size check (zero-byte check)
        try:
            file_size = path.stat().st_size
        except OSError as e:
            return FileValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                file_name=display_name,
                error_code=ValidationErrorCode.FILE_READ_ERROR,
                error_message=f"Cannot retrieve file statistics: {type(e).__name__}"
            )

        if file_size < self.min_file_size:
            return FileValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                file_size_bytes=file_size,
                file_name=display_name,
                error_code=ValidationErrorCode.FILE_EMPTY,
                error_message="File is empty (0 bytes)."
            )

        # 4. Safe bounded header read (reads at most header_read_bytes)
        try:
            with open(path, "rb") as f:
                header_bytes = f.read(self.header_read_bytes)
        except Exception as e:
            return FileValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                file_size_bytes=file_size,
                file_name=display_name,
                error_code=ValidationErrorCode.FILE_CORRUPTED,
                error_message=f"Failed to read file header: {type(e).__name__}"
            )

        return self._evaluate_content(
            header_bytes=header_bytes,
            file_size=file_size,
            file_name=display_name,
            client_mime=client_mime
        )

    def _validate_bytes(
        self,
        raw_bytes: bytes,
        file_name: str,
        client_mime: Optional[str]
    ) -> FileValidationResult:
        """Validates an in-memory byte buffer."""
        file_size = len(raw_bytes)
        display_name = os.path.basename(file_name)

        if file_size < self.min_file_size:
            return FileValidationResult(
                is_valid=False,
                status=ValidationStatus.INVALID,
                file_size_bytes=0,
                file_name=display_name,
                error_code=ValidationErrorCode.FILE_EMPTY,
                error_message="Byte stream is empty (0 bytes)."
            )

        header_bytes = raw_bytes[:self.header_read_bytes]
        return self._evaluate_content(
            header_bytes=header_bytes,
            file_size=file_size,
            file_name=display_name,
            client_mime=client_mime
        )

    def _evaluate_content(
        self,
        header_bytes: bytes,
        file_size: int,
        file_name: str,
        client_mime: Optional[str]
    ) -> FileValidationResult:
        """Evaluates header bytes, signatures, format compatibility, size caps, and MIME."""
        detected_format, detected_mime, sig_hex = self.detect_format_from_bytes(header_bytes)
        warnings: List[str] = []
        evidence_warnings: List[str] = []
        ext = os.path.splitext(file_name)[1].lower() if file_name else ""
        clean_client_mime = client_mime.split(";")[0].strip().lower() if client_mime else None

        # 1. Unsupported or unknown signature
        if detected_format is None:
            return FileValidationResult(
                is_valid=False,
                status=ValidationStatus.UNSUPPORTED,
                file_size_bytes=file_size,
                file_name=file_name,
                error_code=ValidationErrorCode.UNSUPPORTED_FORMAT,
                error_message=f"Unsupported or unrecognized file format. Binary signature hex: {sig_hex}",
                signature_hex=sig_hex,
                declared_extension=ext,
                declared_mime_type=clean_client_mime,
                detected_mime_type=None,
                signature_valid=False,
                decoder_supported=False,
                evidence_warnings=evidence_warnings,
            )

        signature_valid = True
        decoder_supported = detected_format in ("png", "jpeg", "dicom")

        # 2. Maximum file size check (format-specific)
        max_allowed_size = self.max_dicom_size if detected_format == "dicom" else self.max_raster_size
        if file_size > max_allowed_size:
            max_mb = max_allowed_size / (1024 * 1024)
            actual_mb = file_size / (1024 * 1024)
            return FileValidationResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                detected_format=detected_format,
                detected_mime=detected_mime,
                detected_mime_type=detected_mime,
                file_size_bytes=file_size,
                file_name=file_name,
                error_code=ValidationErrorCode.FILE_TOO_LARGE,
                error_message=f"File size ({actual_mb:.2f} MB) exceeds maximum limit for {detected_format.upper()} ({max_mb:.1f} MB).",
                signature_hex=sig_hex,
                declared_extension=ext,
                declared_mime_type=clean_client_mime,
                signature_valid=signature_valid,
                decoder_supported=decoder_supported,
                evidence_warnings=evidence_warnings,
            )

        # 3. Extension vs detected signature verification
        format_cfg = self.formats_cfg.get(detected_format, {})
        permitted_exts = format_cfg.get("permitted_extensions", [])

        if ext == "" and detected_format in ("png", "jpeg"):
            # Explicit extensionless-raster policy
            if getattr(self, "allow_extensionless_rasters", True):
                warn_ext = f"EXTENSIONLESS_RASTER: Filename '{file_name}' lacks extension; relying on verified binary signature '{detected_format}'."
                warnings.append(warn_ext)
                evidence_warnings.append(warn_ext)
            else:
                msg = f"Extensionless raster image '{file_name}' rejected under strict extension policy."
                return FileValidationResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    detected_format=detected_format,
                    detected_mime=detected_mime,
                    detected_mime_type=detected_mime,
                    file_size_bytes=file_size,
                    file_name=file_name,
                    error_code=ValidationErrorCode.FILE_SIGNATURE_MISMATCH,
                    error_message=msg,
                    signature_hex=sig_hex,
                    declared_extension=ext,
                    declared_mime_type=clean_client_mime,
                    signature_valid=signature_valid,
                    decoder_supported=decoder_supported,
                    evidence_warnings=evidence_warnings,
                )
        elif permitted_exts and ext not in permitted_exts:
            msg = (
                f"File extension '{ext}' does not match detected binary signature "
                f"'{detected_format}' (expected one of: {permitted_exts})."
            )
            if self.reject_spoofed_extensions:
                return FileValidationResult(
                    is_valid=False,
                    status=ValidationStatus.INVALID,
                    detected_format=detected_format,
                    detected_mime=detected_mime,
                    detected_mime_type=detected_mime,
                    file_size_bytes=file_size,
                    file_name=file_name,
                    error_code=ValidationErrorCode.FILE_SIGNATURE_MISMATCH,
                    error_message=msg,
                    signature_hex=sig_hex,
                    declared_extension=ext,
                    declared_mime_type=clean_client_mime,
                    signature_valid=signature_valid,
                    decoder_supported=decoder_supported,
                    evidence_warnings=evidence_warnings,
                )
            else:
                warn_ext = f"EXTENSION_MISMATCH: {msg}"
                warnings.append(warn_ext)
                evidence_warnings.append(warn_ext)

        # 4. Client-reported MIME verification (if client provided Content-Type)
        if clean_client_mime:
            valid_mimes = [m.lower() for m in format_cfg.get("mime_types", [])]
            # Generic binary stream MIME is non-informative rather than spoofing
            if clean_client_mime in ("application/octet-stream", "binary/octet-stream"):
                gen_warn = f"GENERIC_MIME_HINT: Client supplied generic '{clean_client_mime}'; relying on binary signature '{detected_format}'."
                warnings.append(gen_warn)
                evidence_warnings.append(gen_warn)
            elif clean_client_mime not in valid_mimes:
                mime_msg = (
                    f"Client-reported MIME type '{clean_client_mime}' conflicts with "
                    f"verified binary signature '{detected_format}' (valid MIMEs: {valid_mimes})."
                )
                if self.reject_spoofed_extensions:
                    return FileValidationResult(
                        is_valid=False,
                        status=ValidationStatus.INVALID,
                        detected_format=detected_format,
                        detected_mime=detected_mime,
                        detected_mime_type=detected_mime,
                        file_size_bytes=file_size,
                        file_name=file_name,
                        error_code=ValidationErrorCode.MIME_SPOOFING_DETECTED,
                        error_message=mime_msg,
                        signature_hex=sig_hex,
                        declared_extension=ext,
                        declared_mime_type=clean_client_mime,
                        signature_valid=signature_valid,
                        decoder_supported=decoder_supported,
                        evidence_warnings=evidence_warnings,
                    )
                else:
                    warn_mime = f"MIME_TAMPERING_WARNING: {mime_msg}"
                    warnings.append(warn_mime)
                    evidence_warnings.append(warn_mime)

        # 5. DICOM-specific architectural notice
        if detected_format == "dicom":
            dcm_notice = (
                "DICOM_SIGNATURE_DETECTED: Preamble/prefix signature verified. "
                "Dataset parseability, syntax support, and pixel readability are deferred to Stage 7.4."
            )
            warnings.append(dcm_notice)
            evidence_warnings.append(dcm_notice)

        # File validation passed
        return FileValidationResult(
            is_valid=True,
            status=ValidationStatus.VALID,
            detected_format=detected_format,
            detected_mime=detected_mime,
            detected_mime_type=detected_mime,
            file_size_bytes=file_size,
            file_name=file_name,
            warnings=warnings,
            signature_hex=sig_hex,
            declared_extension=ext,
            declared_mime_type=clean_client_mime,
            signature_valid=signature_valid,
            decoder_supported=decoder_supported,
            evidence_warnings=evidence_warnings,
        )

