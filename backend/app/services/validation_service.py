"""
MedVision AI — Phase 8: Phase 7 Defensive Validation Integration Service
Location: backend/app/services/validation_service.py

Integrates the closed Phase 7 ValidationPipeline via its public API without
modifying, weakening, or bypassing any Phase 7 validation, screening, or security rules.
"""

import os
from typing import Any, Dict, Tuple

from fastapi import UploadFile, status

from backend.app.core.config import Settings
from backend.app.core.logging_config import get_logger
from backend.app.utils.errors import UploadTooLargeError, ValidationRejectionError
from src.validation.pipeline import (
    ScreeningDecision,
    ValidationErrorCode,
    ValidationPipeline,
    ValidationResult,
)

logger = get_logger("services.validation")

# Technical keys permitted in API/MongoDB sanitized metadata (never patient PHI)
SAFE_METADATA_KEYS = frozenset(
    {
        "modality",
        "body_part_examined",
        "view_position",
        "photometric_interpretation",
        "pixel_statistics",
        "bits_allocated",
        "bits_stored",
        "samples_per_pixel",
    }
)


async def read_bounded_upload(upload_file: UploadFile, max_bytes: int) -> Tuple[bytes, str, str]:
    """
    Safely read an untrusted UploadFile in bounded chunks up to max_bytes.
    Prevents excessive RAM allocation on oversized uploads without writing to disk.
    Returns (raw_bytes, safe_filename_hint, client_mime).
    """
    chunks = []
    total_read = 0
    chunk_size = 1024 * 1024  # 1 MB chunks

    try:
        while True:
            chunk = await upload_file.read(chunk_size)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise UploadTooLargeError(max_bytes)
            chunks.append(chunk)
    finally:
        await upload_file.close()

    raw_name = upload_file.filename or "upload"
    safe_name = os.path.basename(raw_name.replace("\\", "/")) or "upload"
    client_mime = upload_file.content_type or ""
    return b"".join(chunks), safe_name, client_mime


def _map_rejection_http_status(val_result: ValidationResult) -> Tuple[int, str]:
    """Map Phase 7 error codes / decisions cleanly to REST HTTP status codes."""
    err_code = (
        val_result.error_code.value
        if hasattr(val_result.error_code, "value")
        else (str(val_result.error_code) if val_result.error_code else None)
    )

    if err_code == ValidationErrorCode.FILE_TOO_LARGE.value:
        return status.HTTP_413_CONTENT_TOO_LARGE, err_code
    if err_code in (ValidationErrorCode.FILE_EMPTY.value, ValidationErrorCode.PATH_TRAVERSAL_DETECTED.value):
        return status.HTTP_400_BAD_REQUEST, err_code
    if err_code in (
        ValidationErrorCode.UNSUPPORTED_FORMAT.value,
        ValidationErrorCode.UNSUPPORTED_MIME.value,
        ValidationErrorCode.UNSUPPORTED_IMAGE_MODE.value,
        ValidationErrorCode.DICOM_UNSUPPORTED_SYNTAX.value,
        ValidationErrorCode.DICOM_UNSUPPORTED_PHOTOMETRIC.value,
    ):
        return status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, err_code
    if err_code == ValidationErrorCode.SCREENING_INDETERMINATE.value or (
        val_result.screening_decision == ScreeningDecision.INDETERMINATE
    ):
        return status.HTTP_422_UNPROCESSABLE_CONTENT, err_code or "SCREENING_INDETERMINATE"

    return status.HTTP_422_UNPROCESSABLE_CONTENT, err_code or "VALIDATION_REJECTED"


def is_research_raster_candidate(val_result: ValidationResult) -> bool:
    """
    True when an ordinary PNG/JPEG raster passed all Tier 1 & Tier 2 technical safety
    checks and dynamic-range screening, receiving INDETERMINATE solely because no
    semantic chest-X-ray classifier is implemented for raster images.
    Explicitly returns False for corrupt/flat/rejected rasters and for all DICOMs.
    """
    return bool(
        getattr(val_result, "detected_format", None) in ("png", "jpeg")
        and getattr(val_result, "is_valid", False)
        and getattr(val_result, "canonical_image", None) is not None
        and getattr(val_result, "screening_decision", None) == ScreeningDecision.INDETERMINATE
    )


def sanitize_validation_summary(val_result: ValidationResult) -> Dict[str, Any]:
    """Build sanitized, non-PHI validation summary suitable for API & MongoDB persistence."""
    raw_dict = val_result.to_dict()
    raw_meta = raw_dict.get("metadata") or {}
    safe_meta = {k: v for k, v in raw_meta.items() if k in SAFE_METADATA_KEYS}

    if val_result.is_inference_eligible:
        semantic_eligibility = "METADATA_CONSISTENT"
    elif is_research_raster_candidate(val_result):
        semantic_eligibility = "UNVERIFIED"
    else:
        semantic_eligibility = "REJECTED_OR_INELIGIBLE"

    return {
        "is_valid": bool(raw_dict.get("is_valid")),
        "technical_status": raw_dict.get("status"),
        "validation_stage": raw_dict.get("validation_stage"),
        "detected_format": raw_dict.get("detected_format"),
        "detected_mime_type": raw_dict.get("detected_mime_type"),
        "file_size_bytes": raw_dict.get("file_size_bytes"),
        "image_dimensions": raw_dict.get("image_dimensions"),
        "image_mode": raw_dict.get("image_mode"),
        "screening_status": raw_dict.get("screening_status"),
        "screening_decision": raw_dict.get("screening_decision"),
        "screening_reason": raw_dict.get("screening_reason"),
        "is_inference_eligible": bool(raw_dict.get("is_inference_eligible")),
        "semantic_eligibility": semantic_eligibility,
        "warnings": list(raw_dict.get("warnings") or []),
        "evidence_warnings": list(raw_dict.get("evidence_warnings") or []),
        "sanitized_metadata": safe_meta,
    }


class ValidationService:
    """Backend service wrapping the immutable Phase 7 ValidationPipeline."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._pipeline = ValidationPipeline(config_or_path=settings.validation_config_path)

    @property
    def pipeline(self) -> ValidationPipeline:
        return self._pipeline

    def validate_and_gate(
        self,
        raw_bytes: bytes,
        filename_hint: str,
        client_mime: str,
        allow_experimental_raster: bool = False,
    ) -> ValidationResult:
        """
        Execute Phase 7 validation and enforce backend inference gating.
        - DICOM inputs and degenerate/corrupt/unsupported files follow strict fail-closed eligibility.
        - Technically valid PNG/JPEG rasters with ScreeningDecision.INDETERMINATE may proceed ONLY
          when allow_experimental_raster=True for research-mode evaluation, preserving UNVERIFIED status.
        """
        val_result = self._pipeline.validate(
            raw_bytes,
            filename_hint=filename_hint,
            client_mime=client_mime,
        )

        research_raster_ok = (
            allow_experimental_raster
            and getattr(self._settings, "allow_experimental_raster_inference", True)
            and is_research_raster_candidate(val_result)
        )

        logger.info(
            "Validation outcome: format=%s status=%s decision=%s eligible=%s research_raster=%s",
            val_result.detected_format,
            getattr(val_result.status, "value", val_result.status),
            getattr(val_result.screening_decision, "value", val_result.screening_decision),
            val_result.is_inference_eligible,
            research_raster_ok,
        )

        if not val_result.is_inference_eligible and not research_raster_ok:
            http_code, err_code = _map_rejection_http_status(val_result)
            reason = val_result.error_message or val_result.screening_reason or "Input rejected by defensive validation."
            raise ValidationRejectionError(
                message=reason,
                error_code=err_code,
                status_code=http_code,
                details={"validation_summary": sanitize_validation_summary(val_result)},
            )

        return val_result

    def validate_only(
        self,
        raw_bytes: bytes,
        filename_hint: str,
        client_mime: str,
    ) -> Dict[str, Any]:
        """
        Execute immutable Phase 7 validation without running DenseNet-121 inference
        or persisting records to MongoDB, returning sanitized stage and eligibility status.
        """
        val_result = self._pipeline.validate(
            raw_bytes,
            filename_hint=filename_hint,
            client_mime=client_mime,
        )

        try:
            summary = sanitize_validation_summary(val_result)
            eligible = bool(val_result.is_inference_eligible)
            research_raster_ok = (
                getattr(self._settings, "allow_experimental_raster_inference", True)
                and is_research_raster_candidate(val_result)
            )
            if eligible:
                err_code = None
                eligibility_status = "ELIGIBLE"
                semantic_eligibility = "METADATA_CONSISTENT"
                inference_mode = "dicom_eligible"
                inference_available = True
                reason = (
                    val_result.screening_reason
                    or "Backend Phase 7 validation confirmed frontal chest radiograph eligibility."
                )
            elif research_raster_ok:
                err_code = None
                eligibility_status = "EXPERIMENTAL_RASTER"
                semantic_eligibility = "UNVERIFIED"
                inference_mode = "experimental_raster"
                inference_available = True
                reason = (
                    "Raster image passed technical validation. Semantic chest-X-ray eligibility "
                    "is not independently verified. Experimental model inference is permitted for "
                    "research purposes only."
                )
            else:
                _, err_code = _map_rejection_http_status(val_result)
                decision = summary.get("screening_decision")
                eligibility_status = (
                    "INDETERMINATE"
                    if err_code == "SCREENING_INDETERMINATE" or decision == "INDETERMINATE"
                    else "REJECTED"
                )
                semantic_eligibility = "REJECTED_OR_INELIGIBLE"
                inference_mode = "blocked"
                inference_available = False
                reason = (
                    val_result.error_message
                    or val_result.screening_reason
                    or "Input rejected by defensive Phase 7 validation."
                )

            logger.info(
                "Pre-check validation: format=%s status=%s decision=%s eligible=%s research_raster=%s",
                val_result.detected_format,
                summary.get("technical_status"),
                summary.get("screening_decision"),
                eligible,
                research_raster_ok,
            )

            return {
                "status": "success",
                "inference_available": inference_available,
                "eligibility_status": eligibility_status,
                "semantic_eligibility": semantic_eligibility,
                "inference_mode": inference_mode,
                "error_code": err_code,
                "reason": reason,
                "validation_summary": summary,
                "privacy_notice": (
                    "Selected DICOM metadata tags are stripped defensively, but pixel-burned "
                    "annotations (names, IDs, dates, facility text) are not detected or removed."
                ),
            }
        finally:
            val_result.canonical_image = None
            val_result.canonical_array = None
