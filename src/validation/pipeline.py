"""
MedVision AI — Validation Pipeline Canonical Interface & Compatibility Module
Location: src/validation/pipeline.py

Re-exports ValidationPipeline, ValidationResult, and core validation types
from src.validation.validation_pipeline for canonical naming and backward compatibility.
"""

from src.validation.validation_pipeline import (
    ValidationPipeline,
    ValidationResult,
    InferenceEligibilityError,
    StatusCompatibilityWrapper,
)
from src.validation.file_validator import (
    ValidationStatus,
    TechnicalStatus,
    ScreeningDecision,
    ValidationStage,
    ValidationErrorCode,
    FileValidator,
    FileValidationResult,
    load_validation_config,
)
from src.validation.content_screening import (
    ScreeningStatus,
    CXRContentScreening,
    ScreeningResult,
)
from src.validation.image_decoder import (
    ImageDecoder,
    DecodedImageResult,
)
from src.validation.dicom_validator import (
    DICOMValidator,
    DICOMValidationResult,
    PHI_TAGS_TO_STRIP,
)

__all__ = [
    "ValidationPipeline",
    "ValidationResult",
    "InferenceEligibilityError",
    "StatusCompatibilityWrapper",
    "ValidationStatus",
    "TechnicalStatus",
    "ScreeningDecision",
    "ScreeningStatus",
    "ValidationStage",
    "ValidationErrorCode",
    "FileValidator",
    "FileValidationResult",
    "ImageDecoder",
    "DecodedImageResult",
    "DICOMValidator",
    "DICOMValidationResult",
    "PHI_TAGS_TO_STRIP",
    "CXRContentScreening",
    "ScreeningResult",
    "load_validation_config",
]

