"""
MedVision AI — Phase 7: Stage 7.5 & 7.11 Chest X-Ray Content Screening Engine
Location: src/validation/content_screening.py

Provides semantic content screening and anatomical suitability evaluation for MedVision AI.
Distinguishes technical validity (file readability and format compliance) from clinical domain
compatibility (screening candidate frontal chest radiographs).

Scientific Principles:
1. Separation of Concerns: Technical decoding (Tier 2/3) validates syntax, format, and structure;
   Tier 4 content screening evaluates medical domain compatibility.
2. No Fabricated Claims of Authoritative Verification: Software heuristics and DICOM header tags
   cannot authoritatively verify image pixel contents without an exhaustive, validated semantic
   model. Passing inputs are designated as 'metadata-consistent candidates for a supported frontal
   chest radiograph'.
3. Bounded Degenerate Image Filters: Standard deviation and unique intensity counts operate
   strictly as degenerate-image filters (detecting flat/solid, clipped, or blank synthetic inputs),
   NOT as anatomical or pathological classifiers.
4. Projection Support Boundary: MedVision AI deep learning models are trained exclusively on
   frontal planar views (PA or AP). Lateral projections (LATERAL, LAT, LL, RL) represent authentic
   thoracic anatomy but are clinically and architecturally UNSUPPORTED by the 4-class frontal
   classifier, returning specific code UNSUPPORTED_PROJECTION.
5. Tri-State Screening Decisions:
   - ACCEPT: Metadata-consistent candidate for a supported frontal chest radiograph (verified DICOM metadata).
   - REJECT: Incompatible modality, incompatible anatomical site, unsupported projection (lateral view),
     or degenerate/flat artifact.
   - INDETERMINATE: Technically valid raster image or incomplete metadata where anatomical
     suitability cannot be proven without a validated semantic OOD classifier.
"""

from enum import Enum
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
from PIL import Image

from src.validation.file_validator import (
    ValidationStatus,
    TechnicalStatus,
    ScreeningDecision,
    ValidationErrorCode,
    load_validation_config,
)
from src.validation.image_decoder import DecodedImageResult
from src.validation.dicom_validator import DICOMValidationResult

# Canonical screening decision enum with backward compatibility alias
ScreeningStatus = ScreeningDecision


@dataclass
class ScreeningResult:
    """Structured result returned by Tier 4 Content Screening."""
    screening_status: ScreeningStatus
    screening_method: str                             # e.g. 'deterministic_metadata', 'heuristic_contrast', 'unverified_raster_fallback'
    screening_reason: str                             # Detailed scientific justification
    confidence: Optional[float] = None                # Confidence score if probabilistic method used
    rule_version: str = "1.1.0"
    is_suitable_for_inference: bool = False           # Flag indicating if pipeline permits downstream model evaluation
    error_code: Optional[ValidationErrorCode] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to clean JSON-serializable dictionary."""
        return {
            "screening_status": self.screening_status.value,
            "screening_method": self.screening_method,
            "screening_reason": self.screening_reason,
            "confidence": self.confidence,
            "rule_version": self.rule_version,
            "is_suitable_for_inference": self.is_suitable_for_inference,
            "error_code": self.error_code.value if self.error_code else None,
            "warnings": list(self.warnings),
            "metadata": self.metadata,
        }
        return {
            "screening_status": self.screening_status.value,
            "screening_method": self.screening_method,
            "screening_reason": self.screening_reason,
            "confidence": self.confidence,
            "rule_version": self.rule_version,
            "is_suitable_for_inference": self.is_suitable_for_inference,
            "warnings": list(self.warnings),
            "metadata": self.metadata,
        }


class CXRContentScreening:
    """
    Tier 4: Defensive content screening engine.
    Screens technical image inputs for medical domain suitability before model inference.
    """

    def __init__(self, config_or_path: Optional[Union[Dict[str, Any], str, Path]] = None):
        """Initialize CXRContentScreening with rules from YAML configuration."""
        if config_or_path is None or isinstance(config_or_path, (str, Path)):
            self.config = load_validation_config(config_or_path)
        else:
            self.config = config_or_path

        val_cfg = self.config.get("validation", self.config)
        screen_cfg = val_cfg.get("content_screening", {})
        sec_cfg = val_cfg.get("security", {})

        self.min_intensity_std = float(screen_cfg.get("min_intensity_std", 1.0))
        self.min_unique_intensities = int(screen_cfg.get("min_unique_intensities", 5))

        self.allowed_modalities = set(screen_cfg.get("allowed_modalities", ["CR", "DX", "RG"]))
        self.rejected_modalities = set(screen_cfg.get("rejected_modalities", ["CT", "MR", "MRI", "US", "NM", "PT", "XA"]))

        self.allowed_body_parts = set(screen_cfg.get("allowed_body_parts", ["CHEST", "THORAX"]))
        self.rejected_body_parts = set(screen_cfg.get("rejected_body_parts", [
            "HEAD", "BRAIN", "SKULL", "KNEE", "HAND", "FOOT", "PELVIS", "ABDOMEN", "SPINE", "ANKLE", "WRIST"
        ]))

        self.allowed_view_positions = set(screen_cfg.get("allowed_view_positions", ["PA", "AP"]))
        self.rejected_view_positions = set(screen_cfg.get("rejected_view_positions", ["LATERAL", "LAT", "LL", "RL"]))

        # Security policy on whether indeterminate inputs may proceed to inference
        self.allow_indeterminate_to_inference = bool(sec_cfg.get("allow_indeterminate_to_inference", False))

    def screen(
        self,
        image_input: Union[Image.Image, np.ndarray, DecodedImageResult, DICOMValidationResult],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ScreeningResult:
        """
        Evaluate image input and metadata for thoracic radiography suitability.

        Args:
            image_input: Decoded image result, DICOM result, PIL Image, or NumPy ndarray.
            metadata: Optional dictionary containing clinical or acquisition metadata.

        Returns:
            ScreeningResult with decision (ACCEPT, REJECT, INDETERMINATE), reason, and warnings.
        """
        warn_list: List[str] = []
        arr: np.ndarray
        meta: Dict[str, Any] = {}

        # 1. Unpack input representations
        if isinstance(image_input, DecodedImageResult):
            if not image_input.is_valid or image_input.array is None:
                return ScreeningResult(
                    screening_status=ScreeningStatus.REJECT,
                    screening_method="input_validity_check",
                    screening_reason="Cannot screen content of an invalid or un-decoded image result.",
                    is_suitable_for_inference=False,
                    warnings=image_input.warnings,
                )
            arr = image_input.array
            meta = dict(image_input.metadata)
            warn_list.extend(image_input.warnings)

        elif isinstance(image_input, DICOMValidationResult):
            if not image_input.is_valid or image_input.array is None:
                return ScreeningResult(
                    screening_status=ScreeningStatus.REJECT,
                    screening_method="input_validity_check",
                    screening_reason="Cannot screen content of an invalid or un-decoded DICOM result.",
                    is_suitable_for_inference=False,
                    warnings=image_input.warnings,
                )
            arr = image_input.array
            meta = dict(image_input.metadata)
            if image_input.modality:
                meta["modality"] = image_input.modality
            if image_input.body_part_examined:
                meta["body_part_examined"] = image_input.body_part_examined
            if image_input.view_position:
                meta["view_position"] = image_input.view_position
            warn_list.extend(image_input.warnings)

        elif isinstance(image_input, Image.Image):
            arr = np.asarray(image_input)
            meta = dict(metadata or {})

        elif isinstance(image_input, np.ndarray):
            arr = image_input
            meta = dict(metadata or {})

        else:
            return ScreeningResult(
                screening_status=ScreeningStatus.REJECT,
                screening_method="input_type_check",
                screening_reason=f"Unsupported input type for screening: {type(image_input).__name__}",
                is_suitable_for_inference=False,
            )

        # Merge additional explicit metadata if passed
        if metadata:
            meta.update(metadata)

        # 2. Heuristic Contrast & Dynamic Range Check (Degenerate Image Filter)
        # Check standard deviation across grayscale representation to filter out flat/blank inputs
        if arr.ndim == 3:
            gray = arr.mean(axis=2)
        else:
            gray = arr

        std_dev = float(np.std(gray))
        step_y = max(1, gray.shape[0] // 100)
        step_x = max(1, gray.shape[1] // 100)
        unique_count = int(len(np.unique(gray[::step_y, ::step_x])))  # Uniform full-frame sample for speed

        if std_dev < self.min_intensity_std:
            return ScreeningResult(
                screening_status=ScreeningStatus.REJECT,
                screening_method="heuristic_dynamic_range",
                screening_reason=(
                    f"Degenerate dynamic range detected (std_dev={std_dev:.3f} < {self.min_intensity_std}). "
                    "Image is flat/blank and does not contain valid anatomical information. "
                    "(Filtered by degenerate image detector; not an anatomical classifier)."
                ),
                error_code=ValidationErrorCode.DEGENERATE_IMAGE,
                is_suitable_for_inference=False,
                warnings=warn_list,
                metadata={"std_dev": round(std_dev, 4), "unique_pixel_sample": unique_count},
            )

        if unique_count < self.min_unique_intensities:
            return ScreeningResult(
                screening_status=ScreeningStatus.REJECT,
                screening_method="heuristic_dynamic_range",
                screening_reason=(
                    f"Severely quantized or synthetic image detected (unique sample values={unique_count} < {self.min_unique_intensities}). "
                    "Cannot represent an authentic radiological exposure. "
                    "(Filtered by degenerate image detector; not an anatomical classifier)."
                ),
                error_code=ValidationErrorCode.DEGENERATE_IMAGE,
                is_suitable_for_inference=False,
                warnings=warn_list,
                metadata={"std_dev": round(std_dev, 4), "unique_pixel_sample": unique_count},
            )

        # 3. Deterministic DICOM Metadata Screening
        modality = str(meta.get("modality", "")).upper().strip()
        body_part = str(meta.get("body_part_examined", "")).upper().strip()
        view_pos = str(meta.get("view_position", "")).upper().strip()

        # 3A. Reject incompatible modalities
        if modality and modality in self.rejected_modalities:
            return ScreeningResult(
                screening_status=ScreeningStatus.REJECT,
                screening_method="deterministic_metadata_modality",
                screening_reason=(
                    f"Incompatible imaging modality detected: '{modality}'. "
                    "MedVision AI is strictly validated for planar projection radiographs (CR/DX/RG), "
                    "not cross-sectional or nuclear scans."
                ),
                error_code=ValidationErrorCode.INCOMPATIBLE_MODALITY,
                is_suitable_for_inference=False,
                warnings=warn_list,
                metadata=meta,
            )

        # 3B. Reject incompatible body parts
        if body_part and body_part in self.rejected_body_parts:
            return ScreeningResult(
                screening_status=ScreeningStatus.REJECT,
                screening_method="deterministic_metadata_anatomy",
                screening_reason=(
                    f"Incompatible anatomical site detected: '{body_part}'. "
                    "MedVision AI disease detection models are trained exclusively on chest radiographs."
                ),
                error_code=ValidationErrorCode.INCOMPATIBLE_ANATOMY,
                is_suitable_for_inference=False,
                warnings=warn_list,
                metadata=meta,
            )

        # 3C. Reject unsupported projections (e.g. Lateral view: LATERAL, LAT, LL, RL)
        if view_pos and view_pos in self.rejected_view_positions:
            return ScreeningResult(
                screening_status=ScreeningStatus.REJECT,
                screening_method="deterministic_metadata_projection",
                screening_reason=(
                    f"Unsupported radiographic projection detected: '{view_pos}'. "
                    "MedVision AI models are trained exclusively on frontal (PA or AP) view chest radiographs; "
                    "lateral projections (LATERAL, LAT, LL, RL) are unsupported."
                ),
                error_code=ValidationErrorCode.UNSUPPORTED_PROJECTION,
                is_suitable_for_inference=False,
                warnings=warn_list,
                metadata=meta,
            )

        # 3D. Metadata-Consistent Candidate Acceptance
        has_allowed_modality = modality in self.allowed_modalities
        has_allowed_body_part = body_part in self.allowed_body_parts
        has_allowed_view = view_pos in self.allowed_view_positions

        if has_allowed_modality and has_allowed_body_part and has_allowed_view:
            return ScreeningResult(
                screening_status=ScreeningStatus.ACCEPT,
                screening_method="deterministic_metadata_clinical",
                screening_reason=(
                    f"Metadata-consistent candidate for a supported frontal chest radiograph "
                    f"(Modality='{modality}', BodyPart='{body_part}', ViewPosition='{view_pos}')."
                ),
                confidence=1.0,
                is_suitable_for_inference=True,
                warnings=warn_list,
                metadata=meta,
            )

        if has_allowed_modality and (has_allowed_body_part or not body_part) and (has_allowed_view or not view_pos):
            # Modality is verified, but body part or view position is unstated in metadata
            warn_list.append(
                f"Modality is '{modality}', but BodyPart ('{body_part or 'UNSPECIFIED'}') "
                f"or ViewPosition ('{view_pos or 'UNSPECIFIED'}') is incomplete or unspecified."
            )
        elif view_pos and view_pos not in self.allowed_view_positions:
            warn_list.append(
                f"Unrecognized radiographic projection '{view_pos}' cannot be verified as frontal PA/AP."
            )

        # 4. Raster Uploads & Unverified Domain Fallback -> INDETERMINATE
        # For standard raster images (PNG, JPEG) or DICOMs without conclusive anatomical headers:
        # We explicitly return INDETERMINATE because no validated semantic OOD model exists.
        warn_list.append(
            "Educational/Research Prototype Notice: Input lacks verified anatomical metadata. "
            "Because no validated semantic out-of-distribution classifier exists in the repository, "
            "anatomical suitability as a chest radiograph cannot be mathematically guaranteed."
        )

        reason = (
            "Input passed technical format and dynamic range checks, but anatomical domain suitability "
            "as a frontal chest radiograph is INDETERMINATE due to absence of an authoritative semantic OOD classifier."
        )

        return ScreeningResult(
            screening_status=ScreeningStatus.INDETERMINATE,
            screening_method="unverified_raster_fallback",
            screening_reason=reason,
            confidence=None,
            is_suitable_for_inference=self.allow_indeterminate_to_inference,
            warnings=warn_list,
            metadata=meta,
        )

