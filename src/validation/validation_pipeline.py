"""
MedVision AI — Phase 7: Stage 7.6 Central Validation Pipeline Orchestrator
Location: src/validation/validation_pipeline.py

Integrates all four validation tiers into a unified, secure, defensive pipeline:
- Tier 1: File-Level Validation (file_validator.py)
- Tier 2: Raster Image Decoding & Canonicalization (image_decoder.py)
- Tier 3: Medical DICOM Validation & De-Identification (dicom_validator.py)
- Tier 4: Chest X-Ray Content Screening (content_screening.py)

Responsibilities:
1. Orchestrates sequential validation from raw untrusted input to canonical image.
2. Enforces defensive fail-fast security policies.
3. Synthesizes technical validity with medical domain screening.
4. Produces a standardized, JSON-serializable ValidationResult object.
5. Provides a clean bridge to the Phase 2 evaluation transforms (to_model_tensor)
   while guaranteeing that dataset-specific normalization is never applied prematurely.
"""

import io
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
import torch
from PIL import Image

from enum import Enum
from src.validation.file_validator import (
    FileValidator,
    FileValidationResult,
    ValidationStatus,
    TechnicalStatus,
    ScreeningDecision,
    ValidationStage,
    ValidationErrorCode,
    load_validation_config,
)
from src.validation.image_decoder import (
    ImageDecoder,
    DecodedImageResult,
)
from src.validation.dicom_validator import (
    DICOMValidator,
    DICOMValidationResult,
)
from src.validation.content_screening import (
    CXRContentScreening,
    ScreeningStatus,
    ScreeningResult,
)


class InferenceEligibilityError(ValueError):
    """
    Security exception raised when an input fails technical validity
    or content screening criteria required for model inference.
    Inherits from ValueError for seamless backward compatibility.
    """
    pass


class StatusCompatibilityWrapper(str):
    """
    Deprecated compatibility wrapper. ValidationStatus is used directly
    to ensure strict decoupling from ScreeningDecision.
    """
    def __new__(cls, status_val, screening_decision=None):
        raw_val = status_val.value if hasattr(status_val, "value") else str(status_val)
        return str.__new__(cls, raw_val)

    @property
    def value(self) -> str:
        return str(self)


class ValidationResult:
    """
    Master structured output produced by the central validation pipeline.
    Decouples syntactic technical validation status from semantic medical screening decision.
    """

    def __init__(
        self,
        is_valid: Optional[bool] = None,
        status: Union[ValidationStatus, str] = ValidationStatus.VALID,
        validation_stage: ValidationStage = ValidationStage.PIPELINE_COMPLETE,
        detected_format: Optional[str] = None,
        detected_mime: Optional[str] = None,
        file_size_bytes: int = 0,
        file_name: str = "",
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
        image_mode: Optional[str] = None,
        canonical_image: Optional[Image.Image] = None,
        canonical_array: Optional[np.ndarray] = None,
        is_suitable_for_inference: Optional[bool] = None,
        screening_status: Optional[str] = None,
        screening_decision: Optional[Union[ScreeningDecision, str]] = None,
        screening_reason: Optional[str] = None,
        error_code: Optional[ValidationErrorCode] = None,
        error_message: Optional[str] = None,
        warnings: Optional[List[str]] = None,
        errors: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        declared_extension: Optional[str] = None,
        declared_mime_type: Optional[str] = None,
        detected_mime_type: Optional[str] = None,
        signature_valid: bool = False,
        decoder_supported: bool = False,
        parser_valid: Optional[bool] = None,
        evidence_warnings: Optional[List[str]] = None,
    ):
        self.validation_stage = validation_stage
        self.detected_format = detected_format
        self.detected_mime = detected_mime
        self.file_size_bytes = file_size_bytes
        self.file_name = file_name
        self.image_width = image_width
        self.image_height = image_height
        self.image_mode = image_mode
        self.canonical_image = canonical_image
        self.canonical_array = canonical_array
        self.screening_reason = screening_reason
        self.error_code = error_code
        self.warnings: List[str] = list(warnings) if warnings is not None else []
        self._errors: List[str] = list(errors) if errors is not None else []
        if error_message and error_message not in self._errors:
            self._errors.insert(0, error_message)
        self.metadata: Dict[str, Any] = dict(metadata) if metadata is not None else {}

        # Stage 7.16 Independent evidence fields
        self.declared_extension = declared_extension
        self.declared_mime_type = declared_mime_type
        self.detected_mime_type = detected_mime_type or self.detected_mime
        self.signature_valid = signature_valid
        self.decoder_supported = decoder_supported
        self.parser_valid = parser_valid
        self.evidence_warnings: List[str] = list(evidence_warnings) if evidence_warnings is not None else []

        # Harmonize screening decision and screening status
        if screening_decision is not None:
            self.screening_decision = (
                screening_decision
                if isinstance(screening_decision, ScreeningDecision)
                else ScreeningDecision(str(screening_decision))
            )
            self.screening_status = self.screening_decision.value
        elif screening_status is not None:
            self.screening_status = str(screening_status)
            try:
                self.screening_decision = ScreeningDecision(screening_status)
            except (ValueError, KeyError):
                self.screening_decision = None
        else:
            self.screening_decision = None
            self.screening_status = None

        # Technical status is strictly ValidationStatus
        self.status: ValidationStatus = (
            status if isinstance(status, ValidationStatus) else ValidationStatus(str(status))
        )

        # Harmonize is_valid
        if is_valid is not None:
            self._is_valid = bool(is_valid)
        else:
            self._is_valid = self.status in (ValidationStatus.VALID, ValidationStatus.WARNING)

        # Harmonize inference suitability
        self._is_suitable_override = is_suitable_for_inference

    @property
    def is_valid(self) -> bool:
        """Technical syntactic validity. True if status is VALID or WARNING."""
        if self._is_valid is not None:
            return self._is_valid
        return str(self.status) in (ValidationStatus.VALID.value, ValidationStatus.WARNING.value)

    @is_valid.setter
    def is_valid(self, val: bool) -> None:
        self._is_valid = bool(val)

    @property
    def is_inference_eligible(self) -> bool:
        """
        Inference eligibility policy:
        Returns True if and only if input is technically valid AND screening decision is ACCEPT.
        """
        if not self.is_valid:
            return False
        return self.screening_decision == ScreeningDecision.ACCEPT

    @property
    def is_suitable_for_inference(self) -> bool:
        if self._is_suitable_override is not None:
            return self._is_suitable_override
        return self.is_inference_eligible

    @is_suitable_for_inference.setter
    def is_suitable_for_inference(self, val: Optional[bool]) -> None:
        self._is_suitable_override = val

    @property
    def error_message(self) -> Optional[str]:
        return self._errors[0] if self._errors else None

    @error_message.setter
    def error_message(self, val: Optional[str]) -> None:
        if val:
            if val not in self._errors:
                self._errors.insert(0, val)
        elif self._errors:
            self._errors.pop(0)

    @property
    def errors(self) -> List[str]:
        return list(self._errors)

    @errors.setter
    def errors(self, val: List[str]) -> None:
        self._errors = list(val)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to clean JSON-serializable dictionary."""
        status_val = self.status.value if hasattr(self.status, "value") else str(self.status)
        stage_val = self.validation_stage.value if hasattr(self.validation_stage, "value") else str(self.validation_stage)
        decision_val = (
            self.screening_decision.value
            if isinstance(self.screening_decision, Enum)
            else (str(self.screening_decision) if self.screening_decision else None)
        )
        return {
            "is_valid": self.is_valid,
            "status": status_val,
            "validation_stage": stage_val,
            "detected_format": self.detected_format,
            "detected_mime": self.detected_mime,
            "detected_mime_type": self.detected_mime_type or self.detected_mime,
            "declared_extension": self.declared_extension,
            "declared_mime_type": self.declared_mime_type,
            "signature_valid": self.signature_valid,
            "decoder_supported": self.decoder_supported,
            "parser_valid": self.parser_valid,
            "file_size_bytes": self.file_size_bytes,
            "file_name": self.file_name,
            "image_dimensions": {"width": self.image_width, "height": self.image_height} if self.image_width else None,
            "image_mode": self.image_mode,
            "is_suitable_for_inference": self.is_suitable_for_inference,
            "is_inference_eligible": self.is_inference_eligible,
            "screening_status": self.screening_status,
            "screening_decision": decision_val,
            "screening_reason": self.screening_reason,
            "error_code": self.error_code.value if hasattr(self.error_code, "value") else (str(self.error_code) if self.error_code else None),
            "error_message": self.error_message,
            "warnings": list(self.warnings),
            "evidence_warnings": list(self.evidence_warnings),
            "errors": list(self.errors),
            "metadata": self.metadata,
        }


class ValidationPipeline:
    """
    Central orchestrator for defensive input validation, decoding, and screening.
    """

    def __init__(self, config_or_path: Optional[Union[Dict[str, Any], str, Path]] = None):
        """Initialize pipeline tiers with shared configuration."""
        if config_or_path is None or isinstance(config_or_path, (str, Path)):
            self.config = load_validation_config(config_or_path)
        else:
            self.config = config_or_path

        val_cfg = self.config.get("validation", self.config)
        sec_cfg = val_cfg.get("security", {})

        self.file_validator = FileValidator(self.config)
        self.image_decoder = ImageDecoder(self.config)
        self.dicom_validator = DICOMValidator(self.config)
        self.content_screening = CXRContentScreening(self.config)

        self.allow_indeterminate_to_inference = bool(sec_cfg.get("allow_indeterminate_to_inference", False))

    def validate(
        self,
        input_source: Union[str, Path, bytes, io.BytesIO],
        filename_hint: Optional[str] = None,
        client_mime: Optional[str] = None,
    ) -> ValidationResult:
        """
        Execute end-to-end multi-tier defensive validation pipeline on untrusted input.

        Args:
            input_source: File path, raw bytes, or BytesIO buffer.
            filename_hint: Optional original filename provided by client.
            client_mime: Optional Content-Type header provided by client.

        Returns:
            ValidationResult with canonical RGB image and structured diagnostics.
        """
        all_warnings: List[str] = []

        # ----------------------------------------------------------------------
        # TIER 1: File-Level Validation
        # ----------------------------------------------------------------------
        file_res: FileValidationResult = self.file_validator.validate_file(
            input_source,
            file_name=filename_hint,
            client_mime=client_mime,
        )

        all_warnings.extend(file_res.warnings)
        decl_ext = file_res.declared_extension
        decl_mime = file_res.declared_mime_type
        det_mime = file_res.detected_mime_type or file_res.detected_mime
        sig_valid = file_res.signature_valid
        dec_supported = file_res.decoder_supported
        ev_warnings = list(file_res.evidence_warnings)

        if not file_res.is_valid:
            return ValidationResult(
                is_valid=False,
                status=file_res.status,
                validation_stage=ValidationStage.FILE_VALIDATION,
                detected_format=file_res.detected_format,
                detected_mime=file_res.detected_mime,
                file_size_bytes=file_res.file_size_bytes,
                file_name=file_res.file_name,
                error_code=file_res.error_code,
                error_message=file_res.error_message,
                warnings=all_warnings,
                is_suitable_for_inference=False,
                declared_extension=decl_ext,
                declared_mime_type=decl_mime,
                detected_mime_type=det_mime,
                signature_valid=sig_valid,
                decoder_supported=dec_supported,
                parser_valid=None,
                evidence_warnings=ev_warnings,
            )

        detected_format = file_res.detected_format
        file_size = file_res.file_size_bytes
        file_name = file_res.file_name

        canonical_img: Optional[Image.Image] = None
        canonical_arr: Optional[np.ndarray] = None
        img_w: Optional[int] = None
        img_h: Optional[int] = None
        active_meta: Dict[str, Any] = {}

        # ----------------------------------------------------------------------
        # TIER 2 & 3: Format Dispatch & Canonical Decoding
        # ----------------------------------------------------------------------
        if detected_format in ("png", "jpeg"):
            dec_res: DecodedImageResult = self.image_decoder.decode(input_source, file_result=file_res)
            all_warnings.extend(dec_res.warnings)

            if not dec_res.is_valid:
                return ValidationResult(
                    is_valid=False,
                    status=dec_res.status,
                    validation_stage=ValidationStage.IMAGE_DECODING,
                    detected_format=detected_format,
                    detected_mime=file_res.detected_mime,
                    file_size_bytes=file_size,
                    file_name=file_name,
                    image_width=dec_res.original_dimensions[0] if dec_res.original_dimensions else None,
                    image_height=dec_res.original_dimensions[1] if dec_res.original_dimensions else None,
                    image_mode=dec_res.original_mode,
                    error_code=dec_res.error_code,
                    error_message=dec_res.error_message,
                    warnings=all_warnings,
                    is_suitable_for_inference=False,
                    declared_extension=decl_ext,
                    declared_mime_type=decl_mime,
                    detected_mime_type=det_mime,
                    signature_valid=sig_valid,
                    decoder_supported=dec_supported,
                    parser_valid=False,
                    evidence_warnings=ev_warnings,
                )

            canonical_img = dec_res.image
            canonical_arr = dec_res.array
            img_w, img_h = dec_res.canonical_dimensions
            active_meta = dict(dec_res.metadata)

        elif detected_format == "dicom":
            dcm_res: DICOMValidationResult = self.dicom_validator.validate_and_decode(input_source, file_result=file_res)
            all_warnings.extend(dcm_res.warnings)

            if not dcm_res.is_valid:
                return ValidationResult(
                    is_valid=False,
                    status=dcm_res.status,
                    validation_stage=ValidationStage.DICOM_VALIDATION,
                    detected_format=detected_format,
                    detected_mime=file_res.detected_mime,
                    file_size_bytes=file_size,
                    file_name=file_name,
                    image_width=dcm_res.columns,
                    image_height=dcm_res.rows,
                    error_code=dcm_res.error_code,
                    error_message=dcm_res.error_message,
                    warnings=all_warnings,
                    is_suitable_for_inference=False,
                    declared_extension=decl_ext,
                    declared_mime_type=decl_mime,
                    detected_mime_type=det_mime,
                    signature_valid=sig_valid,
                    decoder_supported=dec_supported,
                    parser_valid=False,
                    evidence_warnings=ev_warnings,
                )

            canonical_img = dcm_res.image
            canonical_arr = dcm_res.array
            img_w = dcm_res.columns
            img_h = dcm_res.rows
            active_meta = dict(dcm_res.metadata)

        else:
            return ValidationResult(
                is_valid=False,
                status=ValidationStatus.UNSUPPORTED,
                validation_stage=ValidationStage.FILE_VALIDATION,
                detected_format=detected_format,
                file_size_bytes=file_size,
                file_name=file_name,
                error_code=ValidationErrorCode.UNSUPPORTED_FORMAT,
                error_message=f"Unsupported format '{detected_format}' cannot be dispatched to decoder.",
                warnings=all_warnings,
                is_suitable_for_inference=False,
                declared_extension=decl_ext,
                declared_mime_type=decl_mime,
                detected_mime_type=det_mime,
                signature_valid=sig_valid,
                decoder_supported=dec_supported,
                parser_valid=False,
                evidence_warnings=ev_warnings,
            )

        # ----------------------------------------------------------------------
        # TIER 4: Content Screening & Suitability Evaluation
        # ----------------------------------------------------------------------
        screen_res: ScreeningResult = self.content_screening.screen(canonical_arr, metadata=active_meta)
        all_warnings.extend(screen_res.warnings)

        active_meta["screening_method"] = screen_res.screening_method
        if screen_res.confidence is not None:
            active_meta["screening_confidence"] = screen_res.confidence

        if screen_res.screening_status == ScreeningStatus.REJECT:
            return ValidationResult(
                is_valid=False,
                status=ValidationStatus.REJECTED,
                validation_stage=ValidationStage.CONTENT_SCREENING,
                detected_format=detected_format,
                detected_mime=file_res.detected_mime,
                file_size_bytes=file_size,
                file_name=file_name,
                image_width=img_w,
                image_height=img_h,
                image_mode="RGB",
                canonical_image=canonical_img,
                canonical_array=canonical_arr,
                is_suitable_for_inference=False,
                screening_status=ScreeningStatus.REJECT.value,
                screening_decision=ScreeningDecision.REJECT,
                screening_reason=screen_res.screening_reason,
                error_code=screen_res.error_code or ValidationErrorCode.SCREENING_REJECTED,
                error_message=screen_res.screening_reason,
                warnings=all_warnings,
                errors=[screen_res.screening_reason] if screen_res.screening_reason else [],
                metadata=active_meta,
                declared_extension=decl_ext,
                declared_mime_type=decl_mime,
                detected_mime_type=det_mime,
                signature_valid=sig_valid,
                decoder_supported=dec_supported,
                parser_valid=True,
                evidence_warnings=ev_warnings,
            )

        elif screen_res.screening_status == ScreeningStatus.ACCEPT:
            return ValidationResult(
                is_valid=True,
                status=ValidationStatus.VALID,
                validation_stage=ValidationStage.PIPELINE_COMPLETE,
                detected_format=detected_format,
                detected_mime=file_res.detected_mime,
                file_size_bytes=file_size,
                file_name=file_name,
                image_width=img_w,
                image_height=img_h,
                image_mode="RGB",
                canonical_image=canonical_img,
                canonical_array=canonical_arr,
                is_suitable_for_inference=True,
                screening_status=ScreeningStatus.ACCEPT.value,
                screening_decision=ScreeningDecision.ACCEPT,
                screening_reason=screen_res.screening_reason,
                warnings=all_warnings,
                errors=[],
                metadata=active_meta,
                declared_extension=decl_ext,
                declared_mime_type=decl_mime,
                detected_mime_type=det_mime,
                signature_valid=sig_valid,
                decoder_supported=dec_supported,
                parser_valid=True,
                evidence_warnings=ev_warnings,
            )

        else:  # ScreeningStatus.INDETERMINATE
            # Permitted to inference only if security policy explicitly allows it
            is_suitable = screen_res.is_suitable_for_inference
            return ValidationResult(
                is_valid=True,
                status=ValidationStatus.VALID,
                validation_stage=ValidationStage.PIPELINE_COMPLETE,
                detected_format=detected_format,
                detected_mime=file_res.detected_mime,
                file_size_bytes=file_size,
                file_name=file_name,
                image_width=img_w,
                image_height=img_h,
                image_mode="RGB",
                canonical_image=canonical_img,
                canonical_array=canonical_arr,
                is_suitable_for_inference=is_suitable,
                screening_status=ScreeningStatus.INDETERMINATE.value,
                screening_decision=ScreeningDecision.INDETERMINATE,
                screening_reason=screen_res.screening_reason,
                error_code=None,
                error_message=None,
                warnings=all_warnings,
                errors=[],
                metadata=active_meta,
                declared_extension=decl_ext,
                declared_mime_type=decl_mime,
                detected_mime_type=det_mime,
                signature_valid=sig_valid,
                decoder_supported=dec_supported,
                parser_valid=True,
                evidence_warnings=ev_warnings,
            )

    def to_model_tensor(
        self,
        val_result: ValidationResult,
        eval_transforms: Optional[Any] = None,
    ) -> torch.Tensor:
        """
        Converts an inference-eligible canonical image into a model input tensor [1, 3, 224, 224]
        using the provided evaluation transform.
        Enforces strict fail-closed security: rejects any input where is_inference_eligible is False.

        If no transform is supplied (eval_transforms is None), the default evaluation transform
        (ml.data.transforms.get_eval_transforms(img_size=224)) resizes the image to 224x224 and
        converts it to a floating-point tensor scaled to [0.0, 1.0], without applying ImageNet
        normalization or Phase 2 dataset-specific normalization. Model inference callers (e.g.,
        FastAPI backend inference for DenseNet-121) must explicitly provide the canonical Phase 2
        deterministic evaluation transform with RGB, resize to 224x224, mean=[0.50591, 0.50591, 0.50591],
        and std=[0.25116, 0.25116, 0.25116].

        Args:
            val_result: Successful ValidationResult containing canonical_image.
            eval_transforms: Optional torchvision transforms. If None, uses default
                get_eval_transforms(img_size=224) ([0.0, 1.0] scaling without Normalize).

        Returns:
            torch.Tensor with shape [1, 3, 224, 224] (float32 in [0.0, 1.0] by default,
            or normalized according to the caller-supplied eval_transforms).

        Raises:
            InferenceEligibilityError: If input is technically invalid or not accepted for model inference.
        """
        if not val_result.is_valid or val_result.canonical_image is None:
            status_str = val_result.status.value if hasattr(val_result.status, "value") else str(val_result.status)
            raise InferenceEligibilityError(f"Cannot generate model tensor from invalid result (Status: {status_str}).")

        if not val_result.is_inference_eligible:
            raise InferenceEligibilityError(
                f"Image input is ineligible for deep learning model inference under fail-closed security policy "
                f"(Screening Status: {val_result.screening_status}, Decision: {val_result.screening_decision}, "
                f"Reason: {val_result.screening_reason})."
            )

        if eval_transforms is None:
            from ml.data.transforms import get_eval_transforms
            eval_transforms = get_eval_transforms(img_size=224)

        # Apply evaluation transform (default: Resize(224) -> ToTensor() in [0.0, 1.0];
        # Normalize(mean, std) is only applied if supplied via eval_transforms)
        tensor = eval_transforms(val_result.canonical_image)

        # Ensure batch dimension [1, 3, 224, 224]
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        return tensor
