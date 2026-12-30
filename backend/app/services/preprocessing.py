"""
MedVision AI — Phase 8: Canonical Phase 2 Preprocessing Service
Location: backend/app/services/preprocessing.py

Constructs the exact deterministic Phase 2 DenseNet-121 evaluation transform:
- RGB canonical image (guaranteed by Phase 7)
- Resize to 224x224 (bilinear)
- ToTensor() scaling to [0.0, 1.0]
- Normalize(mean=[0.50591, 0.50591, 0.50591], std=[0.25116, 0.25116, 0.25116]) strictly ONCE

Explicitly prohibits ImageNet normalization and training augmentations.
"""

from typing import Any
import torch

from backend.app.core.config import Settings
from ml.data.transforms import get_eval_transforms
from src.validation.pipeline import (
    InferenceEligibilityError,
    ScreeningDecision,
    ValidationPipeline,
    ValidationResult,
)


def build_canonical_phase2_eval_transform(settings: Settings) -> Any:
    """
    Build deterministic Phase 2 DenseNet-121 evaluation transform using canonical
    training-set statistics (mean=0.50591, std=0.25116 across RGB channels).
    """
    return get_eval_transforms(
        img_size=settings.input_size,
        mean=list(settings.phase2_norm_mean),
        std=list(settings.phase2_norm_std),
    )


def convert_eligible_to_model_tensor(
    pipeline: ValidationPipeline,
    validation_result: ValidationResult,
    settings: Settings,
) -> torch.Tensor:
    """
    Convert an inference-eligible ValidationResult into a [1, 3, 224, 224] FloatTensor
    normalized strictly once using canonical Phase 2 training statistics.
    Never calls default to_model_tensor() without eval_transforms.
    """
    eval_transform = build_canonical_phase2_eval_transform(settings)
    tensor = pipeline.to_model_tensor(validation_result, eval_transforms=eval_transform)

    expected_shape = (1, 3, settings.input_size, settings.input_size)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"Expected preprocessed tensor shape {expected_shape}, got {tuple(tensor.shape)}")
    if tensor.dtype != torch.float32:
        raise TypeError(f"Expected float32 preprocessed tensor, got {tensor.dtype}")
    if not torch.isfinite(tensor).all():
        raise ValueError("Preprocessed model tensor contains non-finite values.")

    return tensor


def convert_validated_to_model_tensor(
    pipeline: ValidationPipeline,
    validation_result: ValidationResult,
    settings: Settings,
    allow_experimental_raster: bool = False,
) -> torch.Tensor:
    """
    Convert either a strictly eligible ValidationResult OR a technically valid PNG/JPEG
    experimental research candidate into a [1, 3, 224, 224] FloatTensor using the
    exact canonical Phase 2 preprocessing transform applied strictly once.
    """
    if validation_result.is_inference_eligible:
        return convert_eligible_to_model_tensor(
            pipeline=pipeline,
            validation_result=validation_result,
            settings=settings,
        )

    is_valid_research_raster = (
        allow_experimental_raster
        and getattr(validation_result, "detected_format", None) in ("png", "jpeg")
        and bool(validation_result.is_valid)
        and validation_result.canonical_image is not None
        and validation_result.screening_decision == ScreeningDecision.INDETERMINATE
    )
    if not is_valid_research_raster:
        raise InferenceEligibilityError(
            "Input is ineligible for deep learning preprocessing under backend validation policy."
        )

    eval_transform = build_canonical_phase2_eval_transform(settings)
    tensor = eval_transform(validation_result.canonical_image)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)

    expected_shape = (1, 3, settings.input_size, settings.input_size)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"Expected preprocessed tensor shape {expected_shape}, got {tuple(tensor.shape)}")
    if tensor.dtype != torch.float32:
        raise TypeError(f"Expected float32 preprocessed tensor, got {tensor.dtype}")
    if not torch.isfinite(tensor).all():
        raise ValueError("Preprocessed model tensor contains non-finite values.")

    return tensor
