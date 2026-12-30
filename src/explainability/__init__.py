"""
MedVision AI — Explainable AI (XAI) Package
Provides interpretability and visual explanation tools for thoracic pathology models.
"""

from src.explainability.gradcam import (
    DenseNetGradCAM,
    GradCAMResult,
    load_frozen_densenet_for_gradcam,
    TARGET_CLASSES
)

__all__ = [
    "DenseNetGradCAM",
    "GradCAMResult",
    "load_frozen_densenet_for_gradcam",
    "TARGET_CLASSES"
]

