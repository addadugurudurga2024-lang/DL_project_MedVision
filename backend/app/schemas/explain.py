"""
Grad-CAM explainability API schemas.
Location: backend/app/schemas/explain.py
"""

from pydantic import BaseModel

from backend.app.schemas.analysis import ImageDimensionsSchema, ValidationSummarySchema


class GradCAMStatisticsSchema(BaseModel):
    cam_min: float
    cam_max: float
    cam_mean: float
    non_zero_spatial_fraction: float
    alpha_blend_factor: float


class ExplainResponse(BaseModel):
    status: str = "success"
    target_class: str
    target_class_index: int
    target_layer: str
    raw_logit: float
    model_score: float
    overlay_image_format: str
    overlay_image_base64: str
    image_dimensions: ImageDimensionsSchema
    cam_statistics: GradCAMStatisticsSchema
    validation_summary: ValidationSummarySchema
    processing_duration_ms: float
    disclaimer: str
