"""
Analysis inference and MongoDB history schemas.
Location: backend/app/schemas/analysis.py
"""

from datetime import datetime
import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class LabelPredictionSchema(BaseModel):
    label: str
    raw_logit: float
    score: float = Field(..., ge=0.0, le=1.0)
    score_type: str = "sigmoid_model_output"

    @field_validator("raw_logit", "score")
    @classmethod
    def _validate_finite_numbers(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Prediction numeric value must be finite.")
        return v


class ImageDimensionsSchema(BaseModel):
    width: int
    height: int


class ValidationSummarySchema(BaseModel):
    is_valid: bool
    technical_status: str
    validation_stage: str
    detected_format: Optional[str] = None
    detected_mime_type: Optional[str] = None
    file_size_bytes: Optional[int] = None
    image_dimensions: Optional[ImageDimensionsSchema] = None
    image_mode: Optional[str] = None
    screening_status: Optional[str] = None
    screening_decision: Optional[str] = None
    screening_reason: Optional[str] = None
    is_inference_eligible: bool
    semantic_eligibility: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    evidence_warnings: List[str] = Field(default_factory=list)
    sanitized_metadata: Dict[str, Any] = Field(default_factory=dict)


class TimingsSchema(BaseModel):
    validation_ms: float
    preprocessing_ms: float
    inference_ms: float
    total_pipeline_ms: float


class AnalysisResponse(BaseModel):
    status: str = "success"
    analysis_id: str
    result_id: str
    save_token: str
    expires_at: str
    is_temporary: bool = True
    created_at: str
    model_name: str
    model_version: str
    preprocessing_spec: str
    prediction_labels: List[str]
    predictions: List[LabelPredictionSchema]
    validation_summary: ValidationSummarySchema
    processing_duration_ms: float
    timings_ms: TimingsSchema
    persisted_in_database: bool = False
    semantic_eligibility: str
    inference_mode: str
    disclaimer: str


class HistorySanitizedMetadataSchema(BaseModel):
    detected_format: Optional[str] = None
    detected_mime_type: Optional[str] = None
    file_size_bytes: Optional[int] = None
    image_dimensions: Optional[ImageDimensionsSchema] = None
    image_mode: Optional[str] = None
    acquisition: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class HistoryItemSchema(BaseModel):
    analysis_id: str = Field(..., min_length=8, max_length=64)
    created_at: str
    model_name: str
    model_version: str
    prediction_labels: List[str] = Field(..., min_length=1)
    predictions: List[LabelPredictionSchema] = Field(..., min_length=1)
    validation_status: str
    screening_decision: Optional[str] = None
    screening_status: Optional[str] = None
    inference_eligible: bool
    preprocessing_spec: str
    execution_status: str
    processing_duration_ms: float
    timings_ms: Optional[TimingsSchema] = None
    sanitized_metadata: HistorySanitizedMetadataSchema

    @field_validator("created_at")
    @classmethod
    def _validate_iso_timestamp(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Timestamp 'created_at' must be a non-empty ISO-8601 string.")
        try:
            datetime.fromisoformat(v)
        except ValueError as exc:
            raise ValueError("Timestamp 'created_at' is not valid ISO-8601 format.") from exc
        return v


class HistoryListResponse(BaseModel):
    status: str = "success"
    items: List[HistoryItemSchema]
    total_count: int
    limit: int
    offset: int


class DeleteHistoryResponse(BaseModel):
    status: str = "success"
    analysis_id: str
    deleted: bool
    message: str


class SaveHistoryRequest(BaseModel):
    """Explicit client save request referencing only server-issued temporary result credentials."""

    model_config = ConfigDict(extra="forbid")

    result_id: str = Field(..., min_length=8, max_length=64)
    save_token: str = Field(..., min_length=16, max_length=128)


class SaveHistoryResponse(BaseModel):
    status: str = "success"
    saved: bool = True
    already_saved: bool = False
    analysis_id: str
    result_id: str
    created_at: str
    message: str
    record: HistoryItemSchema
