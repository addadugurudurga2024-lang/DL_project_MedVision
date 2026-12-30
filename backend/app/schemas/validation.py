"""
Pre-inference Phase 7 validation and eligibility response schema.
Location: backend/app/schemas/validation.py
"""

from typing import Optional
from pydantic import BaseModel

from backend.app.schemas.analysis import ValidationSummarySchema


class ValidateUploadResponse(BaseModel):
    status: str = "success"
    inference_available: bool
    eligibility_status: str
    semantic_eligibility: str = "UNVERIFIED"
    inference_mode: str = "blocked"
    error_code: Optional[str] = None
    reason: str
    validation_summary: ValidationSummarySchema
    privacy_notice: str
