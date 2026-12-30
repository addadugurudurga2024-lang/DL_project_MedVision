"""
Common API operational schemas (Root, Health, Readiness, Error).
Location: backend/app/schemas/common.py
"""

from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    status: str
    service: str
    version: str
    phase: str
    docs_url: str
    scope_notice: str


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    python_version: str
    platform: str
    device_target: str
    message: str


class ReadinessResponse(BaseModel):
    status: str = Field(..., description="'ready' when both model and database are ready, else 'not_ready'")
    model_ready: bool
    checkpoint_verified: bool
    database_ready: bool
    database_name: str
    indexes_initialized: bool
    details: Dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    status: str = "error"
    error_code: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp_utc: str
