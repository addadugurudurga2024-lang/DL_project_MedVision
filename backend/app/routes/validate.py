"""
MedVision AI — Phase 9 Remediation: Non-Inference Validation & Eligibility Pre-Check Endpoint
Location: backend/app/routes/validate.py
"""

import anyio
from fastapi import APIRouter, Depends, File, UploadFile, status

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    get_app_settings,
    get_current_user,
    get_validation_service,
)
from backend.app.schemas.common import ErrorResponse
from backend.app.schemas.validation import ValidateUploadResponse
from backend.app.services.auth_service import AuthenticatedUser
from backend.app.services.validation_service import ValidationService, read_bounded_upload

router = APIRouter(prefix="/api/v1", tags=["Validation & Eligibility"])


@router.post(
    "/validate",
    response_model=ValidateUploadResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
    },
    summary="Validate Upload & Evaluate Inference Eligibility",
)
async def validate_upload(
    file: UploadFile = File(..., description="Uploaded PNG, JPEG, or DICOM candidate"),
    settings: Settings = Depends(get_app_settings),
    validation_service: ValidationService = Depends(get_validation_service),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ValidateUploadResponse:
    """
    Execute authoritative Phase 7 validation and content screening without running
    DenseNet-121 inference or persisting any MongoDB record.
    """
    raw_bytes = b""
    try:
        raw_bytes, safe_name, client_mime = await read_bounded_upload(
            upload_file=file,
            max_bytes=settings.max_upload_bytes,
        )
        result = await anyio.to_thread.run_sync(
            validation_service.validate_only,
            raw_bytes,
            safe_name,
            client_mime,
        )
        return ValidateUploadResponse(**result)
    finally:
        del raw_bytes
        await file.close()
