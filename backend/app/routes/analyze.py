"""
MedVision AI — Phase 8: Radiograph Analysis Endpoint
Location: backend/app/routes/analyze.py
"""

from fastapi import APIRouter, Depends, File, UploadFile, status

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    get_app_settings,
    get_current_user,
    get_inference_service,
)
from backend.app.schemas.analysis import AnalysisResponse
from backend.app.schemas.common import ErrorResponse
from backend.app.services.auth_service import AuthenticatedUser
from backend.app.services.inference_service import InferenceService
from backend.app.services.validation_service import read_bounded_upload

router = APIRouter(prefix="/api/v1", tags=["Analysis & Inference"])


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Analyze Uploaded Radiograph",
)
async def analyze_image(
    file: UploadFile = File(..., description="Uploaded PNG, JPEG, or DICOM chest radiograph"),
    settings: Settings = Depends(get_app_settings),
    inference_service: InferenceService = Depends(get_inference_service),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> AnalysisResponse:
    """
    Execute bounded concurrency gating, defensive Phase 7 validation, fail-closed
    inference eligibility, canonical Phase 2 preprocessing (mean=0.50591, std=0.25116),
    DenseNet-121 CPU inference, and MongoDB persistence.
    """
    try:
        inference_service.ensure_model_ready()
        async with inference_service.acquire_inference_slot():
            raw_bytes, safe_name, client_mime = await read_bounded_upload(
                upload_file=file,
                max_bytes=settings.max_upload_bytes,
            )
            result = await inference_service.analyze_upload(
                raw_bytes=raw_bytes,
                filename_hint=safe_name,
                client_mime=client_mime,
                slot_acquired=True,
                owner_id=current_user.user_id,
            )
            return AnalysisResponse(**result)
    finally:
        await file.close()
