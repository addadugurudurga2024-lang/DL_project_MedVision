"""
MedVision AI — Phase 8: Grad-CAM Explainability Endpoint
Location: backend/app/routes/explain.py
"""

from fastapi import APIRouter, Depends, File, Form, UploadFile, status

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    get_app_settings,
    get_current_user,
    get_explainability_service,
)
from backend.app.schemas.common import ErrorResponse
from backend.app.schemas.explain import ExplainResponse
from backend.app.services.auth_service import AuthenticatedUser
from backend.app.services.explainability_service import ExplainabilityService
from backend.app.services.validation_service import read_bounded_upload

router = APIRouter(prefix="/api/v1", tags=["Explainability (Grad-CAM)"])


@router.post(
    "/explain",
    response_model=ExplainResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Generate Grad-CAM Explanation Overlay",
)
async def explain_image(
    file: UploadFile = File(..., description="Uploaded PNG, JPEG, or DICOM chest radiograph"),
    target_class: str = Form(
        ...,
        description="Target label: Cardiomegaly, Effusion, Pneumonia, or Pneumothorax",
    ),
    alpha: float = Form(
        0.40,
        description="Overlay heatmap blend factor between 0.05 and 0.95",
    ),
    settings: Settings = Depends(get_app_settings),
    explainability_service: ExplainabilityService = Depends(get_explainability_service),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> ExplainResponse:
    """
    Validate form parameters and model readiness BEFORE buffering upload bytes,
    then run Phase 7 fail-closed gate, Phase 2 preprocessing, and DenseNetGradCAM
    from approved target layer model.features.norm5.
    """
    try:
        canonical_class, alpha_val = explainability_service.validate_parameters(
            target_class=target_class,
            alpha=alpha,
        )
        explainability_service.ensure_model_ready()

        raw_bytes, safe_name, client_mime = await read_bounded_upload(
            upload_file=file,
            max_bytes=settings.max_upload_bytes,
        )
        result = await explainability_service.explain_upload(
            raw_bytes=raw_bytes,
            filename_hint=safe_name,
            client_mime=client_mime,
            target_class=canonical_class,
            alpha=alpha_val,
        )
        return ExplainResponse(**result)
    finally:
        await file.close()
