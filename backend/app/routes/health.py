"""
MedVision AI — Phase 8: Health & Readiness Routes
Location: backend/app/routes/health.py
"""

import platform
import sys

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    get_app_settings,
    get_model_manager,
    get_mongo_manager,
)
from backend.app.db.mongodb import MongoDBManager
from backend.app.models.model_manager import DenseNetModelManager
from backend.app.schemas.common import HealthResponse, ReadinessResponse, RootResponse

router = APIRouter(tags=["Operational Health"])


@router.get("/", response_model=RootResponse, summary="Service Root")
async def read_root(settings: Settings = Depends(get_app_settings)) -> RootResponse:
    """Return service overview and Swagger docs URL."""
    return RootResponse(
        status="online",
        service=settings.app_name,
        version=settings.app_version,
        phase="Phase 8 - FastAPI Backend & MongoDB Integration",
        docs_url="/docs",
        scope_notice="Educational and research prototype only. Not clinically validated.",
    )


@router.get("/health", response_model=HealthResponse, summary="Liveness Health Check")
async def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Basic liveness endpoint. Succeeds independently of model or database readiness."""
    return HealthResponse(
        status="healthy",
        service=settings.app_name,
        version=settings.app_version,
        python_version=sys.version.split()[0],
        platform=platform.system(),
        device_target="cpu",
        message="MedVision AI API service is running.",
    )


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
    summary="Inference & Database Readiness Check",
)
async def readiness_check(
    model_manager: DenseNetModelManager = Depends(get_model_manager),
    mongo_manager: MongoDBManager = Depends(get_mongo_manager),
):
    """
    Verify critical backend readiness:
    1. DenseNet-121 baseline model loaded and checkpoint SHA-256 verified.
    2. Live MongoDB ping verified and collection indexes initialized.
    Returns HTTP 503 if any critical dependency is unavailable.
    """
    model_ready = model_manager.is_ready
    db_ready = await mongo_manager.ping()
    all_ready = bool(model_ready and db_ready)

    details = {}
    if not model_ready:
        details["model_issue"] = model_manager.load_error or "Model is not loaded."
    if not db_ready:
        details["database_issue"] = mongo_manager.last_error or "MongoDB ping failed."

    payload = ReadinessResponse(
        status="ready" if all_ready else "not_ready",
        model_ready=model_ready,
        checkpoint_verified=model_manager.checkpoint_verified,
        database_ready=db_ready,
        database_name=mongo_manager.database_name,
        indexes_initialized=mongo_manager.indexes_initialized,
        details=details,
    )

    if not all_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )
    return payload
