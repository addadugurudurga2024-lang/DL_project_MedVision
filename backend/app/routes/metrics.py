"""
MedVision AI — M3 Non-PHI Operational Observability Metrics Route
Location: backend/app/routes/metrics.py

Restricted strictly to authenticated operator/admin accounts provisioned via DB.
Exposes aggregate operational telemetry only — never PHI, user PII, or internal hash/config values.
"""

from fastapi import APIRouter, Depends, status

from backend.app.core.dependencies import (
    get_inference_service,
    get_metrics_registry,
    get_model_manager,
    get_temp_result_store,
    require_operator_user,
)
from backend.app.core.security_middleware import ObservabilityMetrics
from backend.app.models.model_manager import DenseNetModelManager
from backend.app.schemas.common import ErrorResponse
from backend.app.services.auth_service import AuthenticatedUser
from backend.app.services.inference_service import InferenceService
from backend.app.services.temp_result_store import TemporaryResultStore

router = APIRouter(prefix="/api/v1", tags=["Observability"])


@router.get(
    "/metrics",
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse},
        status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
    },
    summary="Protected Aggregate Non-PHI Operational Telemetry",
)
async def get_operational_metrics(
    _operator: AuthenticatedUser = Depends(require_operator_user),
    metrics: ObservabilityMetrics = Depends(get_metrics_registry),
    model_manager: DenseNetModelManager = Depends(get_model_manager),
    inference_service: InferenceService = Depends(get_inference_service),
    temp_store: TemporaryResultStore = Depends(get_temp_result_store),
) -> dict:
    """Return aggregate operational counters and capacity metrics strictly to authorized operators."""
    return {
        "status": "success",
        "model_ready": model_manager.is_ready,
        "concurrency": inference_service.get_concurrency_snapshot(),
        "temporary_result_entries": temp_store.count(),
        "requests": metrics.snapshot(),
    }
