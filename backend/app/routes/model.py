"""
MedVision AI — Phase 8: Model Metadata Endpoint
Location: backend/app/routes/model.py
"""

from fastapi import APIRouter, Depends

from backend.app.core.dependencies import get_model_manager
from backend.app.models.model_manager import DenseNetModelManager
from backend.app.schemas.model import ModelInfoResponse

router = APIRouter(prefix="/api/v1/model", tags=["Model Information"])


@router.get("/info", response_model=ModelInfoResponse, summary="Loaded Model Metadata")
async def get_model_info(
    model_manager: DenseNetModelManager = Depends(get_model_manager),
) -> ModelInfoResponse:
    """Return actual loaded DenseNet-121 metadata, label order, and Phase 2 preprocessing contract."""
    return ModelInfoResponse(**model_manager.get_metadata())
