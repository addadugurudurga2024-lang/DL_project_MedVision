"""
MedVision AI — Phase 8: FastAPI Dependency Accessors
Location: backend/app/core/dependencies.py

Provides typed dependency accessors retrieving initialized singleton services
from app.state without circular imports.
"""

from typing import Optional
from fastapi import Depends, Header, Request

from backend.app.core.config import Settings
from backend.app.core.security_middleware import ObservabilityMetrics
from backend.app.db.mongodb import MongoDBManager
from backend.app.db.repository import AnalysisHistoryRepository
from backend.app.models.model_manager import DenseNetModelManager
from backend.app.services.auth_service import AuthService, AuthenticatedUser
from backend.app.services.explainability_service import ExplainabilityService
from backend.app.services.inference_service import InferenceService
from backend.app.services.temp_result_store import TemporaryResultStore
from backend.app.services.validation_service import ValidationService
from backend.app.utils.errors import ForbiddenAccessError


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_model_manager(request: Request) -> DenseNetModelManager:
    return request.app.state.model_manager


def get_mongo_manager(request: Request) -> MongoDBManager:
    return request.app.state.mongo_manager


def get_history_repository(request: Request) -> AnalysisHistoryRepository:
    return request.app.state.history_repository


def get_validation_service(request: Request) -> ValidationService:
    return request.app.state.validation_service


def get_inference_service(request: Request) -> InferenceService:
    return request.app.state.inference_service


def get_explainability_service(request: Request) -> ExplainabilityService:
    return request.app.state.explainability_service


def get_temp_result_store(request: Request) -> TemporaryResultStore:
    return request.app.state.temp_result_store


def get_auth_service(request: Request) -> AuthService:
    return request.app.state.auth_service


def get_metrics_registry(request: Request) -> ObservabilityMetrics:
    return request.app.state.metrics_registry


async def get_current_user(
    authorization: Optional[str] = Header(default=None),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthenticatedUser:
    """Resolve authenticated user; fails closed when AUTH_REQUIRED=true."""
    return await auth_service.resolve_bearer_header(authorization, require_auth=None)


async def require_authenticated_user(
    authorization: Optional[str] = Header(default=None),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthenticatedUser:
    """Strictly require a valid Bearer JWT regardless of AUTH_REQUIRED setting."""
    return await auth_service.resolve_bearer_header(authorization, require_auth=True)


async def require_operator_user(
    user: AuthenticatedUser = Depends(require_authenticated_user),
    settings: Settings = Depends(get_app_settings),
) -> AuthenticatedUser:
    """Restrict privileged operational telemetry to provisioned operator/admin roles."""
    if user.role.strip().lower() not in settings.metrics_allowed_role_set:
        raise ForbiddenAccessError("Operator or administrator role is required to access operational metrics.")
    return user
