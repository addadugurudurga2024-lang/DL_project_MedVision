"""
MedVision AI — Phase 8: MongoDB Analysis History CRUD Routes
Location: backend/app/routes/history.py
"""

from datetime import datetime, timezone
import uuid

from fastapi import APIRouter, Depends, Query, status
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    get_app_settings,
    get_current_user,
    get_history_repository,
    get_temp_result_store,
)
from backend.app.core.logging_config import get_logger
from backend.app.db.repository import ANALYSIS_ID_PATTERN, AnalysisHistoryRepository
from backend.app.schemas.analysis import (
    DeleteHistoryResponse,
    HistoryItemSchema,
    HistoryListResponse,
    SaveHistoryRequest,
    SaveHistoryResponse,
)
from backend.app.schemas.common import ErrorResponse
from backend.app.services.auth_service import AuthenticatedUser
from backend.app.services.temp_result_store import TemporaryResultStore
from backend.app.utils.errors import MalformedRecordError

logger = get_logger("routes.history")

router = APIRouter(prefix="/api/v1/history", tags=["Analysis History (MongoDB)"])


@router.post(
    "/save",
    response_model=SaveHistoryResponse,
    responses={
        status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Explicitly Save Temporary Analysis Result to MongoDB",
)
async def save_analysis_to_history(
    payload: SaveHistoryRequest,
    settings: Settings = Depends(get_app_settings),
    repository: AnalysisHistoryRepository = Depends(get_history_repository),
    temp_store: TemporaryResultStore = Depends(get_temp_result_store),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> SaveHistoryResponse:
    """
    Explicitly persist a server-computed temporary analysis result into MongoDB.
    Rejects client-submitted prediction scores, enforces owner verification, and handles duplicate/retry saves idempotently.
    """
    enforce_owner = bool(settings.auth_required or current_user.is_authenticated)
    entry = temp_store.get_verified_entry(
        payload.result_id,
        payload.save_token,
        owner_id=current_user.user_id,
        enforce_ownership=enforce_owner,
    )

    async with entry.save_lock:
        if entry.persisted_record is not None and entry.persisted_analysis_id is not None:
            existing_schema = HistoryItemSchema.model_validate(entry.persisted_record)
            return SaveHistoryResponse(
                status="success",
                saved=True,
                already_saved=True,
                analysis_id=entry.persisted_analysis_id,
                result_id=entry.result_id,
                created_at=existing_schema.created_at,
                message="Analysis record was already saved to history.",
                record=existing_schema,
            )

        analysis_id = f"ana_{uuid.uuid4().hex[:16]}"
        record_to_insert = dict(entry.sanitized_record)
        record_to_insert["analysis_id"] = analysis_id
        record_to_insert["owner_id"] = current_user.user_id
        record_to_insert["created_at"] = datetime.now(timezone.utc)

        persisted = await repository.insert_analysis(record_to_insert)
        temp_store.mark_persisted(
            result_id=entry.result_id,
            persisted_analysis_id=analysis_id,
            persisted_record=persisted,
        )
        record_schema = HistoryItemSchema.model_validate(persisted)

        return SaveHistoryResponse(
            status="success",
            saved=True,
            already_saved=False,
            analysis_id=analysis_id,
            result_id=entry.result_id,
            created_at=record_schema.created_at,
            message="Analysis record saved to MongoDB history.",
            record=record_schema,
        )


def _safe_id_for_log(raw_id: object) -> str:
    """Return validated identifier for logs or generic placeholder to prevent PHI/noise leaks."""
    if isinstance(raw_id, str) and ANALYSIS_ID_PATTERN.match(raw_id):
        return raw_id
    return "<unrecognized>"


@router.get(
    "",
    response_model=HistoryListResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    summary="List Persisted Analysis History",
)
async def list_analysis_history(
    limit: int = Query(20, ge=1, le=100, description="Maximum records per page (1-100)"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    settings: Settings = Depends(get_app_settings),
    repository: AnalysisHistoryRepository = Depends(get_history_repository),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> HistoryListResponse:
    """
    Retrieve paginated persisted analysis records ordered newest first.
    Validates each document independently and scopes to authenticated owner when active.
    """
    enforce_owner = bool(settings.auth_required or current_user.is_authenticated)
    items, total_count = await repository.list_history(
        limit=limit,
        offset=offset,
        owner_id=current_user.user_id,
        enforce_ownership=enforce_owner,
    )
    validated_items = []
    skipped_count = 0
    for item in items:
        try:
            validated_items.append(HistoryItemSchema.model_validate(item))
        except ValidationError as exc:
            skipped_count += 1
            safe_id = _safe_id_for_log(item.get("analysis_id") if isinstance(item, dict) else None)
            logger.warning(
                "Skipping malformed history record id=%s (validation_errors=%d).",
                safe_id,
                len(exc.errors()),
            )
    if skipped_count:
        logger.warning("Skipped %d malformed history record(s) in paginated response.", skipped_count)

    return HistoryListResponse(
        status="success",
        items=validated_items,
        total_count=total_count,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{analysis_id}",
    response_model=HistoryItemSchema,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Get Single Analysis Record",
)
async def get_analysis_record(
    analysis_id: str,
    settings: Settings = Depends(get_app_settings),
    repository: AnalysisHistoryRepository = Depends(get_history_repository),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> HistoryItemSchema:
    """Retrieve and validate a single persisted analysis record by analysis_id."""
    enforce_owner = bool(settings.auth_required or current_user.is_authenticated)
    record = await repository.get_by_analysis_id(
        analysis_id,
        owner_id=current_user.user_id,
        enforce_ownership=enforce_owner,
    )
    try:
        return HistoryItemSchema.model_validate(record)
    except ValidationError as exc:
        logger.error(
            "Stored history record id=%s failed schema validation (errors=%d).",
            _safe_id_for_log(analysis_id),
            len(exc.errors()),
        )
        raise MalformedRecordError(analysis_id=analysis_id) from exc


@router.delete(
    "/{analysis_id}",
    response_model=DeleteHistoryResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Delete Single Analysis Record",
)
async def delete_analysis_record(
    analysis_id: str,
    settings: Settings = Depends(get_app_settings),
    repository: AnalysisHistoryRepository = Depends(get_history_repository),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> DeleteHistoryResponse:
    """Delete a single persisted analysis record by analysis_id after verifying ownership."""
    enforce_owner = bool(settings.auth_required or current_user.is_authenticated)
    await repository.delete_by_analysis_id(
        analysis_id,
        owner_id=current_user.user_id,
        enforce_ownership=enforce_owner,
    )
    return DeleteHistoryResponse(
        status="success",
        analysis_id=analysis_id,
        deleted=True,
        message=f"Analysis record '{analysis_id}' deleted successfully.",
    )
