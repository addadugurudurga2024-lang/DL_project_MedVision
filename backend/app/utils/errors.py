"""
MedVision AI — Phase 8: Centralized Domain Exceptions & Error Handlers
Location: backend/app/utils/errors.py

Maps validation, eligibility, model, explainability, and MongoDB failures
into clean, sanitized HTTP JSON error responses without leaking stack traces,
local filesystem paths, PHI, or credentials.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.core.logging_config import get_logger

logger = get_logger("errors")


class BackendError(Exception):
    """Base application exception with HTTP status and machine-readable code."""

    def __init__(
        self,
        message: str,
        error_code: str = "INTERNAL_ERROR",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details or {}


class ValidationRejectionError(BackendError):
    """Raised when Phase 7 validation or screening denies inference eligibility."""

    def __init__(
        self,
        message: str,
        error_code: str = "VALIDATION_REJECTED",
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message=message, error_code=error_code, status_code=status_code, details=details)


class UploadTooLargeError(BackendError):
    """Raised when streaming upload exceeds configured maximum bytes."""

    def __init__(self, max_bytes: int):
        max_mb = max_bytes / (1024 * 1024)
        super().__init__(
            message=f"Uploaded file exceeds maximum allowed size ({max_mb:.1f} MB).",
            error_code="FILE_TOO_LARGE",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            details={"max_upload_bytes": max_bytes},
        )


class ModelNotReadyError(BackendError):
    """Raised when DenseNet-121 baseline model is unavailable."""

    def __init__(self, message: str = "DenseNet-121 inference model is not ready."):
        super().__init__(
            message=message,
            error_code="MODEL_NOT_READY",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class DatabaseUnavailableError(BackendError):
    """Raised when MongoDB is unavailable or persistence/query fails."""

    def __init__(self, message: str = "MongoDB database service is unavailable.", error_code: str = "DATABASE_UNAVAILABLE"):
        super().__init__(
            message=message,
            error_code=error_code,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class DuplicateRecordError(BackendError):
    """Raised when inserting a duplicate analysis_id into MongoDB."""

    def __init__(self, analysis_id: str):
        super().__init__(
            message=f"Analysis record '{analysis_id}' already exists.",
            error_code="DUPLICATE_ANALYSIS_ID",
            status_code=status.HTTP_409_CONFLICT,
        )


class InvalidIdentifierError(BackendError):
    """Raised when an analysis identifier fails format validation."""

    def __init__(self, message: str = "Invalid analysis identifier format."):
        super().__init__(
            message=message,
            error_code="INVALID_ANALYSIS_ID",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class RecordNotFoundError(BackendError):
    """Raised when an analysis record does not exist in MongoDB."""

    def __init__(self, analysis_id: str):
        super().__init__(
            message=f"Analysis record '{analysis_id}' was not found.",
            error_code="ANALYSIS_NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class ResultExpiredOrNotFoundError(BackendError):
    """Raised when a temporary unsaved analysis result is missing or expired."""

    def __init__(self, result_id: str):
        super().__init__(
            message=(
                f"Temporary analysis result '{result_id}' has expired or was not found. "
                "Please re-run the analysis before saving."
            ),
            error_code="RESULT_EXPIRED_OR_NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class InvalidSaveTokenError(BackendError):
    """Raised when a save request fails server save-token verification."""

    def __init__(self):
        super().__init__(
            message="Invalid save token for temporary analysis result.",
            error_code="INVALID_SAVE_TOKEN",
            status_code=status.HTTP_403_FORBIDDEN,
        )


class ExplainabilityError(BackendError):
    """Raised when Grad-CAM explanation fails or target class is invalid."""

    def __init__(
        self,
        message: str,
        error_code: str = "EXPLAINABILITY_ERROR",
        status_code: int = status.HTTP_400_BAD_REQUEST,
    ):
        super().__init__(message=message, error_code=error_code, status_code=status_code)


class ServiceBusyError(BackendError):
    """Raised when bounded inference concurrency or queue capacity is exceeded."""

    def __init__(
        self,
        message: str = "Inference capacity is currently busy. Please retry shortly.",
        error_code: str = "SERVICE_BUSY",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            error_code=error_code,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            details=details,
        )


class MalformedRecordError(BackendError):
    """Raised when a stored database record fails schema validation."""

    def __init__(self, analysis_id: Optional[str] = None):
        details = {"analysis_id": analysis_id} if analysis_id else {}
        super().__init__(
            message="Stored analysis record failed schema validation and cannot be returned.",
            error_code="CORRUPT_HISTORY_RECORD",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=details,
        )


class AuthenticationError(BackendError):
    """Raised when request authentication is missing, invalid, or expired."""

    def __init__(self, message: str = "Authentication required.", error_code: str = "AUTHENTICATION_REQUIRED"):
        super().__init__(
            message=message,
            error_code=error_code,
            status_code=status.HTTP_401_UNAUTHORIZED,
        )


class ForbiddenAccessError(BackendError):
    """Raised when an authenticated user attempts to access another user's protected resource."""

    def __init__(self, message: str = "You do not have permission to access this resource."):
        super().__init__(
            message=message,
            error_code="FORBIDDEN_ACCESS",
            status_code=status.HTTP_403_FORBIDDEN,
        )


class ConflictError(BackendError):
    """Raised on duplicate registration or resource uniqueness conflict."""

    def __init__(self, message: str = "Resource conflict."):
        super().__init__(
            message=message,
            error_code="CONFLICT_ERROR",
            status_code=status.HTTP_409_CONFLICT,
        )


class RateLimitExceededError(BackendError):
    """Raised when per-client API rate limit is exceeded."""

    def __init__(self, retry_after_seconds: int = 60):
        super().__init__(
            message="Rate limit exceeded. Please wait briefly before retrying.",
            error_code="RATE_LIMIT_EXCEEDED",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            details={"retry_after_seconds": retry_after_seconds},
        )


def _error_payload(
    error_code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "status": "error",
        "error_code": error_code,
        "message": message,
        "details": details or {},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized exception handlers guaranteeing clean JSON responses."""

    @app.exception_handler(BackendError)
    async def handle_backend_error(request: Request, exc: BackendError) -> JSONResponse:
        logger.warning("Handled BackendError [%s] on %s: %s", exc.error_code, request.url.path, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error_code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Expose only field locations and safe error types, never raw uploaded file bytes
        safe_errors = [
            {
                "loc": [str(part) for part in err.get("loc", [])],
                "msg": err.get("msg", "Invalid parameter"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        logger.warning("RequestValidationError on %s: %s", request.url.path, safe_errors)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(
                "INVALID_REQUEST",
                "Request validation failed. Check required multipart fields and query parameters.",
                {"validation_errors": safe_errors},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                f"HTTP_{exc.status_code}",
                str(exc.detail) if exc.detail else "HTTP error occurred.",
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        # Log type and safe context internally, never return stack traces to client
        logger.exception("Unhandled exception on %s: %s", request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "INTERNAL_SERVER_ERROR",
                "An unexpected internal server error occurred.",
            ),
        )
